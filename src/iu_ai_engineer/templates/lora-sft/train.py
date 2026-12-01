"""Template de SFT com LoRA para o iu-ai-engineer (o `init` vai copiar este arquivo).

Roda dentro do training job (DLC PyTorch). O `submit` envia esta pasta junto com o pacote
`iu_tracking`, que grava métricas, status e resumo no S3 enquanto o job roda.

Configuração:
- Hiperparâmetros do job.yaml chegam em SM_HPS (JSON); ver HP_DEFAULTS abaixo.
- Modelo: canal `model` (cache central ou URI s3://) ou, sem o canal, IU_BASE_MODEL do Hub.
- Dataset: arquivos .jsonl no canal `train`, com campos `prompt` e `completion`.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from iu_tracking import S3RunWriter
from iu_tracking.hf_callback import S3TrackingCallback

MODEL_ID = os.environ.get("IU_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_REVISION = os.environ.get("IU_BASE_MODEL_REVISION", "main")

HP_DEFAULTS: dict = {
    "epochs": 1,
    "max_steps": -1,  # > 0 sobrepõe epochs
    "learning_rate": 2e-4,
    "per_device_train_batch_size": 8,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "max_length": 512,
}


def load_hyperparameters() -> dict:
    """Junta SM_HPS com os defaults. Os valores chegam como texto; converte pelo tipo do default."""
    raw = json.loads(os.environ.get("SM_HPS", "{}"))
    hps = dict(HP_DEFAULTS)
    for key, value in raw.items():
        default = HP_DEFAULTS.get(key)
        if isinstance(value, str) and default is not None and not isinstance(default, str):
            value = (
                type(default)(float(value)) if isinstance(default, int) else type(default)(value)
            )
        hps[key] = value
    return hps


HP = load_hyperparameters()
DATA_DIR = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
MODEL_CHANNEL = os.environ.get("SM_CHANNEL_MODEL")
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
# Checkpoints: definidos pelo submit quando checkpoints.enabled = true no job.yaml.
# O SageMaker sincroniza esta pasta com o S3 e a restaura se o job for retomado (ex.: spot).
CHECKPOINT_DIR = os.environ.get("IU_CHECKPOINT_DIR")
SAVE_STEPS = int(os.environ.get("IU_SAVE_STEPS", "200"))
SAVE_TOTAL_LIMIT = int(os.environ.get("IU_SAVE_TOTAL_LIMIT", "2"))
SAMPLE_PROMPTS = ["Quanto é 17 + 25?", "Quanto é 90 - 33?", "Quanto é 7 x 8?"]


def model_location() -> tuple[str, str]:
    """Devolve (caminho ou ID, origem): o canal `model` tem prioridade sobre o Hub."""
    if MODEL_CHANNEL and (Path(MODEL_CHANNEL) / "config.json").exists():
        return MODEL_CHANNEL, "s3-channel"
    return MODEL_ID, "hub"


def last_checkpoint() -> str | None:
    """Último checkpoint-N salvo nesta pasta (restaurado pelo SageMaker ao retomar o job)."""
    if not CHECKPOINT_DIR or not Path(CHECKPOINT_DIR).is_dir():
        return None
    found = [p for p in Path(CHECKPOINT_DIR).glob("checkpoint-*") if p.name[11:].isdigit()]
    return str(max(found, key=lambda p: int(p.name[11:]))) if found else None


def checkpoint_args() -> dict:
    if not CHECKPOINT_DIR:
        return {"output_dir": "/tmp/iu-out", "save_strategy": "no"}
    return {
        "output_dir": CHECKPOINT_DIR,
        "save_strategy": "steps",
        "save_steps": SAVE_STEPS,
        "save_total_limit": SAVE_TOTAL_LIMIT,
    }


def from_pretrained_kwargs(source: str) -> dict:
    return {"revision": MODEL_REVISION} if source == "hub" else {}


def load_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(DATA_DIR.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"Nenhum exemplo encontrado em {DATA_DIR}")
    return rows


class ChatDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, str]], tokenizer, max_len: int = 128) -> None:
        self.items = []
        for row in rows:
            messages = [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["completion"]},
            ]
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            ids = tokenizer(text, truncation=True, max_length=max_len)["input_ids"]
            self.items.append({"input_ids": ids})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def environment_info() -> dict:
    import boto3  # vem na DLC; registrado para depurar versões
    import peft
    import transformers

    has_gpu = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if has_gpu else None
    capability = torch.cuda.get_device_capability(0) if has_gpu else None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
        "gpu_compute_capability": ".".join(map(str, capability)) if capability else None,
        # bf16 nativo só a partir de compute capability 8 (A10G, L4, A100...). O
        # torch.cuda.is_bf16_supported() também responde True quando consegue *emular*
        # bf16 (ex.: T4), o que funciona mas é lento.
        "bf16_supported": bool(capability and capability[0] >= 8),
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "boto3": boto3.__version__,
        "model_id": MODEL_ID,
        "model_source": model_location()[1],
        "hyperparameters": HP,
    }


@torch.no_grad()
def generate_samples(model, tokenizer) -> list[dict[str, str]]:
    model.eval()
    samples = []
    for prompt in SAMPLE_PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        output = model.generate(inputs, max_new_tokens=24, do_sample=False)
        answer = tokenizer.decode(output[0][inputs.shape[-1] :], skip_special_tokens=True)
        samples.append({"prompt": prompt, "completion": answer.strip()})
    return samples


def utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")  # noqa: UP017


def main() -> None:
    # Momento em que o nosso script começa. Tudo antes disso (provisionamento, download da
    # imagem e dos dados, pip install) é medido pelo SageMaker, não aqui.
    script_started = time.time()
    timings: dict[str, float | str] = {"script_started_at": utc_iso(script_started)}
    writer = S3RunWriter.from_env(flush_every_steps=2, flush_every_seconds=15)
    writer.heartbeat("starting")
    # params.json guarda os TrainingArguments (via callback); aqui, o que veio do job.yaml.
    writer.log_json(
        "hyperparameters.json",
        {"hyperparameters": HP, "base_model": MODEL_ID, "revision": MODEL_REVISION},
    )
    try:
        info = environment_info()
        writer.log_json("environment.json", info)
        print("Ambiente:", json.dumps(info, indent=2))

        t0 = time.time()
        model_path, source = model_location()
        extra = from_pretrained_kwargs(source)
        tokenizer = AutoTokenizer.from_pretrained(model_path, **extra)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # Com bf16 (L4, A10G), carrega em bf16. Sem bf16 (T4 da g4dn), carrega em fp32 e
        # usa fp16 só no autocast: pesos em fp16 + LoRA quebram o GradScaler do fp16.
        dtype = torch.bfloat16 if info["bf16_supported"] else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **extra)
        model = get_peft_model(
            model,
            LoraConfig(
                r=int(HP["lora_r"]),
                lora_alpha=int(HP["lora_alpha"]),
                lora_dropout=float(HP["lora_dropout"]),
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()
        timings["model_load_seconds"] = round(time.time() - t0, 2)

        t0 = time.time()
        dataset = ChatDataset(load_rows(), tokenizer, max_len=int(HP["max_length"]))
        args = TrainingArguments(
            **checkpoint_args(),
            num_train_epochs=float(HP["epochs"]),
            max_steps=int(HP["max_steps"]),
            per_device_train_batch_size=int(HP["per_device_train_batch_size"]),
            learning_rate=float(HP["learning_rate"]),
            lr_scheduler_type="cosine",
            warmup_steps=10,
            logging_steps=5,
            report_to="none",
            bf16=info["bf16_supported"],
            fp16=torch.cuda.is_available() and not info["bf16_supported"],
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
            callbacks=[S3TrackingCallback(writer, finish_on_train_end=False)],
        )
        timings["data_prep_seconds"] = round(time.time() - t0, 2)

        t0 = time.time()
        resume = last_checkpoint()
        if resume:
            print(f"Retomando do checkpoint {resume}")
            writer.heartbeat(f"resuming:{Path(resume).name}")
        timings["resumed_from"] = Path(resume).name if resume else None
        result = trainer.train(resume_from_checkpoint=resume)
        timings["train_seconds"] = round(time.time() - t0, 2)

        t0 = time.time()
        samples = generate_samples(model, tokenizer)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(MODEL_DIR)  # salva só o adapter LoRA
        tokenizer.save_pretrained(MODEL_DIR)
        timings["post_training_seconds"] = round(time.time() - t0, 2)
        timings["script_seconds"] = round(time.time() - script_started, 2)
        timings["script_finished_at"] = utc_iso(time.time())

        writer.log_json(
            "eval/summary.json",
            {
                # training_loss do Trainer é a MÉDIA da loss ao longo do treino.
                "mean_train_loss": result.training_loss,
                "timings": timings,
                "samples": samples,
            },
        )
        print("Amostras:", json.dumps(samples, ensure_ascii=False, indent=2))
        print("Tempos do script:", json.dumps(timings, indent=2))
        writer.finish("Completed")
    except Exception:
        writer.finish("Failed")
        raise


if __name__ == "__main__":
    main()
