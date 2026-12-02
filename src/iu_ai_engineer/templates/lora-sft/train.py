"""Template de SFT com LoRA para o iu-ai-engineer (o `init` vai copiar este arquivo).

Roda dentro do training job (DLC PyTorch). O `submit` envia esta pasta junto com o pacote
`iu_tracking`, que grava métricas, status e resumo no S3 enquanto o job roda.

Configuração:
- Tarefa (IU_TASK): sft-lora (pesos em 16 bits) ou sft-qlora (pesos em 4 bits, bitsandbytes).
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
TASK = os.environ.get("IU_TASK", "sft-lora")
DEFAULT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
# Versões da imagem (definidas pelo submit a partir do catálogo), para detectar incompatibilidades.
EXPECTED_TORCH = os.environ.get("IU_FRAMEWORK_VERSION")
EXPECTED_CUDA = os.environ.get("IU_IMAGE_CUDA")  # ex.: "cu130"

HP_DEFAULTS: dict = {
    "epochs": 1,
    "max_steps": -1,  # > 0 sobrepõe epochs
    "learning_rate": 2e-4,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 1,  # batch efetivo = batch × acumulação
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "max_length": 512,
    # Vazio = automático: atenção (q, k, v, o) no LoRA; todas as camadas lineares no QLoRA.
    # Aceita "all-linear" ou nomes separados por vírgula (ex.: "q_proj,v_proj").
    "lora_target_modules": "",
    "gradient_checkpointing": False,  # menos memória, ~20% mais lento
}


def load_hyperparameters() -> dict:
    """Junta SM_HPS com os defaults. Os valores chegam como texto; converte pelo tipo do default."""
    raw = json.loads(os.environ.get("SM_HPS", "{}"))
    hps = dict(HP_DEFAULTS)
    for key, value in raw.items():
        default = HP_DEFAULTS.get(key)
        if isinstance(value, str) and default is not None and not isinstance(default, str):
            if isinstance(default, bool):
                value = value.strip().lower() in ("1", "true", "yes", "sim")
            elif isinstance(default, int):
                value = int(float(value))
            else:
                value = type(default)(value)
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


class IncompatibleEnvironment(RuntimeError):
    """Ambiente do job incompatível com o treino. A mensagem explica a causa e a correção."""

    def __init__(self, code: str, message: str, fix: str) -> None:
        super().__init__(f"[{code}] {message} Como corrigir: {fix}")
        self.code, self.message, self.fix = code, message, fix


def _cuda_tag(version: str | None) -> str | None:
    """'13.0' → 'cu130' (formato das tags das DLCs)."""
    return f"cu{version.replace('.', '')}" if version else None


def environment_problems(
    torch_version: str,
    torch_cuda: str | None,
    capability: tuple[int, int] | None,
    task: str,
    expected_torch: str | None,
    expected_cuda: str | None,
) -> list[tuple[str, str, str]]:
    """Incompatibilidades entre imagem, torch carregado, GPU e tarefa: (código, causa, correção)."""
    problems = []
    loaded = torch_version.split("+")[0]
    if expected_torch and loaded != expected_torch:
        problems.append(
            (
                "torch-replaced",
                f"A imagem traz o PyTorch {expected_torch}, mas o job carregou o {torch_version}: "
                "o pip trocou o torch da imagem ao instalar o requirements.txt, provavelmente "
                "porque algum pacote exige outra versão do torch. Um torch diferente do da imagem "
                "pode não ter sido compilado para o CUDA dela.",
                "Remova torch do requirements.txt e procure no log do pip qual pacote pediu outra "
                "versão; fixe uma versão desse pacote compatível com o PyTorch "
                f"{expected_torch}, ou troque framework.version no job.yaml.",
            )
        )
    if expected_cuda and torch_cuda and _cuda_tag(torch_cuda) != expected_cuda:
        problems.append(
            (
                "cuda-mismatch",
                f"A imagem usa CUDA {expected_cuda}, mas o torch carregado foi compilado para "
                f"CUDA {torch_cuda}.",
                "Não instale torch nem pacotes nvidia-* pelo requirements.txt: eles já vêm na "
                "imagem.",
            )
        )
    if capability and expected_cuda and expected_cuda.startswith("cu13") and capability < (7, 5):
        cc = ".".join(map(str, capability))
        problems.append(
            (
                "gpu-too-old",
                f"A GPU desta instância tem compute capability {cc}, e o CUDA 13 da imagem só "
                "suporta 7.5 ou mais (Turing em diante).",
                "Use uma instância g4dn, g5, g6, g6e, p4d ou p5, ou uma imagem com CUDA 12.",
            )
        )
    if task == "sft-qlora" and capability is None:
        problems.append(
            (
                "qlora-needs-gpu",
                "QLoRA (pesos em 4 bits com bitsandbytes) precisa de GPU, e esta instância "
                "não tem.",
                "Use uma instância com GPU (ex.: ml.g5.xlarge) ou task: sft-lora.",
            )
        )
    return problems


def lora_targets(task: str, value: str) -> list[str] | str:
    """Camadas que recebem o adapter LoRA."""
    value = (value or "").strip()
    if value == "all-linear":
        return "all-linear"
    if value:
        return [name.strip() for name in value.split(",") if name.strip()]
    return "all-linear" if task == "sft-qlora" else list(DEFAULT_LORA_TARGETS)


def qlora_settings(bf16: bool) -> dict:
    """Quantização do QLoRA: NF4 com double quant; cálculo em bf16 se a GPU suportar, senão fp16."""
    return {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "compute_dtype": "bfloat16" if bf16 else "float16",
    }


def load_model(model_path: str, extra: dict, bf16: bool):
    """Carrega o modelo base conforme a tarefa e aplica o LoRA."""
    checkpointing = bool(HP["gradient_checkpointing"])
    if TASK == "sft-qlora":
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:  # pacote ausente ou sem suporte ao CUDA da imagem
            raise IncompatibleEnvironment(
                "bitsandbytes-unavailable",
                f"O QLoRA precisa do bitsandbytes, que não carregou nesta imagem ({exc}).",
                "Confira se o submit usou o requirements-qlora.txt e se ele pede "
                "bitsandbytes>=0.49 (necessário para imagens com CUDA 13).",
            ) from exc

        settings = qlora_settings(bf16)
        compute = getattr(torch, settings.pop("compute_dtype"))
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=BitsAndBytesConfig(bnb_4bit_compute_dtype=compute, **settings),
            torch_dtype=compute,
            device_map={"": 0},
            **extra,
        )
        # Deixa as camadas não quantizadas em fp32 e prepara o modelo para treinar em 4 bits.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=checkpointing)
    else:
        # Com bf16 (L4, A10G), carrega em bf16. Sem bf16 (T4 da g4dn), carrega em fp32 e
        # usa fp16 só no autocast: pesos em fp16 + LoRA quebram o GradScaler do fp16.
        dtype = torch.bfloat16 if bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **extra)
        if checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
    return get_peft_model(
        model,
        LoraConfig(
            r=int(HP["lora_r"]),
            lora_alpha=int(HP["lora_alpha"]),
            lora_dropout=float(HP["lora_dropout"]),
            target_modules=lora_targets(TASK, str(HP["lora_target_modules"])),
            task_type="CAUSAL_LM",
        ),
    )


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
        "task": TASK,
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
        capability = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        problems = environment_problems(
            torch.__version__, torch.version.cuda, capability, TASK, EXPECTED_TORCH, EXPECTED_CUDA
        )
        if problems:
            code, message, fix = problems[0]
            raise IncompatibleEnvironment(code, message, fix)

        t0 = time.time()
        model_path, source = model_location()
        extra = from_pretrained_kwargs(source)
        tokenizer = AutoTokenizer.from_pretrained(model_path, **extra)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = load_model(model_path, extra, info["bf16_supported"])
        model.print_trainable_parameters()
        timings["model_load_seconds"] = round(time.time() - t0, 2)

        t0 = time.time()
        dataset = ChatDataset(load_rows(), tokenizer, max_len=int(HP["max_length"]))
        args = TrainingArguments(
            **checkpoint_args(),
            num_train_epochs=float(HP["epochs"]),
            max_steps=int(HP["max_steps"]),
            per_device_train_batch_size=int(HP["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(HP["gradient_accumulation_steps"]),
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
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        result = trainer.train(resume_from_checkpoint=resume)
        timings["train_seconds"] = round(time.time() - t0, 2)
        # Pico de memória na GPU durante o treino, para comparar com a estimativa do `size`.
        gpu_memory = (
            {
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
            }
            if torch.cuda.is_available()
            else None
        )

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
                "gpu_memory": gpu_memory,
                "timings": timings,
                "samples": samples,
            },
        )
        print("Amostras:", json.dumps(samples, ensure_ascii=False, indent=2))
        print("Tempos do script:", json.dumps(timings, indent=2))
        writer.finish("Completed")
    except IncompatibleEnvironment as exc:
        # error.json: o `status` mostra a causa e a correção para o usuário e para o agente.
        writer.log_json("error.json", {"code": exc.code, "message": exc.message, "fix": exc.fix})
        writer.finish("Failed")
        raise
    except Exception:
        writer.finish("Failed")
        raise


if __name__ == "__main__":
    main()
