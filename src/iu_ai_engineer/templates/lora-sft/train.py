"""Template de treino do iu-ai-engineer (o `init` copia este arquivo para a pasta do job).

Roda dentro do training job (DLC PyTorch). O `submit` envia esta pasta junto com o pacote
`iu_tracking`, que grava métricas, status e resumo no S3 enquanto o job roda (é o que o `status`,
o studio e o agente leem).

Técnicas (IU_TASK = <técnica>-<adapter>, vem do `task` do job.yaml):
- sft:  pergunta → resposta. Dataset: `prompt` + `completion`, ou `messages` (lista de chat).
- dpo:  preferência. Dataset: `prompt` + `chosen` (resposta boa) + `rejected` (resposta ruim).
- orpo: preferência sem modelo de referência. Mesmo dataset do DPO.
- kto:  preferência por resposta. Dataset: `prompt` + `completion` + `label` (true = boa).
- cpt:  pré-treino continuado em texto puro do domínio. Dataset: `text`.
Adapter: `lora` (pesos do modelo base em 16 bits), `qlora` (pesos em 4 bits, bitsandbytes) ou
`full` (full fine-tuning: todos os pesos; o resultado é o modelo inteiro).

Várias GPUs na instância: o submit roda o script com torchrun (um processo por GPU). LoRA/QLoRA
usam DDP (uma cópia por GPU, batch dividido); full usa FSDP (pesos, gradientes e otimizador
divididos entre as GPUs). Só o processo principal (rank 0) grava tracking, amostras e o modelo.

COMO LER ESTE ARQUIVO: cada bloco tem uma marca.
  ✏️  PODE ALTERAR  É seu: como o dataset vira mensagens, a configuração do LoRA, o que gerar de
                    amostra no fim. Mude à vontade.
  ⚠️  CUIDADO       O training job e as ferramentas (plano, studio, deploy, skill de debug)
                    dependem disto. Pode mudar, sabendo o que acontece (o comentário diz).
  🚫 NÃO ALTERAR    Contrato com o SageMaker e com o iu-ai-engineer. Mudar quebra o job ou o
                    acompanhamento.

Regras gerais:
- Hiperparâmetros (batch, max_length, epochs, learning rate...) vêm do job.yaml. Para mudar,
  edite o job.yaml (ou `iu-ai-engineer set chave=valor`), não este arquivo: o plano, o custo e o
  dimensionamento da máquina são calculados a partir do job.yaml.
- Pacotes extras vão no requirements.txt. Não instale torch nem pacotes nvidia-*: já vêm na imagem.
- O `iu-ai-engineer estimate` confere se o script ainda cumpre o contrato (salva o modelo, usa o
  tracking, lê os hiperparâmetros e os dados dos canais) e avisa no plano.
"""

from __future__ import annotations

import dataclasses
import inspect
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

# 🚫 NÃO ALTERAR: tracking do iu-ai-engineer (o submit copia o pacote a cada envio). Sem ele, o
# status, o studio e o agente não veem métricas, fases nem erros do treino.
from iu_tracking import S3RunWriter
from iu_tracking.hf_callback import S3TrackingCallback

# 🚫 NÃO ALTERAR: variáveis definidas pelo submit a partir do job.yaml e do plano.
MODEL_ID = os.environ.get("IU_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_REVISION = os.environ.get("IU_BASE_MODEL_REVISION", "main")
TASK = os.environ.get("IU_TASK", "sft-lora")
# Versões da imagem (do catálogo), para detectar incompatibilidades antes de treinar.
EXPECTED_TORCH = os.environ.get("IU_FRAMEWORK_VERSION")
EXPECTED_CUDA = os.environ.get("IU_IMAGE_CUDA")  # ex.: "cu130"

# ✏️ PODE ALTERAR: camadas que recebem o LoRA quando lora_target_modules fica vazio no job.yaml.
DEFAULT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]

# ⚠️ CUIDADO: defaults dos hiperparâmetros. Os valores do job.yaml (SM_HPS) sobrepõem estes.
# Pode acrescentar hiperparâmetros novos aqui e passá-los pelo job.yaml. Não mude o significado
# de per_device_train_batch_size, max_length, epochs, max_steps, gradient_accumulation_steps,
# lora_r nem gradient_checkpointing: o dimensionamento da máquina e o custo usam esses nomes.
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
    # Preferência (DPO, ORPO, KTO).
    "beta": 0.1,  # força da regularização em relação ao modelo de referência
    "max_prompt_length": 256,  # parte do max_length reservada ao prompt
    "desirable_weight": 1.0,  # KTO: peso dos exemplos com label true
    "undesirable_weight": 1.0,  # KTO: peso dos exemplos com label false
}


def load_hyperparameters() -> dict:
    """🚫 NÃO ALTERAR: junta SM_HPS (hiperparâmetros do job.yaml) com os defaults.

    Os valores chegam como texto; converte pelo tipo do default."""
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


def technique_of(task: str) -> str:
    """'dpo-qlora' → 'dpo'. task: custom usa este template como SFT."""
    name = task.rsplit("-", 1)[0] if "-" in task else task
    return name if name in ("sft", "dpo", "orpo", "kto", "cpt") else "sft"


def is_qlora(task: str) -> bool:
    return task.endswith("-qlora")


def is_full(task: str) -> bool:
    return task.endswith("-full")


HP = load_hyperparameters()
TECHNIQUE = technique_of(TASK)
FULL = is_full(TASK)

# 🚫 NÃO ALTERAR: processos do torchrun (várias GPUs). Sem torchrun: um processo, rank 0.
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
MAIN = RANK == 0
if FULL and WORLD_SIZE > 1:
    # Ao salvar, junta as partes do FSDP num modelo inteiro (carregável com from_pretrained).
    os.environ.setdefault("FSDP_STATE_DICT_TYPE", "FULL_STATE_DICT")

# 🚫 NÃO ALTERAR: caminhos do SageMaker.
# - Dados: o canal `train` (e `validation`, se houver) do job.yaml.
# - Modelo base: o canal `model` (cache central ou URI s3://); sem ele, IU_BASE_MODEL do Hub.
# - Resultado: tudo o que estiver em SM_MODEL_DIR vira o model.tar.gz no S3 ao fim do job.
DATA_DIR = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
MODEL_CHANNEL = os.environ.get("SM_CHANNEL_MODEL")
MODEL_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
# ⚠️ CUIDADO: checkpoints (checkpoints.enabled no job.yaml). O SageMaker sincroniza esta pasta
# com o S3 e a restaura se o job for retomado (ex.: spot interrompido). Sem salvar aqui, um job
# spot recomeça do zero.
CHECKPOINT_DIR = os.environ.get("IU_CHECKPOINT_DIR")
SAVE_STEPS = int(os.environ.get("IU_SAVE_STEPS", "200"))
SAVE_TOTAL_LIMIT = int(os.environ.get("IU_SAVE_TOTAL_LIMIT", "2"))

# ✏️ PODE ALTERAR: quantas amostras gerar no fim (aparecem no resumo do run).
SAMPLE_COUNT = 3
SAMPLE_MAX_NEW_TOKENS = 48


def model_location() -> tuple[str, str]:
    """🚫 NÃO ALTERAR: (caminho ou ID, origem). O canal `model` tem prioridade sobre o Hub."""
    if MODEL_CHANNEL and (Path(MODEL_CHANNEL) / "config.json").exists():
        return MODEL_CHANNEL, "s3-channel"
    return MODEL_ID, "hub"


def last_checkpoint() -> str | None:
    """⚠️ CUIDADO: último checkpoint-N (restaurado pelo SageMaker ao retomar o job)."""
    if not CHECKPOINT_DIR or not Path(CHECKPOINT_DIR).is_dir():
        return None
    found = [p for p in Path(CHECKPOINT_DIR).glob("checkpoint-*") if p.name[11:].isdigit()]
    return str(max(found, key=lambda p: int(p.name[11:]))) if found else None


def checkpoint_args() -> dict:
    """⚠️ CUIDADO: onde e quando salvar checkpoints (vem do job.yaml via submit)."""
    if not CHECKPOINT_DIR:
        return {"output_dir": "/tmp/iu-out", "save_strategy": "no"}
    return {
        "output_dir": CHECKPOINT_DIR,
        "save_strategy": "steps",
        "save_steps": SAVE_STEPS,
        "save_total_limit": SAVE_TOTAL_LIMIT,
    }


# 🚫 NÃO ALTERAR: checagens de compatibilidade entre imagem, GPU e tarefa. Quando algo não
# bate, o job falha cedo com error.json (causa + correção), que o `status` e a skill de debug
# mostram ao usuário.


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
    if task.endswith("-full") and capability and capability < (8, 0):
        cc = ".".join(map(str, capability))
        problems.append(
            (
                "full-needs-bf16",
                f"Full fine-tuning treina em bf16, e a GPU desta instância (compute capability "
                f"{cc}) não tem bf16.",
                "Use g5, g6, g6e, p4d ou p5, ou a mesma técnica com lora.",
            )
        )
    if task.endswith("-qlora") and capability is None:
        lora = task[: -len("-qlora")] + "-lora"
        problems.append(
            (
                "qlora-needs-gpu",
                "QLoRA (pesos em 4 bits com bitsandbytes) precisa de GPU, e esta instância "
                "não tem.",
                f"Use uma instância com GPU (ex.: ml.g5.xlarge) ou task: {lora}.",
            )
        )
    return problems


# ✏️ PODE ALTERAR: configuração do LoRA (camadas, dropout). O tamanho do adapter (lora_r) vem do
# job.yaml porque entra na estimativa de memória.


def lora_targets(task: str, value: str) -> list[str] | str:
    """Camadas que recebem o adapter LoRA."""
    value = (value or "").strip()
    if value == "all-linear":
        return "all-linear"
    if value:
        return [name.strip() for name in value.split(",") if name.strip()]
    return "all-linear" if task.endswith("-qlora") else list(DEFAULT_LORA_TARGETS)


def lora_config() -> LoraConfig:
    return LoraConfig(
        r=int(HP["lora_r"]),
        lora_alpha=int(HP["lora_alpha"]),
        lora_dropout=float(HP["lora_dropout"]),
        target_modules=lora_targets(TASK, str(HP["lora_target_modules"])),
        task_type="CAUSAL_LM",
    )


def qlora_settings(bf16: bool) -> dict:
    """⚠️ CUIDADO: quantização do QLoRA (NF4 com double quant; cálculo em bf16 se a GPU suportar).

    A estimativa de memória assume 4 bits por peso."""
    return {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "compute_dtype": "bfloat16" if bf16 else "float16",
    }


def load_model(model_path: str, extra: dict, bf16: bool):
    """⚠️ CUIDADO: carrega o modelo base conforme o adapter e aplica o LoRA.

    Os tipos (bf16, fp32, 4 bits) batem com a estimativa de memória do `size`."""
    checkpointing = bool(HP["gradient_checkpointing"])
    if FULL:
        # Full fine-tuning: todos os pesos em bf16, sem adapter. Com várias GPUs, o FSDP divide
        # o modelo depois de carregado (cada processo carrega uma cópia na RAM antes).
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, **extra
        )
        if checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.config.use_cache = False
        return model
    if is_qlora(TASK):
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
            device_map={"": LOCAL_RANK},  # cada processo do DDP na sua GPU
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
    return get_peft_model(model, lora_config())


def from_pretrained_kwargs(source: str) -> dict:
    return {"revision": MODEL_REVISION} if source == "hub" else {}


def load_rows() -> list[dict]:
    """⚠️ CUIDADO: lê os .jsonl do canal `train`. Outros formatos (parquet, csv) exigem mudar
    aqui; o `size` só sabe contar tokens de JSONL."""
    rows: list[dict] = []
    for path in sorted(DATA_DIR.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"Nenhum exemplo encontrado em {DATA_DIR}")
    return rows


# ✏️ PODE ALTERAR: como cada linha do dataset vira mensagens de chat. É aqui que entram system
# prompt, nomes de colunas diferentes ou limpeza de texto. Mantenha a saída no mesmo formato.


def as_messages(value, role: str) -> list[dict]:
    """Texto → [mensagem]; listas de mensagens (formato de chat) passam direto."""
    if isinstance(value, list):
        return value
    return [{"role": role, "content": str(value)}]


def sft_messages(row: dict) -> list[dict]:
    if "messages" in row and not ("prompt" in row and "completion" in row):
        return list(row["messages"])
    return as_messages(row["prompt"], "user") + as_messages(row["completion"], "assistant")


def preference_example(row: dict) -> dict:
    """DPO e ORPO: formato de chat do TRL (o chat template do tokenizer é aplicado nele)."""
    return {
        "prompt": as_messages(row["prompt"], "user"),
        "chosen": as_messages(row["chosen"], "assistant"),
        "rejected": as_messages(row["rejected"], "assistant"),
    }


def kto_example(row: dict) -> dict:
    label = row["label"]
    if isinstance(label, str):
        label = label.strip().lower() in ("1", "true", "yes", "sim", "bom", "good")
    return {
        "prompt": as_messages(row["prompt"], "user"),
        "completion": as_messages(row["completion"], "assistant"),
        "label": bool(label),
    }


def sample_prompts(rows: list[dict], technique: str, count: int) -> list[str | list[dict]]:
    """Prompts das primeiras linhas do dataset, para gerar amostras no fim do treino."""
    out: list[str | list[dict]] = []
    for row in rows[:count]:
        if technique == "cpt":
            out.append(str(row["text"])[:200])
        elif technique == "sft" and "messages" in row and "prompt" not in row:
            msgs = [m for m in row["messages"] if m.get("role") != "assistant"]
            out.append(msgs or row["messages"][:1])
        else:
            out.append(as_messages(row["prompt"], "user"))
    return out


class NullWriter:
    """Tracking dos processos que não são o principal (rank > 0): não grava nada."""

    def heartbeat(self, *args, **kwargs) -> None:
        pass

    def log_json(self, *args, **kwargs) -> None:
        pass

    def log_metrics(self, *args, **kwargs) -> None:
        pass

    def finish(self, *args, **kwargs) -> None:
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class TokenizedDataset(torch.utils.data.Dataset):
    """SFT (mensagens + chat template) e CPT (texto puro). Treina na sequência inteira."""

    def __init__(self, rows: list[dict], tokenizer, technique: str, max_len: int) -> None:
        self.items = []
        for row in rows:
            if technique == "cpt":
                text = str(row["text"])
            else:
                text = tokenizer.apply_chat_template(sft_messages(row), tokenize=False)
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
    try:
        import trl

        trl_version = trl.__version__
    except Exception:
        trl_version = None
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
        "trl": trl_version,
        "boto3": boto3.__version__,
        "model_id": MODEL_ID,
        "task": TASK,
        "technique": TECHNIQUE,
        "full_fine_tuning": FULL,
        "world_size": WORLD_SIZE,
        "model_source": model_location()[1],
        "hyperparameters": HP,
    }


def training_kwargs(bf16: bool) -> dict:
    """⚠️ CUIDADO: argumentos do treino. Os que vêm de HP saem do job.yaml (o plano usa os mesmos
    valores). logging_steps controla de quantos em quantos passos as métricas chegam ao studio."""
    parallel: dict = {}
    if WORLD_SIZE > 1 and FULL:
        parallel = {
            "fsdp": "full_shard auto_wrap",
            # Cada processo carrega o modelo inteiro (pesos iguais): não precisa sincronizar.
            "fsdp_config": {
                "use_orig_params": True,
                "backward_prefetch": "backward_pre",
                "sync_module_states": False,
            },
        }
    elif WORLD_SIZE > 1:
        parallel = {"ddp_find_unused_parameters": False}
    return dict(
        **parallel,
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
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
    )


def _accepted(cls, values: dict) -> dict:
    """Só os campos que esta versão da classe aceita (os nomes mudam entre versões do TRL)."""
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in values.items() if k in names}


def preference_trainer(model, tokenizer, rows: list[dict], callback, bf16: bool):
    """DPO, ORPO e KTO com o TRL. Com LoRA, o modelo de referência é o próprio base com o
    adapter desligado (ref_model=None): não ocupa memória extra."""
    from datasets import Dataset

    if TECHNIQUE == "dpo":
        from trl import DPOConfig as Config
        from trl import DPOTrainer as TrainerCls
    elif TECHNIQUE == "kto":
        from trl import KTOConfig as Config
        from trl import KTOTrainer as TrainerCls
    else:
        try:
            from trl import ORPOConfig as Config
            from trl import ORPOTrainer as TrainerCls
        except ImportError:  # versões novas do TRL movem o ORPO para trl.experimental
            from trl.experimental.orpo import ORPOConfig as Config
            from trl.experimental.orpo import ORPOTrainer as TrainerCls

    build = kto_example if TECHNIQUE == "kto" else preference_example
    dataset = Dataset.from_list([build(r) for r in rows])
    extra = {
        "beta": float(HP["beta"]),
        "max_length": int(HP["max_length"]),
        "max_prompt_length": int(HP["max_prompt_length"]),
        "desirable_weight": float(HP["desirable_weight"]),
        "undesirable_weight": float(HP["undesirable_weight"]),
        "gradient_checkpointing": bool(HP["gradient_checkpointing"]),
    }
    args = Config(**_accepted(Config, {**training_kwargs(bf16), **extra}))
    params = inspect.signature(TrainerCls.__init__).parameters
    kwargs = {"model": model, "args": args, "train_dataset": dataset, "callbacks": [callback]}
    kwargs["processing_class" if "processing_class" in params else "tokenizer"] = tokenizer
    if "ref_model" in params:
        kwargs["ref_model"] = None
    return TrainerCls(**kwargs)


@torch.no_grad()
def generate_samples(model, tokenizer, prompts: list) -> list[dict]:
    """✏️ PODE ALTERAR: amostras geradas no fim (vão para o resumo do run, no studio)."""
    model.eval()
    samples = []
    for prompt in prompts:
        if isinstance(prompt, str):
            inputs = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
        else:
            inputs = tokenizer.apply_chat_template(
                prompt, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
        output = model.generate(inputs, max_new_tokens=SAMPLE_MAX_NEW_TOKENS, do_sample=False)
        answer = tokenizer.decode(output[0][inputs.shape[-1] :], skip_special_tokens=True)
        shown = prompt if isinstance(prompt, str) else prompt[-1].get("content", "")
        samples.append({"prompt": shown, "completion": answer.strip()})
    return samples


def utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")  # noqa: UP017


def main() -> None:
    # 🚫 NÃO ALTERAR: a ordem abaixo (heartbeat, environment.json, checagens, treino, salvar o
    # modelo, eval/summary.json, finish) é o que o status e o studio usam para mostrar as fases,
    # o tempo e o resultado. Pode acrescentar passos entre as etapas.
    script_started = time.time()
    timings: dict[str, float | str | None] = {"script_started_at": utc_iso(script_started)}
    writer = (
        S3RunWriter.from_env(flush_every_steps=2, flush_every_seconds=15) if MAIN else NullWriter()
    )
    writer.heartbeat("starting")
    writer.log_json(
        "hyperparameters.json",
        {"hyperparameters": HP, "base_model": MODEL_ID, "revision": MODEL_REVISION},
    )
    try:
        info = environment_info()
        writer.log_json("environment.json", info)
        if MAIN:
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
        bf16 = info["bf16_supported"]
        model = load_model(model_path, extra, bf16)
        if MAIN and hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
        timings["model_load_seconds"] = round(time.time() - t0, 2)

        t0 = time.time()
        rows = load_rows()
        # 🚫 NÃO ALTERAR: o callback de tracking manda as métricas para o S3 (studio ao vivo).
        callback = S3TrackingCallback(writer, finish_on_train_end=False)
        if TECHNIQUE in ("dpo", "orpo", "kto"):
            trainer = preference_trainer(model, tokenizer, rows, callback, bf16)
        else:
            dataset = TokenizedDataset(rows, tokenizer, TECHNIQUE, int(HP["max_length"]))
            trainer = Trainer(
                model=model,
                args=TrainingArguments(**training_kwargs(bf16)),
                train_dataset=dataset,
                data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
                callbacks=[callback],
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
        # Amostras: só o processo principal; no full com FSDP o modelo está dividido entre as
        # GPUs e a geração ficaria de fora (o resumo diz isso).
        samples: list[dict] | str = "não geradas (full fine-tuning com várias GPUs)"
        if MAIN and not (FULL and WORLD_SIZE > 1):
            samples = generate_samples(
                trainer.model, tokenizer, sample_prompts(rows, TECHNIQUE, SAMPLE_COUNT)
            )
        # 🚫 NÃO ALTERAR: o resultado e o tokenizer na RAIZ de SM_MODEL_DIR. O SageMaker
        # empacota esta pasta como model.tar.gz; o studio mostra onde ele fica e o teste em
        # endpoint carrega o modelo (ou o adapter) com o tokenizer a partir dela.
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if FULL:
            # Modelo inteiro. Com FSDP, o save_model junta as partes; todos os processos chamam.
            trainer.save_model(str(MODEL_DIR))
        elif MAIN:
            # Só o adapter treinado ("default"): no DPO e no KTO o TRL cria uma cópia "ref" para
            # o modelo de referência, que não deve ir junto.
            trainer.model.save_pretrained(MODEL_DIR, selected_adapters=["default"])
        if MAIN:
            tokenizer.save_pretrained(MODEL_DIR)
        timings["post_training_seconds"] = round(time.time() - t0, 2)
        timings["script_seconds"] = round(time.time() - script_started, 2)
        timings["script_finished_at"] = utc_iso(time.time())

        writer.log_json(
            "eval/summary.json",
            {
                # training_loss do Trainer é a MÉDIA da loss ao longo do treino.
                "mean_train_loss": result.training_loss,
                "technique": TECHNIQUE,
                "gpu_memory": gpu_memory,
                "timings": timings,
                "samples": samples,
            },
        )
        if MAIN:
            print("Amostras:", json.dumps(samples, ensure_ascii=False, indent=2))
            print("Tempos do script:", json.dumps(timings, indent=2))
        writer.finish("Completed")
    except IncompatibleEnvironment as exc:
        # 🚫 NÃO ALTERAR: error.json leva a causa e a correção ao `status` e ao agente.
        writer.log_json("error.json", {"code": exc.code, "message": exc.message, "fix": exc.fix})
        writer.finish("Failed")
        raise
    except Exception:
        writer.finish("Failed")
        raise


if __name__ == "__main__":
    main()
