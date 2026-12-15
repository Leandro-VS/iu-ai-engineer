"""Dimensionamento: memória de GPU, tempo e custo estimados de um treino LoRA/QLoRA.

Estimativas teóricas (sem calibração com runs anteriores, por decisão de projeto). Servem para
comparar opções e explicar trade-offs, não como garantia: o erro típico é de 30% a 50%.

Modelo de memória (por GPU):
- pesos: 2 bytes/parâmetro com bf16; 4 bytes em GPUs sem bf16 (o template carrega em fp32 na T4);
  no QLoRA, ~0,53 byte por parâmetro das camadas lineares (NF4 + double quant) e as demais em fp32;
- adapter LoRA: parâmetros treináveis × 16 bytes (peso, gradiente e dois estados do Adam em fp32);
- ativações: por camada, b × s × (7h + 2·kv + 4·I) elementos de 2 bytes (+20%); com gradient
  checkpointing, só a entrada de cada camada (b × s × h) + uma camada inteira;
- logits: b × s × vocabulário × 4 bytes × 2 (logits em fp32 e o gradiente);
- folga: 1 GiB do contexto CUDA + 8%.
Tempo: ~4 × N FLOPs por token no LoRA (+2N com gradient checkpointing, +25% no QLoRA), sobre o
pico FP16/BF16 da GPU com uma eficiência típica (MFU).

Full fine-tuning (F7), por GPU, com FSDP dividindo tudo entre as G GPUs da instância:
- pesos em bf16 (2 bytes/parâmetro) + gradientes (2) + Adam em fp32 (8) + cópia mestre em fp32 (4)
  = ~16 bytes/parâmetro ÷ G; DPO e KTO somam o modelo de referência (2 bytes/parâmetro ÷ G);
- ativações e logits como no LoRA (por GPU, com o batch por dispositivo);
- RAM: cada processo carrega o modelo em bf16 antes de dividir (2 bytes/parâmetro × G);
- tempo: ~6 × N FLOPs por token (+2N com gradient checkpointing), dividido entre as GPUs com 90%
  de eficiência. LoRA/QLoRA numa instância com várias GPUs usa DDP (cópia em cada GPU, batch
  dividido): mesma memória por GPU, tempo dividido.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from iu_ai_engineer.core import tasks

GIB = 1024**3
USABLE_VRAM_FRACTION = 0.93  # o driver e a fragmentação comem parte da VRAM nominal
CUDA_CONTEXT_BYTES = 1 * GIB
OVERHEAD_FRACTION = 0.08
QLORA_BYTES_PER_PARAM = 0.53
PADDING_FACTOR = 1.1  # o collator completa cada batch até o exemplo mais longo
INFRA_BILLABLE_SECONDS = 300  # download e preparação faturados observados nos jobs de teste
MFU = {"default": 0.30, "T4": 0.20, "V100": 0.22, "V100-32GB": 0.22}
FULL_BYTES_PER_PARAM = 16  # pesos bf16 + gradientes + Adam fp32 + cópia mestre fp32
MULTI_GPU_EFFICIENCY = 0.9
ATTENTION_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")


class SizingError(Exception):
    pass


@dataclass(frozen=True)
class ModelShape:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    tied_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def layer_linear_params(self) -> int:
        h, kv, inter = self.hidden, self.kv_dim, self.intermediate
        return 2 * h * h + 2 * h * kv + 3 * h * inter

    @property
    def linear_params(self) -> int:
        return self.layers * self.layer_linear_params

    @property
    def embedding_params(self) -> int:
        return self.vocab * self.hidden * (1 if self.tied_embeddings else 2)

    @property
    def params(self) -> int:
        return self.linear_params + self.embedding_params


def shape_from_config(config: dict[str, Any]) -> ModelShape:
    """Lê as dimensões do config.json (Llama, Qwen, Mistral, Gemma e afins)."""
    text = config.get("text_config", config)  # modelos multimodais guardam o LLM em text_config
    try:
        heads = int(text["num_attention_heads"])
        return ModelShape(
            hidden=int(text["hidden_size"]),
            layers=int(text["num_hidden_layers"]),
            heads=heads,
            kv_heads=int(text.get("num_key_value_heads") or heads),
            intermediate=int(text["intermediate_size"]),
            vocab=int(text["vocab_size"]),
            tied_embeddings=bool(text.get("tie_word_embeddings", False)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SizingError(f"config.json sem as dimensões esperadas ({exc}).") from exc


def lora_targets(task: str, value: str = "") -> tuple[str, ...]:
    """Mesma regra do template: vazio = atenção no LoRA, todas as lineares no QLoRA."""
    value = (value or "").strip()
    if value == "all-linear" or (not value and tasks.is_qlora(task)):
        return ATTENTION_TARGETS + MLP_TARGETS
    if value:
        return tuple(v.strip() for v in value.split(",") if v.strip())
    return ATTENTION_TARGETS


def lora_trainable_params(shape: ModelShape, r: int, targets: tuple[str, ...]) -> int:
    h, kv, inter = shape.hidden, shape.kv_dim, shape.intermediate
    dims = {
        "q_proj": (h, h),
        "k_proj": (h, kv),
        "v_proj": (h, kv),
        "o_proj": (h, h),
        "gate_proj": (h, inter),
        "up_proj": (h, inter),
        "down_proj": (inter, h),
    }
    per_layer = sum(r * (dims[t][0] + dims[t][1]) for t in targets if t in dims)
    return per_layer * shape.layers


@dataclass(frozen=True)
class TrainSetup:
    task: str
    batch: int
    seq_len: int
    lora_r: int = 16
    lora_targets: str = ""
    gradient_checkpointing: bool = False

    @classmethod
    def from_spec(cls, spec: Any, seq_len: int | None = None) -> TrainSetup:
        hp = spec.hyperparameters
        return cls(
            task=spec.task,
            batch=int(hp.get("per_device_train_batch_size", 8)),
            seq_len=int(seq_len or hp.get("max_length", 512)),
            lora_r=int(hp.get("lora_r", 16)),
            lora_targets=str(hp.get("lora_target_modules", "")),
            gradient_checkpointing=str(hp.get("gradient_checkpointing", False)).lower()
            in ("1", "true", "yes", "sim"),
        )


@dataclass
class MemoryEstimate:
    weights: float
    adapter_and_optimizer: float
    activations: float
    logits: float
    overhead: float
    trainable_params: int
    weights_on_host: float  # RAM da máquina para carregar o modelo antes de ir para a GPU

    @property
    def total(self) -> float:
        return (
            self.weights
            + self.adapter_and_optimizer
            + self.activations
            + self.logits
            + self.overhead
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total"] = self.total
        return {k: (round(v / GIB, 2) if isinstance(v, float) else v) for k, v in data.items()}


def estimate_memory(
    shape: ModelShape, setup: TrainSetup, bf16_gpu: bool, gpus: int = 1
) -> MemoryEstimate:
    """Memória por GPU. `gpus`: GPUs da instância (FSDP no full FT; DDP no LoRA/QLoRA)."""
    tech = tasks.technique(setup.task)
    gpus = max(1, gpus)
    if tasks.is_full(setup.task):
        trainable = shape.params
        weights = shape.params * 2 / gpus
        if tech.needs_reference:
            weights += shape.params * 2 / gpus
        optimizer = shape.params * (FULL_BYTES_PER_PARAM - 2) / gpus
        weights_on_host = shape.params * 2 * gpus
    else:
        if tasks.is_qlora(setup.task):
            weights = shape.linear_params * QLORA_BYTES_PER_PARAM + shape.embedding_params * 4
            weights_on_host = 0.0  # carregado em pedaços direto para a GPU (device_map)
        else:
            weights = shape.params * (2 if bf16_gpu else 4)
            weights_on_host = weights * gpus  # cada processo do DDP carrega uma cópia
        trainable = lora_trainable_params(
            shape, setup.lora_r, lora_targets(setup.task, setup.lora_targets)
        )
        optimizer = trainable * 16
    tokens = setup.batch * setup.seq_len
    per_layer = tokens * (7 * shape.hidden + 2 * shape.kv_dim + 4 * shape.intermediate) * 2 * 1.2
    if setup.gradient_checkpointing:
        activations = tokens * shape.hidden * 2 * shape.layers + per_layer
    else:
        activations = per_layer * shape.layers
    logits = tokens * shape.vocab * 4 * 2
    # DPO e ORPO processam duas respostas por exemplo (escolhida e rejeitada).
    activations *= tech.activation_factor
    logits *= tech.activation_factor
    subtotal = weights + optimizer + activations + logits
    return MemoryEstimate(
        weights=float(weights),
        adapter_and_optimizer=float(optimizer),
        activations=float(activations),
        logits=float(logits),
        overhead=float(CUDA_CONTEXT_BYTES + subtotal * OVERHEAD_FRACTION),
        trainable_params=trainable,
        weights_on_host=float(weights_on_host),
    )


def train_seconds(
    shape: ModelShape, setup: TrainSetup, tokens_total: float, gpu: dict[str, Any]
) -> float:
    flops_per_token = (6 if tasks.is_full(setup.task) else 4) * shape.params
    if setup.gradient_checkpointing:
        flops_per_token += 2 * shape.params
    if tasks.is_qlora(setup.task):
        flops_per_token *= 1.25
    flops_per_token *= tasks.technique(setup.task).compute_factor
    mfu = MFU.get(gpu["gpu"], MFU["default"])
    gpus = int(gpu.get("gpu_count") or 1)
    scale = gpus * MULTI_GPU_EFFICIENCY if gpus > 1 else 1
    return tokens_total * flops_per_token / (gpu["peak_tflops_16bit"] * 1e12 * mfu * scale)


@dataclass
class Option:
    instance_type: str
    gpu: dict[str, Any]
    memory: MemoryEstimate
    usable_gib: float
    fits: bool
    host_ok: bool
    train_seconds: float | None
    usd_per_hour: float | None
    cost_usd: float | None
    quota: float | None  # None = não consultada; 0 = sem quota
    notes: list[str] = field(default_factory=list)

    @property
    def memory_share(self) -> float:
        return self.memory.total / GIB / self.usable_gib

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_type": self.instance_type,
            "gpu": self.gpu["gpu"],
            "vram_gib": self.gpu["vram_gib"],
            "usable_gib": round(self.usable_gib, 1),
            "memory": self.memory.to_dict(),
            "memory_share": round(self.memory_share, 2),
            "fits": self.fits,
            "host_ok": self.host_ok,
            "train_seconds": round(self.train_seconds) if self.train_seconds else None,
            "usd_per_hour": self.usd_per_hour,
            "cost_usd": round(self.cost_usd, 2) if self.cost_usd is not None else None,
            "quota": self.quota,
            "notes": self.notes,
        }


def evaluate(
    instance_type: str,
    gpu: dict[str, Any],
    shape: ModelShape,
    setup: TrainSetup,
    tokens_total: float | None,
    usd_per_hour: float | None,
    quota: float | None,
) -> Option:
    gpus = int(gpu.get("gpu_count") or 1)
    memory = estimate_memory(shape, setup, gpu["bf16"], gpus)
    usable = gpu["vram_gib"] * USABLE_VRAM_FRACTION
    host_ok = memory.weights_on_host * 1.2 <= gpu["host_memory_gib"] * GIB * 0.85
    seconds = train_seconds(shape, setup, tokens_total, gpu) if tokens_total else None
    cost = (
        usd_per_hour * ((seconds or 0) + INFRA_BILLABLE_SECONDS) / 3600
        if usd_per_hour is not None and seconds is not None
        else None
    )
    notes = []
    full = tasks.is_full(setup.task)
    if full and not gpu["bf16"]:
        notes.append("full fine-tuning exige GPU com bf16 (A10G, L4, L40S, A100, H100)")
    elif not gpu["bf16"] and not tasks.is_qlora(setup.task):
        notes.append("sem bf16: o modelo carrega em fp32 (o dobro de memória dos pesos)")
    if gpus > 1:
        how = "FSDP divide pesos e otimizador" if full else "DDP: uma cópia por GPU"
        notes.append(f"{gpus} GPUs ({how})")
    if not host_ok:
        notes.append("pouca RAM para carregar o modelo antes da GPU: prefira a 2xlarge")
    if quota == 0:
        notes.append("sem quota de treino na conta")
    return Option(
        instance_type=instance_type,
        gpu=gpu,
        memory=memory,
        usable_gib=usable,
        fits=memory.total / GIB <= usable and not (full and not gpu["bf16"]),
        host_ok=host_ok,
        train_seconds=seconds,
        usd_per_hour=usd_per_hour,
        cost_usd=cost,
        quota=quota,
        notes=notes,
    )


OBJECTIVES = {
    "teste": "a mais barata por hora entre as que cabem",
    "custo": "o menor custo estimado do treino",
    "tempo": "o menor tempo estimado dentro do teto de custo",
}


def recommend(options: list[Option], objective: str, max_cost_usd: float) -> Option | None:
    viable = [o for o in options if o.fits and o.host_ok and o.quota != 0]
    if objective == "tempo":
        viable = [o for o in viable if o.cost_usd is None or o.cost_usd <= max_cost_usd]
        key = lambda o: (o.train_seconds is None, o.train_seconds or 0)  # noqa: E731
    elif objective == "teste":
        key = lambda o: (o.usd_per_hour is None, o.usd_per_hour or 0)  # noqa: E731
    else:
        key = lambda o: (o.cost_usd is None, o.cost_usd or 0)  # noqa: E731
    return min(viable, key=key, default=None)


def variants(setup: TrainSetup, p95_tokens: int | None) -> list[tuple[str, TrainSetup]]:
    """Ajustes que reduzem memória, para sugerir quando a configuração atual não cabe."""
    out: list[tuple[str, TrainSetup]] = []
    if not setup.gradient_checkpointing:
        out.append(
            (
                "gradient_checkpointing: true (menos ativações, ~20% mais lento)",
                TrainSetup(**{**asdict(setup), "gradient_checkpointing": True}),
            )
        )
    if setup.batch > 1:
        half = max(1, setup.batch // 2)
        out.append(
            (
                f"per_device_train_batch_size: {half} com gradient_accumulation_steps: "
                f"{setup.batch // half} (mesmo batch efetivo)",
                TrainSetup(**{**asdict(setup), "batch": half}),
            )
        )
    if p95_tokens and p95_tokens < setup.seq_len:
        length = max(64, int(p95_tokens * 1.1))
        out.append(
            (
                f"max_length: {length} (cobre 95% dos exemplos do dataset)",
                TrainSetup(**{**asdict(setup), "seq_len": length}),
            )
        )
    if tasks.is_full(setup.task):
        lora = tasks.with_adapter(setup.task, "lora")
        out.append(
            (
                f"task: {lora} (só um adapter é treinado: bem menos memória; o resultado é um "
                "adapter, não o modelo inteiro)",
                TrainSetup(**{**asdict(setup), "task": lora}),
            )
        )
    qlora = tasks.with_adapter(setup.task, "qlora")
    if qlora != setup.task and not tasks.is_full(setup.task):
        out.append(
            (
                f"task: {qlora} (pesos em 4 bits; um pouco mais lento e pequena perda de "
                "qualidade)",
                TrainSetup(**{**asdict(setup), "task": qlora}),
            )
        )
        if not setup.gradient_checkpointing:
            out.append(
                (
                    f"task: {qlora} + gradient_checkpointing: true (a combinação que mais reduz "
                    "memória; o treino fica mais lento)",
                    TrainSetup(**{**asdict(setup), "task": qlora, "gradient_checkpointing": True}),
                )
            )
    return out
