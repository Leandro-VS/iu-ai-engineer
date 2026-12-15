"""Monta o dimensionamento de um job: lê o modelo e o dataset, estima e compara instâncias.

Usado pelo comando `size` (comparação completa, com recomendação) e pelo plano (só a instância
escolhida, para avisar se provavelmente falta memória).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

from iu_ai_engineer.catalogs import instances as instances_catalog
from iu_ai_engineer.core import datasets, tasks
from iu_ai_engineer.core.dataset_stats import DatasetStats, compute_stats
from iu_ai_engineer.core.job_spec import JobSpec
from iu_ai_engineer.core.plan import ModelStatus, Price
from iu_ai_engineer.core.sizing import (
    GIB,
    INFRA_BILLABLE_SECONDS,
    OBJECTIVES,
    PADDING_FACTOR,
    ModelShape,
    Option,
    SizingError,
    TrainSetup,
    evaluate,
    recommend,
    shape_from_config,
    variants,
)

# Instâncias comparadas pelo `size`: uma GPU para LoRA/QLoRA; no full fine-tuning (F7) entram as
# de várias GPUs (FSDP).
FULL_CANDIDATES = (
    "ml.g5.2xlarge",
    "ml.g6e.2xlarge",
    "ml.g5.12xlarge",
    "ml.g6.12xlarge",
    "ml.g6e.12xlarge",
    "ml.g5.48xlarge",
    "ml.g6e.48xlarge",
    "ml.p4d.24xlarge",
    "ml.p4de.24xlarge",
    "ml.p5.48xlarge",
)
CANDIDATES = (
    "ml.g4dn.xlarge",
    "ml.g5.xlarge",
    "ml.g5.2xlarge",
    "ml.g6.xlarge",
    "ml.g6.2xlarge",
    "ml.g6e.xlarge",
    "ml.g6e.2xlarge",
)
DISCLAIMER = (
    "Estimativas teóricas (erro típico de 30% a 50%), para comparar opções; não são garantia."
)


class SizingEnvironment(Protocol):
    def model_files(
        self, spec: JobSpec, model: ModelStatus
    ) -> tuple[dict | None, str | None, dict | None]:
        """(config.json, tokenizer.json, tokenizer_config.json) do modelo."""
        ...

    def dataset_sample(self, uri: str) -> tuple[str, int, int]:
        """(texto da amostra, bytes lidos, bytes totais)."""
        ...

    def training_quotas(self) -> dict[str, float] | None: ...

    def price(self, instance_type: str, region: str | None) -> Price: ...


# progress(etapa, feitos, total): acompanha as etapas lentas (o CLI mostra uma barra).
Progress = Callable[[str, int | None, int | None], None]


def _noop(label: str, done: int | None = None, total: int | None = None) -> None:
    return None


def load_inputs(
    spec: JobSpec,
    env: SizingEnvironment,
    model: ModelStatus,
    progress: Progress = _noop,
    job_dir: Any = None,
) -> tuple[ModelShape | None, DatasetStats | None, list[str]]:
    notes: list[str] = []
    if tasks.is_custom(spec.task):
        notes.append(
            "Script próprio (task: custom): memória e tempo estimados como se fosse SFT com LoRA; "
            "o formato do dataset não é conferido."
        )
    shape = stats = None
    tokenizer_json = tokenizer_config = None
    progress("Lendo o config e o tokenizer do modelo", None, None)
    try:
        config, tokenizer_json, tokenizer_config = env.model_files(spec, model)
        if config is None:
            notes.append("Não foi possível ler o config.json do modelo: memória não estimada.")
        else:
            shape = shape_from_config(config)
    except SizingError as exc:
        notes.append(str(exc))
    except Exception as exc:
        notes.append(f"Não foi possível ler o modelo ({exc}): memória não estimada.")
    progress("Lendo uma amostra do dataset e contando tokens", None, None)
    try:
        if datasets.is_local(spec.train_data):
            # Arquivo local: lê direto da máquina, sem precisar enviar antes.
            local = datasets.resolve(spec.train_data, job_dir)
            text, read, total = datasets.sample(local, datasets.SAMPLE_BYTES)
        else:
            text, read, total = env.dataset_sample(spec.train_data)
        stats = compute_stats(text, read, total, tokenizer_json, tokenizer_config, spec.task)
        if stats.method == "aproximado":
            notes.append(
                "Tokens contados por aproximação (4 caracteres por token), sem o tokenizer."
            )
        notes += [f"Dataset: {p}." for p in stats.problems]
    except Exception as exc:
        notes.append(f"Não foi possível ler o dataset ({exc}): tempo e custo não estimados.")
    return shape, stats, notes


def training_tokens(spec: JobSpec, stats: DatasetStats | None, seq_len: int) -> float | None:
    if stats is None:
        return None
    hp = spec.hyperparameters
    per_example = min(stats.avg_tokens * PADDING_FACTOR, seq_len)
    max_steps = int(hp.get("max_steps", -1))
    if max_steps > 0:
        batch = int(hp.get("per_device_train_batch_size", 8))
        accumulation = int(hp.get("gradient_accumulation_steps", 1))
        return max_steps * batch * accumulation * per_example
    return stats.examples * float(hp.get("epochs", 1)) * per_example


def setup_for(spec: JobSpec, stats: DatasetStats | None) -> TrainSetup:
    max_length = int(spec.hyperparameters.get("max_length", 512))
    # O collator completa cada batch até o exemplo mais longo, limitado pelo max_length.
    seq = min(max_length, stats.max_tokens) if stats else max_length
    return TrainSetup.from_spec(spec, seq_len=seq)


def size_job(
    spec: JobSpec,
    env: SizingEnvironment,
    model: ModelStatus,
    region: str | None,
    objective: str = "custo",
    candidates: tuple[str, ...] = CANDIDATES,
    progress: Progress = _noop,
    job_dir: Any = None,
) -> dict[str, Any]:
    if tasks.is_tabular(spec.task):
        # ML clássico (F8): instâncias de CPU por RAM, tempo e custo (core/tabular.py).
        from iu_ai_engineer.core import tabular

        progress("Lendo uma amostra do dataset", None, None)
        return tabular.size_tabular(spec, env, region, objective, job_dir=job_dir)
    shape, stats, notes = load_inputs(spec, env, model, progress, job_dir)
    report: dict[str, Any] = {
        "objective": objective,
        "objective_label": OBJECTIVES.get(objective, objective),
        "disclaimer": DISCLAIMER,
        "dataset": stats.to_dict() if stats else None,
        "model": None,
        "options": [],
        "current": None,
        "recommendation": None,
        "suggestions": [],
        "notes": notes,
    }
    if shape is None:
        return report
    setup = setup_for(spec, stats)
    tokens = training_tokens(spec, stats, setup.seq_len)
    report["model"] = {
        "params": shape.params,
        "layers": shape.layers,
        "hidden": shape.hidden,
        "vocab": shape.vocab,
        "seq_len_used": setup.seq_len,
        "tokens_total": tokens,
    }
    progress("Consultando as quotas de treino da conta", None, None)
    try:
        quotas = env.training_quotas()
    except Exception:
        quotas = None
    if quotas is None:
        notes.append("Quotas não consultadas (sem permissão no Service Quotas ou sem rede).")

    full = tasks.is_full(spec.task)
    if full and candidates == CANDIDATES:
        candidates = FULL_CANDIDATES
    names = list(dict.fromkeys([*candidates, spec.instance_type]))
    names = [
        n
        for n in names
        if instances_catalog.get(n)
        and (full or n == spec.instance_type or instances_catalog.get(n)["gpu_count"] == 1)
    ]
    options: list[Option] = []
    for i, name in enumerate(names):
        gpu = instances_catalog.get(name)
        progress(f"Consultando preços: {name}", i, len(names))
        price = env.price(name, region)
        quota = quotas.get(name) if quotas is not None else None
        options.append(evaluate(name, gpu, shape, setup, tokens, price.usd_per_hour, quota))
    options.sort(key=lambda o: (o.usd_per_hour is None, o.usd_per_hour or 0))
    # Trade-off: para cada instância que não comporta, o primeiro ajuste que faria caber.
    p95 = stats.p95_tokens if stats else None
    for option in options:
        if option.fits:
            continue
        for label, variant in variants(setup, p95):
            alt = evaluate(
                option.instance_type,
                option.gpu,
                shape,
                variant,
                tokens,
                option.usd_per_hour,
                option.quota,
            )
            if alt.fits and alt.host_ok:
                option.notes.append(f"cabe com {label.split(' (')[0]}")
                break
    report["options"] = [o.to_dict() for o in options]

    current = next((o for o in options if o.instance_type == spec.instance_type), None)
    if current:
        report["current"] = current.to_dict()
        if not current.fits:
            for label, variant in variants(setup, stats.p95_tokens if stats else None):
                option = evaluate(
                    current.instance_type,
                    current.gpu,
                    shape,
                    variant,
                    tokens,
                    current.usd_per_hour,
                    current.quota,
                )
                report["suggestions"].append(
                    {
                        "change": label,
                        "memory_gib": round(option.memory.total / GIB, 1),
                        "fits": option.fits,
                    }
                )
    best = recommend(options, objective, spec.limits.max_cost_usd)
    if best:
        why = reasons(best, current, objective)
        cheaper = [
            (o, n)
            for o in options
            for n in o.notes
            if n.startswith("cabe com ")
            and o.quota != 0
            and o.cost_usd is not None
            and best.cost_usd is not None
            and o.cost_usd < best.cost_usd
        ]
        if cheaper:
            alt, note = min(cheaper, key=lambda pair: pair[0].cost_usd)
            why.append(
                f"Alternativa mais barata com ajuste: {alt.instance_type} "
                f"{note.removeprefix('cabe ')}"
                f" (~US$ {alt.cost_usd:.2f} sem contar a perda de velocidade do ajuste)."
            )
        report["recommendation"] = {"instance_type": best.instance_type, "reasons": why}
    elif options:
        notes.append(
            "Nenhuma instância candidata comporta esta configuração: veja as sugestões de ajuste "
            "(LoRA/QLoRA no lugar do full, gradient checkpointing, batch ou max_length menores)."
        )
    return report


def _gib(value: float) -> str:
    return f"{value / GIB:.1f} GiB"


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/d"
    minutes = math.ceil(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def reasons(best: Option, current: Option | None, objective: str) -> list[str]:
    """Por que esta instância: números que sustentam a recomendação."""
    out = [
        f"Memória estimada de {_gib(best.memory.total)} cabe nos {best.usable_gib:.1f} GiB "
        f"utilizáveis da {best.gpu['gpu']} ({best.memory_share:.0%} de uso).",
        f"Critério: {OBJECTIVES.get(objective, objective)}.",
    ]
    if best.train_seconds is not None and best.cost_usd is not None:
        out.append(
            f"Treino estimado em {_duration(best.train_seconds)} + ~"
            f"{INFRA_BILLABLE_SECONDS // 60} min de preparação, cerca de US$ {best.cost_usd:.2f}."
        )
    if best.gpu["bf16"]:
        out.append("A GPU tem bf16 nativo: pesos em 16 bits e treino mais estável que fp16.")
    if current and current.instance_type != best.instance_type:
        if not current.fits:
            out.append(f"A {current.instance_type} atual provavelmente não comporta o treino.")
        elif current.cost_usd is not None and best.cost_usd is not None:
            delta = current.cost_usd - best.cost_usd
            out.append(
                f"Em relação à {current.instance_type} atual: "
                + (
                    f"cerca de US$ {delta:.2f} mais barato."
                    if delta > 0
                    else f"cerca de US$ {-delta:.2f} mais caro, mas atende melhor ao critério."
                )
            )
    return out


def render_sizing(report: dict[str, Any]) -> str:
    if report.get("kind") == "tabular":
        from iu_ai_engineer.core import tabular

        return tabular.render(report)
    lines = ["Dimensionamento", f"  {report['disclaimer']}"]
    ds = report.get("dataset")
    if ds:
        count = ds["examples"] if ds["exact_count"] else f"~{ds['examples']}"
        lines.append(
            f"  Dataset: {count} exemplos, média {ds['avg_tokens']:.0f} tokens, p95 "
            f"{ds['p95_tokens']}, máx. {ds['max_tokens']} ({ds['method']})"
        )
    model = report.get("model")
    if model:
        lines.append(
            f"  Modelo: {model['params'] / 1e9:.2f} B parâmetros; sequência considerada "
            f"{model['seq_len_used']} tokens"
        )
    if report["options"]:
        lines += [
            "",
            f"  {'Instância':<16} {'GPU':<6} {'Memória':>16} {'Cabe':<5} "
            f"{'Tempo':>10} {'Custo':>9}  Quota",
        ]
        for o in report["options"]:
            mem = f"{o['memory']['total']:.1f}/{o['usable_gib']:.0f} GiB"
            cost = f"US$ {o['cost_usd']:.2f}" if o["cost_usd"] is not None else "n/d"
            quota = "n/d" if o["quota"] is None else f"{o['quota']:.0f}"
            mark = (
                "*"
                if report.get("current", {})
                and o["instance_type"] == report["current"]["instance_type"]
                else " "
            )
            lines.append(
                f" {mark}{o['instance_type']:<16} {o['gpu']:<6} {mem:>16} "
                f"{'sim' if o['fits'] else 'não':<5} {_duration(o['train_seconds']):>10} "
                f"{cost:>9}  {quota}"
            )
        lines.append("  (* = instância atual do job.yaml)")
        notes = [(o["instance_type"], n) for o in report["options"] for n in o["notes"]]
        if notes:
            lines += [f"    {name}: {note}" for name, note in notes]
    rec = report.get("recommendation")
    if rec:
        lines += ["", f"  Recomendação ({report['objective_label']}): {rec['instance_type']}"]
        lines += [f"    - {r}" for r in rec["reasons"]]
    if report.get("suggestions"):
        lines += ["", "  A instância atual provavelmente não comporta. Ajustes possíveis:"]
        lines += [
            f"    - {s['change']}: ~{s['memory_gib']} GiB "
            f"({'cabe' if s['fits'] else 'ainda não cabe'})"
            for s in report["suggestions"]
        ]
    if report.get("notes"):
        lines += ["", "  Observações:"] + [f"    - {n}" for n in report["notes"]]
    return "\n".join(lines)


def size_current(
    spec: JobSpec,
    env: SizingEnvironment,
    model: ModelStatus,
    price: Price,
    job_dir: Any = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Resumo para o plano: só a instância do job.yaml, com avisos claros."""
    gpu = instances_catalog.get(spec.instance_type)
    shape, stats, notes = load_inputs(spec, env, model, job_dir=job_dir)
    warnings = [n for n in notes if n.startswith("Dataset:")]
    if shape is None or gpu is None:
        return ({"dataset": stats.to_dict()} if stats else None), warnings
    setup = setup_for(spec, stats)
    tokens = training_tokens(spec, stats, setup.seq_len)
    option = evaluate(spec.instance_type, gpu, shape, setup, tokens, price.usd_per_hour, None)
    if not option.fits:
        warnings.append(
            f"Memória estimada de {_gib(option.memory.total)} passa dos "
            f"{option.usable_gib:.1f} GiB utilizáveis da {gpu['gpu']} da {spec.instance_type}: "
            "provável falta de memória na GPU (estimativa teórica). Veja ajustes e outras "
            "instâncias com `iu-ai-engineer size`."
        )
    if not option.host_ok:
        warnings.append(
            f"A {spec.instance_type} tem {gpu['host_memory_gib']} GiB de RAM e o modelo ocupa "
            f"~{_gib(option.memory.weights_on_host)} ao carregar: pode faltar RAM antes de ir para "
            "a GPU. Prefira a versão 2xlarge da mesma família."
        )
    summary = {
        **option.to_dict(),
        "dataset": stats.to_dict() if stats else None,
        "disclaimer": DISCLAIMER,
    }
    return summary, warnings
