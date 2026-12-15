"""ML clássico (F8): leitura da amostra do dataset tabular e dimensionamento em CPU.

O dado é CSV (com cabeçalho) ou Parquet. A amostra (os primeiros MB do arquivo, do S3 ou local)
serve para conferir a coluna alvo, contar colunas, estimar linhas e inferir o tipo de problema.
Parquet não se lê pela metade: sem a amostra, só o tamanho do arquivo entra na conta.

Dimensionamento (estimativa de ordem de grandeza, sem calibração):
- RAM: o pandas ocupa ~4× o tamanho de um CSV (~10× um Parquet comprimido), mais a cópia das
  features e o modelo: pede-se ~5× (CSV) ou ~12× (Parquet), com folga de 30% na máquina;
- tempo: linhas × features × rodadas (árvores) × ~1,5e-8 s, dividido pelas vCPUs com 70% de
  eficiência, mais ~1 min para carregar o dado. Serve para comparar instâncias, não como garantia.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from iu_ai_engineer.core import datasets

GIB = 1024**3
# Instâncias de CPU comparadas no ML clássico: (vCPUs, RAM em GiB).
CPU_INSTANCES: dict[str, tuple[int, int]] = {
    "ml.m5.large": (2, 8),
    "ml.m5.xlarge": (4, 16),
    "ml.m5.2xlarge": (8, 32),
    "ml.m5.4xlarge": (16, 64),
    "ml.c5.2xlarge": (8, 16),
    "ml.r5.2xlarge": (8, 64),
    "ml.r5.4xlarge": (16, 128),
}
RAM_FACTOR = {"csv": 5.0, "parquet": 12.0}
RAM_HEADROOM = 1.3
SECONDS_PER_CELL_ROUND = 1.5e-8
LOAD_SECONDS = 60
CLASSIFICATION_MAX_CLASSES = 20
DEFAULT_ROUNDS = {"xgboost": ("num_round", 200), "lightgbm": ("num_round", 200)}
DISCLAIMER = (
    "Estimativa de ordem de grandeza para ML clássico (RAM pelo tamanho do dado, tempo por "
    "linhas × features × rodadas); não é garantia."
)


def data_format(uri: str) -> str:
    return "parquet" if uri.lower().rstrip("/").endswith((".parquet", ".pq")) else "csv"


@dataclass
class TabularStats:
    format: str
    total_bytes: int
    columns: list[str] = field(default_factory=list)
    sample_rows: int = 0
    estimated_rows: int | None = None
    target_found: bool | None = None
    target_distinct: int | None = None
    target_numeric: bool | None = None
    inferred_problem: str | None = None
    problems: list[str] = field(default_factory=list)

    @property
    def features(self) -> int | None:
        return max(1, len(self.columns) - 1) if self.columns else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["features"] = self.features
        return data


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def compute_stats(
    text: str, read: int, total: int, target: str, fmt: str = "csv", id_columns=()
) -> TabularStats:
    """Estatísticas da amostra. Para Parquet, só o tamanho (não dá para ler pela metade)."""
    stats = TabularStats(format=fmt, total_bytes=total)
    if fmt != "csv":
        return stats
    lines = text.splitlines()
    if read < total and lines:
        lines = lines[:-1]  # a última linha da amostra pode estar cortada
    if not lines:
        stats.problems.append("Amostra vazia.")
        return stats
    try:
        dialect = csv.Sniffer().sniff(lines[0], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO("\n".join(lines)), dialect))
    header, body = rows[0], rows[1:]
    stats.columns = [c.strip() for c in header]
    stats.sample_rows = len(body)
    sample_bytes = len("\n".join(lines).encode("utf-8"))
    if body and sample_bytes:
        stats.estimated_rows = int(len(body) * total / sample_bytes)
    stats.target_found = target in stats.columns
    if not stats.target_found:
        shown = ", ".join(stats.columns[:12]) + ("..." if len(stats.columns) > 12 else "")
        stats.problems.append(f"A coluna alvo '{target}' não está no cabeçalho. Colunas: {shown}.")
        return stats
    missing_ids = [c for c in id_columns if c not in stats.columns]
    if missing_ids:
        stats.problems.append(f"id_columns fora do cabeçalho: {', '.join(missing_ids)}.")
    index = stats.columns.index(target)
    values = [r[index].strip() for r in body if len(r) > index and r[index].strip() != ""]
    distinct = set(values)
    stats.target_distinct = len(distinct)
    stats.target_numeric = bool(values) and all(_is_number(v) for v in values)
    if stats.target_numeric and len(distinct) > CLASSIFICATION_MAX_CLASSES:
        stats.inferred_problem = "regression"
    else:
        stats.inferred_problem = "classification"
    if len(values) < len(body):
        stats.problems.append(
            f"{len(body) - len(values)} linha(s) da amostra sem valor na coluna alvo "
            "(o treino descarta essas linhas)."
        )
    return stats


def local_header_problem(path: Path, target: str) -> str | None:
    """Confere só o cabeçalho de um CSV local (rápido, para o plano)."""
    if data_format(str(path)) != "csv":
        return None
    try:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            first = fh.readline()
    except OSError:
        return None
    try:
        dialect = csv.Sniffer().sniff(first, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    header = [c.strip() for c in next(csv.reader([first], dialect), [])]
    if target not in header:
        shown = ", ".join(header[:12]) + ("..." if len(header) > 12 else "")
        return f"A coluna alvo '{target}' não está no cabeçalho de {path.name}. Colunas: {shown}."
    return None


def rounds(spec: Any) -> int:
    hps = spec.hyperparameters
    if spec.task == "sklearn":
        return int(hps.get("n_estimators", 200))
    key, default = DEFAULT_ROUNDS.get(spec.task, ("num_round", 200))
    return int(hps.get(key, default))


def ram_needed_bytes(stats: TabularStats) -> float:
    return stats.total_bytes * RAM_FACTOR.get(stats.format, RAM_FACTOR["csv"])


def train_seconds(stats: TabularStats, spec: Any, vcpus: int) -> float | None:
    if not stats.estimated_rows or not stats.features:
        return None
    work = stats.estimated_rows * stats.features * rounds(spec) * SECONDS_PER_CELL_ROUND
    return LOAD_SECONDS + work / max(1.0, vcpus * 0.7)


def load_sample(spec: Any, env: Any, job_dir: Any) -> tuple[str, int, int]:
    if datasets.is_local(spec.train_data):
        path = datasets.resolve(spec.train_data, job_dir)
        return datasets.sample(path, datasets.SAMPLE_BYTES)
    return env.dataset_sample(spec.train_data)


def evaluate_cpu(
    name: str, stats: TabularStats, spec: Any, usd_per_hour: float | None
) -> dict[str, Any]:
    vcpus, ram = CPU_INSTANCES[name]
    need = ram_needed_bytes(stats)
    seconds = train_seconds(stats, spec, vcpus)
    cost = usd_per_hour * seconds / 3600 if usd_per_hour is not None and seconds else None
    return {
        "instance_type": name,
        "vcpus": vcpus,
        "ram_gib": ram,
        "ram_needed_gib": round(need / GIB, 2),
        "fits": need * RAM_HEADROOM <= ram * GIB,
        "train_seconds": round(seconds) if seconds else None,
        "usd_per_hour": usd_per_hour,
        "cost_usd": round(cost, 4) if cost is not None else None,
    }


def size_tabular(
    spec: Any, env: Any, region: str | None, objective: str = "custo", job_dir: Any = None
) -> dict[str, Any]:
    """Relatório do `size` para ML clássico: instâncias de CPU por RAM, tempo e custo."""
    assert spec.tabular is not None
    report: dict[str, Any] = {
        "kind": "tabular",
        "objective": objective,
        "disclaimer": DISCLAIMER,
        "dataset": None,
        "options": [],
        "current": None,
        "recommendation": None,
        "notes": [],
    }
    fmt = data_format(spec.train_data)
    try:
        text, read, total = load_sample(spec, env, job_dir)
        stats = compute_stats(text, read, total, spec.tabular.target, fmt, spec.tabular.id_columns)
    except Exception as exc:
        report["notes"].append(f"Não foi possível ler o dataset ({exc}).")
        return report
    report["dataset"] = stats.to_dict()
    report["notes"] += [f"Dataset: {p}" for p in stats.problems]
    if fmt == "parquet":
        report["notes"].append(
            "Parquet: linhas e colunas não são lidas na amostra; a RAM sai do tamanho do arquivo."
        )
    names = list(dict.fromkeys([*CPU_INSTANCES, spec.instance_type]))
    options = []
    for name in names:
        if name not in CPU_INSTANCES:
            continue
        price = env.price(name, region)
        options.append(evaluate_cpu(name, stats, spec, price.usd_per_hour))
    options.sort(key=lambda o: (o["usd_per_hour"] is None, o["usd_per_hour"] or 0))
    report["options"] = options
    report["current"] = next((o for o in options if o["instance_type"] == spec.instance_type), None)
    viable = [o for o in options if o["fits"]]
    if objective == "tempo":
        key = lambda o: (o["train_seconds"] is None, o["train_seconds"] or 0)  # noqa: E731
    elif objective == "teste":
        key = lambda o: (o["usd_per_hour"] is None, o["usd_per_hour"] or 0)  # noqa: E731
    else:
        key = lambda o: (o["cost_usd"] is None, o["cost_usd"] or 0)  # noqa: E731
    best = min(viable, key=key, default=None)
    if best:
        reasons = [
            f"Cabe na RAM: o dado pede ~{best['ram_needed_gib']} GiB (com folga de 30%) e a "
            f"{best['instance_type']} tem {best['ram_gib']} GiB."
        ]
        if best["train_seconds"]:
            reasons.append(f"Tempo estimado ~{math.ceil(best['train_seconds'] / 60)} min.")
        report["recommendation"] = {"instance_type": best["instance_type"], "reasons": reasons}
    else:
        report["notes"].append(
            "Nenhuma instância de CPU candidata comporta o dado em memória: use uma amostra, "
            "Parquet com menos colunas ou uma instância r5 maior."
        )
    return report


def render(report: dict[str, Any]) -> str:
    lines = ["Dimensionamento (ML clássico)", f"  {report['disclaimer']}"]
    ds = report.get("dataset")
    if ds:
        rows = ds.get("estimated_rows")
        lines.append(
            f"  Dataset: {ds['format']}, {ds['total_bytes'] / 1024**2:.1f} MiB"
            + (f", ~{rows} linhas" if rows else "")
            + (f", {ds['features']} features" if ds.get("features") else "")
            + (f", problema: {ds['inferred_problem']}" if ds.get("inferred_problem") else "")
        )
    if report["options"]:
        lines.append("  Instância         vCPU  RAM   Precisa  Cabe  Tempo     Custo")
        for o in report["options"]:
            minutes = f"{math.ceil(o['train_seconds'] / 60)} min" if o["train_seconds"] else "n/d"
            cost = f"US$ {o['cost_usd']:.2f}" if o["cost_usd"] is not None else "n/d"
            lines.append(
                f"  {o['instance_type']:<17} {o['vcpus']:>4}  {o['ram_gib']:>3}G  "
                f"{o['ram_needed_gib']:>6.1f}G  {'sim' if o['fits'] else 'não':<4}  "
                f"{minutes:<8}  {cost}"
            )
    rec = report.get("recommendation")
    if rec:
        lines.append(f"  Recomendação: {rec['instance_type']}")
        lines += [f"    - {r}" for r in rec["reasons"]]
    lines += [f"  Nota: {n}" for n in report["notes"]]
    return "\n".join(lines)


def plan_summary(
    spec: Any, env: Any, price: Any, job_dir: Any = None
) -> tuple[dict[str, Any] | None, list[str]]:
    """Resumo para o plano (só a instância do job.yaml), com avisos."""
    warnings: list[str] = []
    fmt = data_format(spec.train_data)
    try:
        text, read, total = load_sample(spec, env, job_dir)
    except Exception:
        return None, warnings
    stats = compute_stats(text, read, total, spec.tabular.target, fmt, spec.tabular.id_columns)
    warnings += [f"Dataset: {p}" for p in stats.problems]
    summary: dict[str, Any] = {"dataset": stats.to_dict(), "disclaimer": DISCLAIMER}
    if spec.instance_type in CPU_INSTANCES:
        option = evaluate_cpu(spec.instance_type, stats, spec, price.usd_per_hour)
        summary.update(option)
        if not option["fits"]:
            warnings.append(
                f"O dado pede ~{option['ram_needed_gib']} GiB de RAM e a {spec.instance_type} "
                f"tem {option['ram_gib']} GiB: provável falta de memória. Veja `iu-ai-engineer "
                "size` para uma instância que caiba."
            )
    return summary, warnings
