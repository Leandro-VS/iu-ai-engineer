"""Dados das telas do studio, como funções puras sobre os runs do MLflow (testáveis sem Gradio)."""

from __future__ import annotations

from datetime import datetime

from iu_ai_engineer.studio.store import RunRecord

ALL = "Todos"
STATUS_LABEL = {
    "InProgress": "Em andamento",
    "Completed": "Concluído",
    "Failed": "Falhou",
    "Stopped": "Parado",
    "Stopping": "Parando",
    "Desconhecido": "Desconhecido",
}
# Configuração do training job (os hiperparâmetros ficam na aba MLflow).
JOB_FIELDS = [
    ("Instância", "config.instance_type"),
    ("Quantidade", "config.instance_count"),
    ("Tarefa", "config.task"),
    ("Modelo base", "config.base_model"),
    ("Revisão do modelo", "config.base_model_revision"),
    ("Cache central do modelo", "config.use_model_cache"),
    ("Dataset de treino", "config.train_data"),
    ("Dataset de validação", "config.validation_data"),
    ("Framework", "config.framework.version"),
    ("Python", "config.framework.py_version"),
    ("Duração máxima (s)", "config.limits.max_run_seconds"),
    ("Teto de custo (US$)", "config.limits.max_cost_usd"),
    ("Spot", "config.limits.use_spot"),
    ("Checkpoints", "config.checkpoints.enabled"),
    ("Warm pool (min)", "config.warm_pool.keep_alive_minutes"),
    ("Execution role", "config.execution_role"),
]
JOB_TAGS = [
    ("Modelo treinado (S3)", "iu.model_artifacts"),
    ("Saída do job (S3)", "iu.output_path"),
    ("Checkpoints (S3)", "iu.checkpoint_uri"),
    ("Dataset de treino no S3 (enviado do arquivo local)", "iu.train_data_s3"),
    ("Imagem", "iu.image"),
    ("Submetido por", "iu.submitted_by"),
    ("Submetido em", "iu.submitted_at"),
    ("Hash do plano", "iu.plan_hash"),
    ("Job de cache do modelo", "iu.cache_job_name"),
]


def status_label(status: str) -> str:
    return STATUS_LABEL.get(status, status)


def duration_seconds(rec: RunRecord) -> float | None:
    return rec.report.get("total_seconds") or rec.snapshot.get("elapsed_seconds")


def cost_usd(rec: RunRecord) -> float | None:
    """Custo do run; num treino que precisou do job de cache, inclui o custo dele."""
    final = rec.metrics.get("iu.cost_usd")
    own = final if final is not None else rec.snapshot.get("cost_usd")
    extra = cache_cost(rec)
    if own is None:
        return extra
    return own + (extra or 0)


def cache_cost(rec: RunRecord) -> float | None:
    return (rec.tag_json("iu.cache") or {}).get("cost_usd")


def projects(records: list[RunRecord]) -> list[str]:
    return [ALL, *sorted({r.project for r in records})]


def statuses(records: list[RunRecord]) -> list[str]:
    return [ALL, *sorted({status_label(r.status) for r in records})]


def logs_text(events: list[dict]) -> str:
    if not events:
        return "Sem logs ainda (o container ainda não começou ou o job não tem logs)."
    return "\n".join(
        f"{datetime.fromtimestamp(e['timestamp'] / 1000):%H:%M:%S}  {e['message'].rstrip()}"
        for e in events
    )
