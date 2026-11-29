"""Quebra do tempo de um training job: o que é infraestrutura e o que é o treino de fato.

Combina duas fontes:
- As fases que o próprio SageMaker registra (`SecondaryStatusTransitions` do
  DescribeTrainingJob): Starting, Downloading, Training, Uploading...
- Os tempos que o script de treino mede e grava em `runs/<job>/eval/summary.json`
  (carga do modelo, preparo dos dados, treino, pós-treino).

A fase "Training" do SageMaker inclui coisas que não são treino (pip install dos requirements,
drivers do SDK, carga do modelo). Com os tempos do script, dá para separar essa parte.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

# Rótulos em português das fases do SageMaker.
PHASE_LABELS = {
    "Starting": "Provisionamento da instância",
    "Pending": "Aguardando capacidade",
    "Downloading": "Download (imagem, código, dados e modelo)",
    "Training": "Execução no container",
    "Uploading": "Upload do modelo treinado",
    "Interrupted": "Interrompido (spot)",
    "Restarting": "Reiniciando (spot)",
    "MaxRuntimeExceeded": "Tempo máximo excedido",
    "MaxWaitTimeExceeded": "Tempo máximo de espera excedido",
}


@dataclass(frozen=True)
class Segment:
    key: str
    label: str
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def _parse(ts: str | datetime | None) -> datetime | None:
    if ts is None or isinstance(ts, datetime):
        return ts
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _seconds(start: datetime | None, end: datetime | None) -> float:
    if start is None or end is None:
        return 0.0
    return max(0.0, (end - start).total_seconds())


def sagemaker_phases(job: dict) -> list[Segment]:
    """Duração de cada fase registrada pelo SageMaker, na ordem em que aconteceram."""
    transitions = job.get("SecondaryStatusTransitions", [])
    fallback_end = _parse(job.get("TrainingEndTime")) or _parse(job.get("LastModifiedTime"))
    segments = []
    for item in transitions:
        status = item["Status"]
        if status in ("Completed", "Failed", "Stopped", "Stopping"):
            continue
        end = _parse(item.get("EndTime")) or fallback_end
        segments.append(
            Segment(
                status, PHASE_LABELS.get(status, status), _seconds(_parse(item["StartTime"]), end)
            )
        )
    return segments


def breakdown(job: dict, script_timings: dict | None = None) -> dict:
    """Quebra completa: total do job, fases do SageMaker, detalhe do treino e tempo faturado.

    `segments` substitui a fase "Training" do SageMaker pelo detalhe do script, quando há
    tempos do script: preparação no container, carga do modelo, dados, treino e pós-treino.
    """
    created = _parse(job.get("CreationTime"))
    end = _parse(job.get("TrainingEndTime")) or _parse(job.get("LastModifiedTime"))
    phases = sagemaker_phases(job)
    segments: list[Segment] = []

    training_start = next(
        (
            _parse(t["StartTime"])
            for t in job.get("SecondaryStatusTransitions", [])
            if t["Status"] == "Training"
        ),
        None,
    )
    for phase in phases:
        if phase.key != "Training" or not script_timings:
            segments.append(phase)
            continue
        script_start = _parse(script_timings.get("script_started_at"))
        setup = _seconds(training_start, script_start)
        detail = [
            Segment("container_setup", "Preparação no container (pip install, drivers)", setup),
            Segment("model_load", "Carga do modelo", script_timings.get("model_load_seconds", 0.0)),
            Segment("data_prep", "Preparo dos dados", script_timings.get("data_prep_seconds", 0.0)),
            Segment("train", "Treino", script_timings.get("train_seconds", 0.0)),
            Segment(
                "post_training",
                "Pós-treino (amostras e salvar o modelo)",
                script_timings.get("post_training_seconds", 0.0),
            ),
        ]
        accounted = sum(s.seconds for s in detail)
        rest = phase.seconds - accounted
        if rest > 1:
            detail.append(Segment("other", "Outros (encerramento do processo)", rest))
        segments.extend(detail)

    return {
        "total_seconds": _seconds(created, end),
        "billable_seconds": job.get("BillableTimeInSeconds"),
        "training_time_seconds": job.get("TrainingTimeInSeconds"),
        "train_seconds": (script_timings or {}).get("train_seconds"),
        "phases": [p.to_dict() for p in phases],
        "segments": [s.to_dict() for s in segments],
        "computed_at": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }


def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "n/d"
    seconds = int(round(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {sec:02d}s"
    return f"{minutes}m {sec:02d}s"
