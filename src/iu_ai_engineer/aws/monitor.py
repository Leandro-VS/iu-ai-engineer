"""Acompanhamento de um training job: fase e tempos do SageMaker + métricas do run no S3.

Usado pelo `status`, `metrics` e `logs` do CLI e, na F3, pelo studio. O bucket do run vem do
próprio job (variável IU_AI_ENGINEER_TRACKING_BUCKET que o submit define), então basta o nome.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from iu_ai_engineer.aws.job_timing import breakdown, format_seconds
from iu_ai_engineer.core.config import RUNS_PREFIX

TERMINAL = {"Completed", "Failed", "Stopped"}
# A espera por capacidade não entra no tempo faturado (observado no 1º job do submit).
UNBILLED_PHASES = {"Starting", "Pending"}
PHASE_SHORT = {
    "Starting": "Iniciando",
    "Pending": "Aguardando capacidade",
    "Downloading": "Baixando imagem e dados",
    "Training": "Treinando",
    "Uploading": "Enviando o modelo",
    "Interrupted": "Interrompido (spot)",
    "Restarting": "Reiniciando (spot)",
    "Stopping": "Parando",
    "Completed": "Concluído",
    "Failed": "Falhou",
    "Stopped": "Parado",
    "MaxRuntimeExceeded": "Tempo máximo excedido",
}
SHOWN_METRICS = ("loss", "learning_rate", "grad_norm")
LOG_GROUP = "/aws/sagemaker/TrainingJobs"


def _parse(ts: Any) -> datetime | None:
    if ts is None or isinstance(ts, datetime):
        return ts
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


class RunReader:
    """Lê o job no SageMaker e o run no S3. Guarda o cursor das métricas entre leituras."""

    def __init__(self, session: Any, job_name: str, bucket: str | None = None) -> None:
        self.sm = session.client("sagemaker")
        self.s3 = session.client("s3")
        self.logs_client = session.client("logs")
        self.job_name = job_name
        self.bucket = bucket
        self.base = f"{RUNS_PREFIX}/{job_name}"
        self.metrics: list[dict] = []
        self._cursor: str | None = None

    def describe(self) -> dict:
        job = self.sm.describe_training_job(TrainingJobName=self.job_name)
        if not self.bucket:
            self.bucket = (job.get("Environment") or {}).get("IU_AI_ENGINEER_TRACKING_BUCKET")
        return job

    def read_json(self, name: str) -> dict | None:
        if not self.bucket:
            return None
        try:
            body = self.s3.get_object(Bucket=self.bucket, Key=f"{self.base}/{name}")["Body"]
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404", "NotFound"):
                return None
            raise
        return json.loads(body.read())

    def poll_metrics(self) -> list[dict]:
        """Lê só os chunks novos (StartAfter) e devolve as linhas novas."""
        if not self.bucket:
            return []
        prefix = f"{self.base}/metrics/"
        new: list[dict] = []
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix}
            if self._cursor:
                kwargs["StartAfter"] = self._cursor
            resp = self.s3.list_objects_v2(**kwargs)
            for obj in resp.get("Contents", []):
                body = self.s3.get_object(Bucket=self.bucket, Key=obj["Key"])["Body"].read()
                new += [json.loads(line) for line in body.decode().splitlines() if line.strip()]
                self._cursor = obj["Key"]
            if not resp.get("IsTruncated"):
                break
        self.metrics += new
        return new

    def logs(self, tail: int = 50) -> list[dict]:
        streams = self.logs_client.describe_log_streams(
            logGroupName=LOG_GROUP, logStreamNamePrefix=f"{self.job_name}/"
        ).get("logStreams", [])
        events: list[dict] = []
        for stream in streams:
            events += self.logs_client.get_log_events(
                logGroupName=LOG_GROUP,
                logStreamName=stream["logStreamName"],
                limit=tail,
                startFromHead=False,
            ).get("events", [])
        events.sort(key=lambda e: e["timestamp"])
        return events[-tail:]


def billable_so_far(job: dict, now: datetime) -> float:
    """Tempo faturado: o valor da AWS no fim; durante o job, a soma das fases cobradas."""
    if job.get("BillableTimeInSeconds") is not None:
        return float(job["BillableTimeInSeconds"])
    total = 0.0
    for item in job.get("SecondaryStatusTransitions", []):
        if item["Status"] in UNBILLED_PHASES | TERMINAL:
            continue
        start = _parse(item.get("StartTime"))
        end = _parse(item.get("EndTime")) or now
        if start:
            total += max(0.0, (end - start).total_seconds())
    return total


def last_training_metrics(lines: list[dict]) -> dict | None:
    """Última linha com loss (o log final do Trainer traz train_loss e não conta)."""
    return next((line for line in reversed(lines) if "loss" in line["metrics"]), None)


def snapshot(
    job: dict,
    status: dict | None,
    lines: list[dict],
    usd_per_hour: float | None,
    now: datetime | None = None,
) -> dict:
    now = now or datetime.now(UTC)
    state = job["TrainingJobStatus"]
    secondary = job.get("SecondaryStatus", state)
    created = _parse(job.get("CreationTime"))
    end = _parse(job.get("TrainingEndTime")) if state in TERMINAL else None
    billable = billable_so_far(job, now)
    count = job.get("ResourceConfig", {}).get("InstanceCount", 1)
    last = last_training_metrics(lines)
    status = status or {}
    return {
        "job_name": job["TrainingJobName"],
        "status": state,
        "secondary_status": secondary,
        "phase_label": PHASE_SHORT.get(secondary, secondary),
        "terminal": state in TERMINAL,
        "failure_reason": job.get("FailureReason"),
        "instance_type": job.get("ResourceConfig", {}).get("InstanceType"),
        "elapsed_seconds": (end or now).timestamp() - created.timestamp() if created else None,
        "billable_seconds": billable,
        "cost_usd": round(usd_per_hour * billable / 3600 * count, 4) if usd_per_hour else None,
        "cost_is_final": job.get("BillableTimeInSeconds") is not None,
        "step": (last or {}).get("step", status.get("step")),
        "max_steps": status.get("max_steps"),
        "epoch": (last or {}).get("epoch", status.get("epoch")),
        "metrics": {k: v for k, v in (last or {}).get("metrics", {}).items()},
        "script_phase": status.get("phase"),
        "warm_pool": job.get("WarmPoolStatus"),
        "heartbeat": status.get("heartbeat"),
    }


def report(job: dict, timings: dict | None, usd_per_hour: float | None, source: str) -> dict:
    data = breakdown(job, timings)
    data["job_name"] = job.get("TrainingJobName")
    billable = data["billable_seconds"]
    count = job.get("ResourceConfig", {}).get("InstanceCount", 1)
    warm = job.get("WarmPoolStatus")
    if warm:
        retained = warm.get("ResourceRetainedBillableTimeInSeconds")
        data["warm_pool"] = {
            "status": warm.get("Status"),
            "reused_by": warm.get("ReusedByJob"),
            "retained_billable_seconds": retained,
            "retained_usd": round(usd_per_hour * retained / 3600 * count, 4)
            if usd_per_hour and retained
            else None,
        }
    data["cost"] = {
        "usd_per_hour": usd_per_hour,
        "price_source": source,
        "usd": round(usd_per_hour * billable / 3600 * count, 4)
        if usd_per_hour and billable is not None
        else None,
    }
    return data


def report_lines(data: dict) -> list[str]:
    """Texto do relatório final. Fases com menos de 1 s ficam de fora."""
    width = 50
    lines = [
        "Tempo",
        f"  {'Total do job (criação → fim)':<{width}} {format_seconds(data['total_seconds']):>10}",
    ]
    shown = [s for s in data["segments"] if s["seconds"] >= 1]
    for i, seg in enumerate(shown, 1):
        mark = "  <- treino" if seg["key"] == "train" else ""
        label = f"{i:>2}. {seg['label']}"
        lines.append(f"    {label:<{width - 2}} {format_seconds(seg['seconds']):>10}{mark}")
    lines.append(f"  {'Faturado pela AWS':<{width}} {format_seconds(data['billable_seconds']):>10}")
    if data.get("train_seconds") and data.get("total_seconds"):
        share = 100 * data["train_seconds"] / data["total_seconds"]
        lines.append(f"  Treino de fato: {share:.0f}% do tempo total do job")
    cost = data["cost"]
    lines += ["", "Custo"]
    if cost["usd"] is None:
        lines.append(f"  Indisponível (preço: {cost['price_source']})")
    else:
        lines.append(
            f"  US$ {cost['usd']:.4f}  (US$ {cost['usd_per_hour']:.4f}/h, {cost['price_source']})"
        )
    warm = data.get("warm_pool")
    if warm:
        labels = {
            "Available": "disponível (cobrando enquanto espera)",
            "InUse": "em uso",
            "Reused": f"reaproveitado pelo job {warm.get('reused_by')}",
            "Terminated": "encerrado",
        }
        lines += ["", f"Warm pool: {labels.get(warm['status'], warm['status'])}"]
        if warm["retained_billable_seconds"]:
            usd = warm["retained_usd"]
            lines.append(
                f"  Ociosa faturada: {format_seconds(warm['retained_billable_seconds'])}"
                + (f" (US$ {usd:.4f})" if usd is not None else "")
            )
        if warm["status"] == "Available":
            lines.append(
                f"  Para encerrar: iu-ai-engineer warm-pool stop {data.get('job_name', '<job>')}"
            )
    return lines
