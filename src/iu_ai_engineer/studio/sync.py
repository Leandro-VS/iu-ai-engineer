"""Ingestão dos runs do S3 no MLflow local (o "poller" do studio).

Descobre os runs pelo contrato de tracking (`s3://<bucket>/runs/<job>/`), lê o estado do job no
SageMaker e os chunks novos de métricas (cursor guardado no próprio run do MLflow) e, quando o job
termina, grava o relatório de tempo e custo, a memória de GPU real e estimada, o erro classificado
e os artefatos. Runs finalizados não são lidos de novo.

Permissões: as mesmas do `status` (s3:ListBucket/GetObject no bucket de tracking,
sagemaker:DescribeTrainingJob, pricing:GetProducts) e, para os logs, as do `logs`.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from iu_ai_engineer.aws.job_timing import PHASE_LABELS
from iu_ai_engineer.aws.monitor import TERMINAL, RunReader, report, snapshot
from iu_ai_engineer.core.config import RUNS_PREFIX
from iu_ai_engineer.studio.store import (
    CURSOR_TAG,
    FINAL_TAG,
    NO_PROJECT,
    PARAMS_TAG,
    MetricPoint,
    RunStore,
)

log = logging.getLogger("iu_ai_engineer.studio")

# Sobe quando muda o que a ingestão grava: runs de versões anteriores são refeitos do S3 (params
# do MLflow não podem ser regravados com outro valor, então o run antigo é apagado).
SYNC_VERSION = "6"
VERSION_TAG = "iu.sync_version"
MLFLOW_STATUS = {"Completed": "FINISHED", "Failed": "FAILED", "Stopped": "KILLED"}
ARTIFACTS = (
    "environment.json",
    "eval/summary.json",
    "error.json",
    "params.json",
    "hyperparameters.json",
)
PriceFn = Callable[[str], tuple[float | None, str]]
# Métricas da instância que o SageMaker publica no CloudWatch (média por minuto).
CW_NAMESPACE = "/aws/sagemaker/TrainingJobs"
SYSTEM_METRICS = {
    "CPUUtilization": "sys.cpu_pct",
    "MemoryUtilization": "sys.memory_pct",
    "GPUUtilization": "sys.gpu_pct",
    "GPUMemoryUtilization": "sys.gpu_memory_pct",
    "DiskUtilization": "sys.disk_pct",
}
CW_CURSOR_TAG = "iu.system_metrics_cursor"
CW_ERROR_TAG = "iu.system_metrics_error"
# Sem permissão no CloudWatch, o sync tenta de novo a cada 5 min (a permissão pode ter sido dada
# com o studio aberto); o botão ↻ Atualizar tenta na hora.
CW_RETRY_SECONDS = 300.0


@dataclass
class SyncResult:
    job_name: str
    action: str  # "criado", "atualizado", "finalizado", "ignorado" ou "erro"
    status: str | None = None
    new_lines: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ms(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return int(value.timestamp() * 1000)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return int(parsed.timestamp() * 1000)


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def metric_points(lines: list[dict]) -> list[MetricPoint]:
    """Converte as linhas dos chunks em pontos do MLflow (só valores numéricos)."""
    points = []
    now = int(time.time() * 1000)
    for line in lines:
        step = int(line.get("step") or 0)
        ts = _ms(line.get("ts")) or now
        values = dict(line.get("metrics") or {})
        if line.get("epoch") is not None:
            values.setdefault("epoch", line["epoch"])
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, int | float):
                continue
            if value != value:  # NaN: o MLflow aceita, mas a curva fica sem o ponto
                continue
            points.append(MetricPoint(key, float(value), step, ts))
    return points


def job_spec(plan: dict | None) -> dict[str, Any]:
    """O job.yaml resolvido, que o plano guarda em `config.spec`."""
    config = (plan or {}).get("config") or {}
    return config.get("spec", config)


CACHE_KIND = "model_cache"


def is_cache_plan(plan: dict | None) -> bool:
    return bool(plan) and plan.get("kind") == CACHE_KIND


def run_params(plan: dict | None) -> dict[str, Any]:
    """Params do run: job.yaml (sem os hiperparâmetros) e hiperparâmetros com `hp.`."""
    if is_cache_plan(plan):
        model = plan.get("model") or {}
        return {f"cache.{k}": v for k, v in model.items() if v is not None}
    config = dict(job_spec(plan))
    hp = config.pop("hyperparameters", None) or {}
    params = {f"config.{k}": v for k, v in flatten(config).items()}
    params.update({f"hp.{k}": v for k, v in hp.items()})
    return params


def plan_tags(plan: dict | None) -> dict[str, Any]:
    if not plan:
        return {}
    if is_cache_plan(plan):
        # Job de cache do modelo (baixa do Hub para models/ no S3) antes do treino.
        model = plan.get("model") or {}
        return {
            "iu.kind": CACHE_KIND,
            "iu.base_model": model.get("model_id"),
            "iu.cache_commit": model.get("commit"),
            "iu.cache_uri": model.get("s3_uri"),
            "iu.for_job": plan.get("for_job"),
            "iu.instance_type": plan.get("instance_type"),
            "iu.submitted_by": plan.get("submitted_by"),
            "iu.submitted_at": plan.get("submitted_at"),
        }
    config = job_spec(plan)
    sizing = plan.get("sizing") or {}
    return {
        "iu.task": config.get("task"),
        "iu.base_model": config.get("base_model"),
        "iu.instance_type": config.get("instance_type"),
        "iu.image": (plan.get("image") or {}).get("value"),
        "iu.plan_hash": plan.get("hash"),
        "iu.submitted_by": plan.get("submitted_by"),
        "iu.submitted_at": plan.get("submitted_at"),
        "iu.cache_job_name": plan.get("cache_job_name"),
        # Dataset que veio de um arquivo local: onde ele ficou no bucket.
        "iu.train_data_s3": next(
            (d.get("s3_uri") for d in plan.get("datasets") or [] if d.get("field") == "train_data"),
            None,
        ),
        "iu.checkpoint_uri": plan.get("checkpoint_uri"),
        "iu.sizing": {
            k: sizing.get(k)
            for k in ("gpu", "vram_gib", "usable_gib", "memory", "fits", "train_seconds")
            if k in sizing
        }
        or None,
    }


class StudioSync:
    def __init__(
        self,
        store: RunStore,
        session: Any,
        bucket: str,
        price_fn: PriceFn | None = None,
        reader_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.store = store
        self.session = session
        self.bucket = bucket
        self.s3 = session.client("s3") if session is not None else None
        self._price_fn = price_fn
        self._prices: dict[str, tuple[float | None, str]] = {}
        self._reader_factory = reader_factory or (lambda name: RunReader(session, name, bucket))
        self.cloudwatch = session.client("cloudwatch") if session is not None else None
        self._cw_error: str | None = None
        self._cw_error_at = 0.0
        self._readers: dict[str, Any] = {}
        self.last_sync: datetime | None = None
        self.last_results: list[SyncResult] = []
        self._lock = threading.Lock()

    # --- descoberta ----------------------------------------------------------------------------

    def discover(self) -> list[str]:
        names: list[str] = []
        token = None
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": f"{RUNS_PREFIX}/", "Delimiter": "/"}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self.s3.list_objects_v2(**kwargs)
            for common in resp.get("CommonPrefixes", []):
                name = common["Prefix"][len(RUNS_PREFIX) + 1 :].rstrip("/")
                if name:
                    names.append(name)
            token = resp.get("NextContinuationToken")
            if not resp.get("IsTruncated"):
                break
        return names

    def price(self, instance_type: str | None) -> tuple[float | None, str]:
        if not instance_type:
            return None, "indisponível"
        if instance_type not in self._prices:
            if self._price_fn is not None:
                self._prices[instance_type] = self._price_fn(instance_type)
            else:
                from iu_ai_engineer.aws.pricing import training_price

                region = getattr(self.session, "region_name", None) or "us-east-1"
                found = training_price(self.session, instance_type, region)
                self._prices[instance_type] = (found.usd_per_hour, found.source)
        return self._prices[instance_type]

    # --- ingestão ------------------------------------------------------------------------------

    def sync_all(self, progress: Callable[[int, int, str], None] | None = None) -> list[SyncResult]:
        """Sincroniza todos os runs. `progress(feitos, total, job)` acompanha (usado pelo CLI)."""
        with self._lock:
            results = []
            try:
                names = self.discover()
            except Exception as exc:  # sem rede, sem permissão, bucket errado
                log.warning("Não consegui listar os runs em s3://%s/runs/: %s", self.bucket, exc)
                self.last_results = [SyncResult("*", "erro", error=str(exc))]
                return self.last_results
            for i, name in enumerate(names):
                if progress:
                    progress(i, len(names), name)
                results.append(self.sync_job(name))
            if progress:
                progress(len(names), len(names), "")
            self.last_sync = datetime.now(UTC)
            self.last_results = results
            return results

    def sync_one(self, name: str) -> SyncResult:
        """Sincroniza só um run agora (ex.: link direto para um job que acabou de ser enviado)."""
        with self._lock:
            return self.sync_job(name)

    def refresh_job(self, name: str) -> SyncResult:
        """Atualização forçada de um run (botão na aba Run): relê o job e o S3 agora.

        Um run já finalizado é apagado e reconstruído do zero (o sync normal não o relê).
        """
        with self._lock:
            self._cw_error = None  # tenta o CloudWatch de novo agora
            return self.sync_job(name, force=True)

    def sync_job(self, name: str, force: bool = False) -> SyncResult:
        try:
            return self._sync_job(name, force)
        except Exception as exc:
            log.warning("Falha ao sincronizar %s: %s", name, exc)
            return SyncResult(name, "erro", error=str(exc))

    def _sync_job(self, name: str, force: bool = False) -> SyncResult:
        existing = self.store.find_run(name)
        tags = dict(existing.data.tags) if existing else {}
        outdated = tags.get(VERSION_TAG) != SYNC_VERSION
        if existing is not None and (outdated or (force and tags.get(FINAL_TAG) == "true")):
            self.store.delete_run(existing.info.run_id)
            self._readers.pop(name, None)
            existing, tags = None, {}
        if tags.get(FINAL_TAG) == "true":
            return SyncResult(name, "ignorado", status=tags.get("iu.status"))

        reader = self._readers.get(name)
        if reader is None:
            reader = self._reader_factory(name)
            reader._cursor = tags.get(CURSOR_TAG) or None
            self._readers[name] = reader

        try:
            job = reader.describe()
        except Exception as exc:
            job = None
            describe_error = str(exc)
        else:
            describe_error = None

        action = "atualizado"
        if existing is None:
            plan = reader.read_json("plan.json")
            project = job_spec(plan).get("project") or (plan or {}).get("tags", {}).get("project")
            start = _ms((job or {}).get("CreationTime")) or _ms((plan or {}).get("submitted_at"))
            run_id = self.store.create_run(name, project or NO_PROJECT, start)
            self.store.set_tags(run_id, {VERSION_TAG: SYNC_VERSION})
            # Prompts do playground gravados antes de o run ser (re)criado voltam para o run.
            with contextlib.suppress(Exception):
                exp_id = self.store.experiment_id(project or NO_PROJECT)
                self.store.relink_traces(name, run_id, exp_id)
            action = "criado"
        else:
            run_id = existing.info.run_id
            plan = None

        if tags.get(PARAMS_TAG) != "true":
            plan = plan if plan is not None else reader.read_json("plan.json")
            if plan:
                self.store.log_params(run_id, run_params(plan))
                self.store.log_json(run_id, plan, "plan.json")
            self.store.set_tags(run_id, {**plan_tags(plan), PARAMS_TAG: "true"})

        new_lines = reader.poll_metrics()
        if new_lines:
            self.store.log_metrics(run_id, metric_points(new_lines))

        if job is None:
            self.store.set_tags(
                run_id,
                {
                    "iu.status": "Desconhecido",
                    "iu.describe_error": describe_error,
                    CURSOR_TAG: reader._cursor,
                },
            )
            return SyncResult(
                name, action, status="Desconhecido", new_lines=len(new_lines), error=describe_error
            )

        instance = job.get("ResourceConfig", {}).get("InstanceType")
        usd, source = self.price(instance)
        self._sync_system_metrics(run_id, name, job, tags)
        self._sync_cache_job(run_id, tags)
        status_json = reader.read_json("status.json")
        snap = snapshot(job, status_json, reader.metrics, usd)
        snap_tag = {
            k: snap.get(k)
            for k in (
                "status",
                "secondary_status",
                "phase_label",
                "terminal",
                "failure_reason",
                "instance_type",
                "elapsed_seconds",
                "billable_seconds",
                "cost_usd",
                "cost_is_final",
                "step",
                "max_steps",
                "epoch",
                "metrics",
                "script_phase",
                "heartbeat",
            )
        }
        tags_now: dict[str, Any] = {
            "iu.status": job["TrainingJobStatus"],
            "iu.phase": job.get("SecondaryStatus"),
            "iu.phase_label": snap["phase_label"],
            "iu.instance_type": instance,
            "iu.snapshot": snap_tag,
            "iu.phases": live_phases(job),
            "iu.failure_reason": job.get("FailureReason"),
            # Onde o SageMaker grava o modelo treinado (o conteúdo de /opt/ml/model, em .tar.gz).
            "iu.output_path": (job.get("OutputDataConfig") or {}).get("S3OutputPath"),
            "iu.model_artifacts": (job.get("ModelArtifacts") or {}).get("S3ModelArtifacts"),
            "iu.synced_at": datetime.now(UTC).isoformat(timespec="seconds"),
            CURSOR_TAG: reader._cursor,
        }
        if job["TrainingJobStatus"] not in TERMINAL:
            self.store.set_tags(run_id, tags_now)
            return SyncResult(
                name, action, status=job["TrainingJobStatus"], new_lines=len(new_lines)
            )

        # Job terminado: relatório, memória real × estimada, erro e artefatos; depois finaliza.
        summary = reader.read_json("eval/summary.json") or {}
        final = report(job, summary.get("timings"), usd, source)
        error = reader.read_json("error.json")
        tags_now.update(
            {
                "iu.report": {
                    k: final.get(k)
                    for k in (
                        "total_seconds",
                        "billable_seconds",
                        "train_seconds",
                        "segments",
                        "cost",
                        "warm_pool",
                    )
                },
                "iu.error": error,
            }
        )
        end_ms = _ms(job.get("TrainingEndTime")) or int(time.time() * 1000)
        finals: dict[str, float | None] = {
            "iu.cost_usd": final["cost"]["usd"],
            "iu.billable_seconds": final.get("billable_seconds"),
            "iu.total_seconds": final.get("total_seconds"),
            "iu.train_seconds": final.get("train_seconds"),
            "iu.mean_train_loss": summary.get("mean_train_loss"),
        }
        memory = summary.get("gpu_memory") or {}
        finals["iu.gpu_peak_reserved_gib"] = memory.get("peak_reserved_gib")
        finals["iu.gpu_peak_allocated_gib"] = memory.get("peak_allocated_gib")
        estimated = self.store.client.get_run(run_id).data.tags.get("iu.sizing") or ""
        finals.update(_estimates(estimated))
        self.store.log_metrics(
            run_id,
            [MetricPoint(k, float(v), 0, end_ms) for k, v in finals.items() if v is not None],
        )
        for artifact in ARTIFACTS:
            data = reader.read_json(artifact)
            if data:
                self.store.log_json(run_id, data, artifact)
        artifacts = (job.get("ModelArtifacts") or {}).get("S3ModelArtifacts")
        is_cache = self.store.client.get_run(run_id).data.tags.get("iu.kind") == CACHE_KIND
        if job["TrainingJobStatus"] == "Completed" and artifacts and not is_cache:
            tags_now.update(
                self._log_model(run_id, name, artifacts, plan_tags_of(self.store, run_id))
            )
        tags_now[FINAL_TAG] = "true"
        self.store.set_tags(run_id, tags_now)
        self.store.finish(run_id, MLFLOW_STATUS.get(job["TrainingJobStatus"], "FAILED"), end_ms)
        self._readers.pop(name, None)
        return SyncResult(
            name, "finalizado", status=job["TrainingJobStatus"], new_lines=len(new_lines)
        )

    def _log_model(self, run_id: str, name: str, uri: str, info: dict[str, Any]) -> dict:
        """Registra no MLflow onde está o modelo treinado (fica no S3; o studio nunca o baixa).

        Grava `model/location.json` (URI, tamanho, comando de download) nos artefatos do run e um
        LoggedModel "externo" ligado ao run, apontando para o S3. O tamanho vem do HeadObject
        (só metadados).
        """
        result: dict[str, Any] = {}
        location: dict[str, Any] = {"s3_uri": uri, "download": f"aws s3 cp {uri} ."}
        try:
            bucket, key = _split_s3(uri)
            size = self.s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
            location["bytes"] = size
            result["iu.model_bytes"] = size
        except Exception as exc:  # sem permissão no bucket de saída: segue sem o tamanho
            log.warning("Não consegui ler o tamanho do modelo de %s: %s", name, exc)
        try:
            params = {"base_model": info.get("iu.base_model"), "task": info.get("iu.task")}
            result["iu.model_id"] = self.store.log_model(run_id, name, uri, params)
        except Exception as exc:
            log.warning("Não consegui registrar o modelo de %s: %s", name, exc)
            result["iu.model_error"] = str(exc)
        self.store.log_json(run_id, location, "model/location.json")
        return result

    def _sync_cache_job(self, run_id: str, tags: dict[str, str]) -> None:
        """Treino precedido de um job de cache: tempo e custo dele, para somar ao run."""
        name = tags.get("iu.cache_job_name") or self.store.client.get_run(run_id).data.tags.get(
            "iu.cache_job_name"
        )
        if not name:
            return
        known = tags.get("iu.cache")
        if known and '"terminal": true' in known:
            return
        try:
            job = self._reader_factory(name).describe()
        except Exception as exc:  # sem permissão, job antigo já expurgado
            log.warning("Não consegui ler o job de cache %s: %s", name, exc)
            return
        instance = (job.get("ResourceConfig") or {}).get("InstanceType")
        usd, _ = self.price(instance)
        self.store.set_tags(run_id, {"iu.cache": cache_info(job, usd)})

    def _sync_system_metrics(self, run_id: str, name: str, job: dict, tags: dict) -> None:
        """CPU, memória, GPU e disco da instância (CloudWatch), só os pontos novos."""
        if self._cw_error and time.monotonic() - self._cw_error_at >= CW_RETRY_SECONDS:
            self._cw_error = None
        if self.cloudwatch is None or self._cw_error:
            if self._cw_error and tags.get(CW_ERROR_TAG) != self._cw_error:
                self.store.set_tags(run_id, {CW_ERROR_TAG: self._cw_error})
            return
        start = job.get("CreationTime")
        if not isinstance(start, datetime):
            return
        end = job.get("TrainingEndTime") or datetime.now(UTC)
        after = int(tags.get(CW_CURSOR_TAG) or 0)
        try:
            points, last = system_points(self.cloudwatch, name, start, end, after)
        except Exception as exc:  # sem cloudwatch:GetMetricData, sem rede
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            self._cw_error = (
                "sem permissão cloudwatch:GetMetricData" if "AccessDenied" in code else str(exc)
            )
            self._cw_error_at = time.monotonic()
            self.store.set_tags(run_id, {CW_ERROR_TAG: self._cw_error})
            return
        if tags.get(CW_ERROR_TAG):  # a permissão chegou: o aviso some
            self.store.delete_tag(run_id, CW_ERROR_TAG)
        if points:
            self.store.log_metrics(run_id, points)
            self.store.set_tags(run_id, {CW_CURSOR_TAG: str(last)})

    # --- uso pela UI ----------------------------------------------------------------------------

    def logs(self, name: str, tail: int = 200) -> list[dict]:
        reader = self._readers.get(name) or self._reader_factory(name)
        return reader.logs(tail)

    def run_forever(self, interval: float, stop: threading.Event, wait_first: bool = False) -> None:
        if wait_first:  # o CLI já sincronizou antes de abrir a UI
            stop.wait(interval)
        while not stop.is_set():
            self.sync_all()
            stop.wait(interval)


def system_points(
    cloudwatch: Any, job_name: str, start: datetime, end: datetime, after_ms: int
) -> tuple[list[MetricPoint], int]:
    """Pontos das métricas da instância depois de `after_ms`; passo = minutos desde a criação."""
    names = list(SYSTEM_METRICS)
    queries = [
        {
            "Id": f"m{i}",
            "Label": metric,
            "MetricStat": {
                "Metric": {
                    "Namespace": CW_NAMESPACE,
                    "MetricName": metric,
                    "Dimensions": [{"Name": "Host", "Value": f"{job_name}/algo-1"}],
                },
                "Period": 60,
                "Stat": "Average",
            },
            "ReturnData": True,
        }
        for i, metric in enumerate(names)
    ]
    points: list[MetricPoint] = []
    last = after_ms
    token = None
    while True:
        kwargs: dict[str, Any] = {
            "MetricDataQueries": queries,
            "StartTime": start,
            "EndTime": end,
            "ScanBy": "TimestampAscending",
        }
        if token:
            kwargs["NextToken"] = token
        resp = cloudwatch.get_metric_data(**kwargs)
        for result in resp.get("MetricDataResults", []):
            key = SYSTEM_METRICS.get(result.get("Label") or names[int(result["Id"][1:])])
            for ts, value in zip(
                result.get("Timestamps", []), result.get("Values", []), strict=False
            ):
                ms = _ms(ts) or 0
                if ms <= after_ms or key is None:
                    continue
                step = max(0, int((ts - start).total_seconds() // 60))
                points.append(MetricPoint(key, float(value), step, ms))
                last = max(last, ms)
        token = resp.get("NextToken")
        if not token:
            break
    return points, last


def cache_info(job: dict, usd_per_hour: float | None, now: datetime | None = None) -> dict:
    """Resumo do job de cache para o run do treino: estado, tempo, tempo faturado e custo."""
    now = now or datetime.now(UTC)
    created, ended = job.get("CreationTime"), job.get("TrainingEndTime")
    seconds = None
    if isinstance(created, datetime):
        seconds = round(((ended if isinstance(ended, datetime) else now) - created).total_seconds())
    billable = job.get("BillableTimeInSeconds")
    if billable is None and isinstance(job.get("TrainingStartTime"), datetime):
        stop = ended if isinstance(ended, datetime) else now
        billable = round((stop - job["TrainingStartTime"]).total_seconds())
    cost = billable * usd_per_hour / 3600 if billable is not None and usd_per_hour else None
    return {
        "job": job.get("TrainingJobName"),
        "status": job.get("TrainingJobStatus"),
        "terminal": job.get("TrainingJobStatus") in TERMINAL,
        "seconds": seconds,
        "billable_seconds": billable,
        "cost_usd": round(cost, 4) if cost is not None else None,
        "instance_type": (job.get("ResourceConfig") or {}).get("InstanceType"),
    }


def live_phases(job: dict, now: datetime | None = None) -> list[dict]:
    """Fases do SageMaker até agora, para a linha do tempo do studio; a fase em curso fica aberta
    (`open`) e conta até `now`."""
    now = now or datetime.now(UTC)
    running = job.get("TrainingJobStatus") not in TERMINAL
    out = []
    for item in job.get("SecondaryStatusTransitions", []):
        status, start, end = item.get("Status"), item.get("StartTime"), item.get("EndTime")
        if status in ("Completed", "Failed", "Stopped", "Stopping") or not isinstance(
            start, datetime
        ):
            continue
        is_open = end is None and running
        stop = end or (now if is_open else job.get("TrainingEndTime") or now)
        out.append(
            {
                "key": status,
                "label": PHASE_LABELS.get(status, status),
                "seconds": round(max(0.0, (stop - start).total_seconds()), 1),
                "open": is_open,
            }
        )
    return out


def _split_s3(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key


def plan_tags_of(store: RunStore, run_id: str) -> dict[str, str]:
    return dict(store.client.get_run(run_id).data.tags)


def _estimates(sizing_tag: str) -> dict[str, float | None]:
    import json

    try:
        sizing = json.loads(sizing_tag) if sizing_tag else {}
    except ValueError:
        sizing = {}
    memory = sizing.get("memory") or {}
    total = memory.get("total")
    return {
        "iu.gpu_estimated_gib": float(total) if isinstance(total, int | float) else None,
        "iu.train_seconds_estimated": sizing.get("train_seconds"),
    }
