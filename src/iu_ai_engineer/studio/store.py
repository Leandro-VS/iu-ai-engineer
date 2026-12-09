"""Armazenamento local dos runs do studio: MLflow com SQLite em ~/.iu-ai-engineer.

Cada training job vira um run do MLflow, num experimento por projeto (`project` do job.yaml).
O run guarda:
- params: a configuração do job.yaml (`config.*`) e os hiperparâmetros (`hp.*`);
- métricas: as linhas dos chunks do S3 (loss, learning_rate, grad_norm...), com passo e horário,
  e no fim o custo, os tempos e a memória de GPU (`iu.*`);
- tags `iu.*`: estado do job, fase, snapshot e relatório em JSON, erro classificado, cursor dos
  chunks já lidos (para a ingestão continuar de onde parou);
- artefatos: plan.json, environment.json, eval/summary.json, error.json, params.json.

O MLflow é o armazenamento: a UI principal é a do studio (Gradio), e a UI do próprio MLflow fica
embutida na aba MLflow (ver `server.py`).

Nomes das métricas no MLflow: a UI dele agrupa os gráficos pelo prefixo antes da "/" e ordena por
nome. Os prefixos numerados deixam a ordem: (1) treino (epoch, loss, grad_norm e as demais, todas
numeradas); (2) memória e uso da instância; (3) custo e tempo. O studio usa os nomes curtos
(`loss`, `iu.cost_usd`, `sys.memory_pct`...) e converte na leitura e na escrita.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Sem telemetria do MLflow nem do Gradio em máquina corporativa.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# As migrações do SQLite do MLflow e do alembic logam em INFO a cada abertura.
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")


def _quiet_logs() -> None:
    for name in ("mlflow", "alembic"):
        logging.getLogger(name).setLevel(logging.WARNING)


JOB_TAG = "iu.job_name"
CURSOR_TAG = "iu.metrics_cursor"
FINAL_TAG = "iu.final"
PARAMS_TAG = "iu.params_logged"
NO_PROJECT = "sem-projeto"
MAX_TAG_LEN = 7900  # o MLflow limita o valor da tag em 8000 caracteres
MAX_PARAM_LEN = 6000
MAX_BATCH = 1000  # limite de métricas por log_batch
# Na UI do MLflow 3, experimentos sem tipo abrem no modo GenAI (traces); este tag faz abrir na
# lista de runs, que é o caso de treino.
# Seções dos gráficos na UI do MLflow (sem acento: o nome da métrica vira parte da URL). A UI
# ordena por nome, então as métricas do treino levam um número com dois dígitos ("02." vem antes
# de "10."); métricas novas, que não estão na lista, entram no fim (99) em ordem alfabética.
SECTION_TRAIN = "1. treino"
SECTION_RESOURCES = "2. memoria e uso"
SECTION_COST = "3. custo e tempo"
TRAIN_ORDER = (
    "epoch",
    "loss",
    "grad_norm",
    "learning_rate",
    "iu.mean_train_loss",
    "train_loss",
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
    "total_flos",
)
TRAIN_LABELS = {"iu.mean_train_loss": "loss_media"}
OTHER_TRAIN = 99
FIXED_NAMES = {
    **{
        key: f"{SECTION_TRAIN}/{i:02d}. {TRAIN_LABELS.get(key, key)}"
        for i, key in enumerate(TRAIN_ORDER, 1)
    },
    "sys.memory_pct": f"{SECTION_RESOURCES}/cpu_memoria_pct",
    "sys.gpu_memory_pct": f"{SECTION_RESOURCES}/gpu_memoria_pct",
    "iu.gpu_peak_reserved_gib": f"{SECTION_RESOURCES}/gpu_memoria_pico_reservada_gib",
    "iu.gpu_peak_allocated_gib": f"{SECTION_RESOURCES}/gpu_memoria_pico_alocada_gib",
    "iu.gpu_estimated_gib": f"{SECTION_RESOURCES}/gpu_memoria_estimada_gib",
    "sys.cpu_pct": f"{SECTION_RESOURCES}/uso_cpu_pct",
    "sys.gpu_pct": f"{SECTION_RESOURCES}/uso_gpu_pct",
    "sys.disk_pct": f"{SECTION_RESOURCES}/uso_disco_pct",
    "iu.cost_usd": f"{SECTION_COST}/custo_usd",
    "iu.billable_seconds": f"{SECTION_COST}/tempo_faturado_s",
    "iu.total_seconds": f"{SECTION_COST}/tempo_total_s",
    "iu.train_seconds": f"{SECTION_COST}/tempo_treino_s",
    "iu.train_seconds_estimated": f"{SECTION_COST}/tempo_treino_estimado_s",
}
_REVERSE = {v: k for k, v in FIXED_NAMES.items()}


def mlflow_name(key: str) -> str:
    """Nome curto do studio → nome da métrica no MLflow (com a seção e o número)."""
    if key in FIXED_NAMES:
        return FIXED_NAMES[key]
    return f"{SECTION_TRAIN}/{OTHER_TRAIN}. {key}"


def canonical_name(name: str) -> str:
    """Nome da métrica no MLflow → nome curto do studio."""
    if name in _REVERSE:
        return _REVERSE[name]
    if name.startswith(f"{SECTION_TRAIN}/"):
        return name.split("/", 1)[1].split(". ", 1)[-1]
    return name


KIND_TAG = "mlflow.experimentKind"
KIND_TRAINING = "custom_model_development"


def studio_home() -> Path:
    return Path(os.environ.get("IU_AI_ENGINEER_HOME", "~/.iu-ai-engineer")).expanduser()


def tracking_uri(home: Path | None = None) -> str:
    return f"sqlite:///{(home or studio_home()) / 'mlflow.db'}"


@dataclass
class RunRecord:
    """Um run do studio, montado a partir do MLflow (o que a UI precisa, sem chamar a AWS)."""

    run_id: str
    experiment_id: str
    job_name: str
    project: str
    start_ms: int | None
    end_ms: int | None
    mlflow_status: str
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]  # último valor de cada métrica

    def tag_json(self, name: str) -> dict | None:
        raw = self.tags.get(name)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return None

    @property
    def status(self) -> str:
        return self.tags.get("iu.status", "Desconhecido")

    @property
    def snapshot(self) -> dict:
        return self.tag_json("iu.snapshot") or {}

    @property
    def report(self) -> dict:
        return self.tag_json("iu.report") or {}

    @property
    def error(self) -> dict | None:
        return self.tag_json("iu.error")

    @property
    def sizing(self) -> dict:
        return self.tag_json("iu.sizing") or {}

    @property
    def hyperparameters(self) -> dict[str, str]:
        return {k[3:]: v for k, v in self.params.items() if k.startswith("hp.")}

    @property
    def config(self) -> dict[str, str]:
        return {k[7:]: v for k, v in self.params.items() if k.startswith("config.")}


@dataclass
class MetricPoint:
    key: str
    value: float
    step: int
    timestamp_ms: int


class RunStore:
    def __init__(self, home: Path | None = None) -> None:
        from mlflow.tracking import MlflowClient

        _quiet_logs()  # depois do import: o MLflow configura o próprio logger ao ser importado
        self.home = home or studio_home()
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "mlartifacts").mkdir(exist_ok=True)
        self.uri = tracking_uri(self.home)
        self.client = MlflowClient(tracking_uri=self.uri)
        self._experiments: dict[str, str] = {}
        self._mark_training_experiments()

    def _mark_training_experiments(self) -> None:
        for exp in self.client.search_experiments():
            if exp.name != "Default" and exp.tags.get(KIND_TAG) != KIND_TRAINING:
                self.client.set_experiment_tag(exp.experiment_id, KIND_TAG, KIND_TRAINING)

    # --- experimentos e runs -------------------------------------------------------------------

    def experiment_id(self, project: str) -> str:
        project = project or NO_PROJECT
        if project in self._experiments:
            return self._experiments[project]
        found = self.client.get_experiment_by_name(project)
        if found is not None:
            exp_id = found.experiment_id
        else:
            location = (self.home / "mlartifacts" / project).as_uri()
            exp_id = self.client.create_experiment(
                project, artifact_location=location, tags={KIND_TAG: KIND_TRAINING}
            )
        self._experiments[project] = exp_id
        return exp_id

    def _experiment_ids(self) -> list[str]:
        return [e.experiment_id for e in self.client.search_experiments()]

    def find_run(self, job_name: str) -> Any | None:
        ids = self._experiment_ids()
        if not ids:
            return None
        runs = self.client.search_runs(
            ids, filter_string=f"tags.`{JOB_TAG}` = '{_quote(job_name)}'", max_results=1
        )
        return runs[0] if runs else None

    def create_run(self, job_name: str, project: str, start_ms: int | None) -> str:
        run = self.client.create_run(
            self.experiment_id(project),
            start_time=start_ms,
            tags={"mlflow.runName": job_name, JOB_TAG: job_name, "iu.project": project},
        )
        return run.info.run_id

    # --- escrita -------------------------------------------------------------------------------

    def set_tags(self, run_id: str, tags: dict[str, Any]) -> None:
        from mlflow.entities import RunTag

        items = [RunTag(k, _tag_value(v)) for k, v in tags.items() if v is not None]
        for i in range(0, len(items), MAX_BATCH):
            self.client.log_batch(run_id, tags=items[i : i + MAX_BATCH])

    def delete_tag(self, run_id: str, key: str) -> None:
        self.client.delete_tag(run_id, key)

    def log_params(self, run_id: str, params: dict[str, Any]) -> None:
        from mlflow.entities import Param

        items = [
            Param(k[:250], _text(v)[:MAX_PARAM_LEN]) for k, v in params.items() if v is not None
        ]
        for i in range(0, len(items), 100):
            self.client.log_batch(run_id, params=items[i : i + 100])

    def log_metrics(self, run_id: str, points: list[MetricPoint]) -> None:
        from mlflow.entities import Metric

        items = [Metric(mlflow_name(p.key), p.value, p.timestamp_ms, p.step) for p in points]
        for i in range(0, len(items), MAX_BATCH):
            self.client.log_batch(run_id, metrics=items[i : i + MAX_BATCH])

    def log_json(self, run_id: str, data: dict, name: str) -> None:
        self.client.log_dict(run_id, data, name)

    def log_model(self, run_id: str, name: str, s3_uri: str, params: dict[str, Any]) -> str:
        """Registra o modelo treinado como LoggedModel externo do MLflow, ligado ao run.

        Os pesos ficam no S3 (`iu.s3_uri`); nada é copiado para o disco local.
        """
        from mlflow.entities import LoggedModelOutput, LoggedModelStatus

        run = self.client.get_run(run_id)
        model = self.client.create_logged_model(
            run.info.experiment_id,
            name=name,
            source_run_id=run_id,
            tags={"mlflow.model.isExternal": "true", "iu.s3_uri": s3_uri},
            params={k: _text(v) for k, v in params.items() if v is not None},
            model_type="lora-adapter",
        )
        self.client.finalize_logged_model(model.model_id, LoggedModelStatus.READY)
        self.client.log_outputs(run_id, [LoggedModelOutput(model.model_id, step=0)])
        return model.model_id

    # --- playground (F4) ------------------------------------------------------------------------

    def log_playground(
        self,
        job_name: str,
        project: str | None,
        request: dict[str, Any],
        results: list[dict[str, Any]],
        started_ns: int | None = None,
    ) -> str:
        """Grava um prompt do playground como trace no experimento do run (ligado ao run).

        Um trace por prompt: o span raiz tem o pedido; cada variante (modelo treinado, modelo
        base) é um span filho com a resposta, a latência e o uso de tokens. O trace leva a tag
        `iu.job_name`, então volta a ser ligado ao run se o studio reconstruir o run.
        """
        import time

        import mlflow

        mlflow.set_tracking_uri(self.uri)
        run = self.find_run(job_name)
        experiment = run.info.experiment_id if run else self.experiment_id(project or NO_PROJECT)
        started_ns = started_ns or time.time_ns()
        root = self.client.start_trace(
            "playground",
            span_type="CHAIN",
            inputs=request,
            tags={JOB_TAG: job_name, "iu.kind": "playground"},
            experiment_id=experiment,
            start_time_ns=started_ns,
            run_id=run.info.run_id if run else None,
        )
        outputs: dict[str, Any] = {}
        for item in results:
            span = self.client.start_span(
                item["variant"],
                trace_id=root.trace_id,
                parent_id=root.span_id,
                span_type="LLM",
                inputs={"messages": request.get("messages"), "component": item.get("component")},
                start_time_ns=started_ns,
            )
            self.client.end_span(
                root.trace_id,
                span.span_id,
                outputs={"text": item.get("text"), "error": item.get("error")},
                attributes={
                    "latency_ms": item.get("latency_ms"),
                    "usage": item.get("usage"),
                    "endpoint": request.get("endpoint"),
                },
                status="ERROR" if item.get("error") else "OK",
                end_time_ns=started_ns + int((item.get("latency_ms") or 0) * 1e6),
            )
            outputs[item["variant"]] = item.get("text")
        self.client.end_trace(root.trace_id, outputs=outputs)
        # A exportação dos spans é assíncrona: sem o flush, o CLI sai antes de gravar.
        mlflow.flush_trace_async_logging()
        return root.trace_id

    def relink_traces(self, job_name: str, run_id: str, experiment_id: str) -> int:
        """Liga ao run (re)criado os traces do playground deste job."""
        traces = self.client.search_traces(
            locations=[experiment_id],
            filter_string=f"tags.`{JOB_TAG}` = '{_quote(job_name)}'",
            max_results=500,
            include_spans=False,
        )
        ids = [t.info.trace_id for t in traces]
        for start in range(0, len(ids), 100):
            self.client.link_traces_to_run(ids[start : start + 100], run_id)
        return len(ids)

    def delete_run(self, run_id: str) -> None:
        """Apaga o run e os modelos registrados por ele (usado ao reconstruir runs antigos)."""
        exp_id = self.client.get_run(run_id).info.experiment_id
        for model in self.client.search_logged_models([exp_id]):
            if model.source_run_id == run_id:
                self.client.delete_logged_model(model.model_id)
        self.client.delete_run(run_id)

    def finish(self, run_id: str, status: str, end_ms: int | None) -> None:
        self.client.set_terminated(run_id, status=status, end_time=end_ms)

    # --- leitura -------------------------------------------------------------------------------

    def records(self, max_results: int = 500) -> list[RunRecord]:
        ids = self._experiment_ids()
        if not ids:
            return []
        runs = self.client.search_runs(
            ids, order_by=["attributes.start_time DESC"], max_results=max_results
        )
        names = {e.experiment_id: e.name for e in self.client.search_experiments()}
        out = []
        for run in runs:
            tags = dict(run.data.tags)
            if JOB_TAG not in tags:
                continue
            out.append(
                RunRecord(
                    run_id=run.info.run_id,
                    experiment_id=run.info.experiment_id,
                    job_name=tags[JOB_TAG],
                    project=names.get(run.info.experiment_id, NO_PROJECT),
                    start_ms=run.info.start_time,
                    end_ms=run.info.end_time,
                    mlflow_status=run.info.status,
                    tags=tags,
                    params=dict(run.data.params),
                    metrics={canonical_name(k): v for k, v in run.data.metrics.items()},
                )
            )
        return out

    def record(self, job_name: str) -> RunRecord | None:
        run = self.find_run(job_name)
        if run is None:
            return None
        return next((r for r in self.records() if r.run_id == run.info.run_id), None)

    def history(self, run_id: str, key: str) -> list[tuple[int, float]]:
        """(passo, valor) de uma métrica, em ordem de passo."""
        points = self.client.get_metric_history(run_id, mlflow_name(key))
        return sorted(((m.step, m.value) for m in points), key=lambda p: p[0])

    def metric_keys(self, run_id: str) -> list[str]:
        run = self.client.get_run(run_id)
        keys = (canonical_name(k) for k in run.data.metrics)
        return sorted(k for k in keys if not k.startswith(("iu.", "sys.")))


def _quote(text: str) -> str:
    return text.replace("'", "\\'")


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _tag_value(value: Any) -> str:
    text = _text(value)
    if len(text) > MAX_TAG_LEN:
        text = text[:MAX_TAG_LEN]
    return text
