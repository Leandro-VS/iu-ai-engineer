"""Mundo simulado da AWS para as evals das skills.

Cada caso descreve o estado da conta (credenciais, modelos no cache, datasets, quotas, jobs) na
chave `world` do YAML. Esta classe implementa as mesmas interfaces que o core usa na AWS de
verdade (`PlanEnvironment` e `SizingEnvironment`), então o `estimate`, o `size` e o `submit`
rodam o código real do pacote, só que sem tocar na AWS nem no Hugging Face Hub.

O estado que muda durante a eval (jobs submetidos, warm pools encerrados, jobs de cache) fica num
arquivo JSON (`state`), para persistir entre as chamadas do CLI feitas pelo agente.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from iu_ai_engineer.core.plan import Identity, ModelStatus, Price, WarmPoolPool

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ACCOUNT = "123456789012"
REGION = "us-east-1"
BUCKET = "iu-evals"
ROLE = f"arn:aws:iam::{ACCOUNT}:role/iu-evals-execution"

# Preços on-demand aproximados de us-east-1 (US$/h). Simulados: só servem para as evals.
PRICES = {
    "ml.g4dn.xlarge": 0.7364,
    "ml.g4dn.2xlarge": 1.0528,
    "ml.g5.xlarge": 1.408,
    "ml.g5.2xlarge": 1.515,
    "ml.g6.xlarge": 1.1672,
    "ml.g6.2xlarge": 1.4072,
    "ml.g6e.xlarge": 2.3486,
    "ml.g6e.2xlarge": 2.8536,
    "ml.p3.2xlarge": 3.825,
    # Várias GPUs (F7: full fine-tuning e DDP).
    "ml.g5.12xlarge": 7.09,
    "ml.g6.12xlarge": 5.752,
    "ml.g6e.12xlarge": 13.12,
    "ml.g5.48xlarge": 20.36,
    "ml.g6e.48xlarge": 37.66,
    "ml.p4d.24xlarge": 37.688,
    "ml.p4de.24xlarge": 47.11,
    "ml.p5.48xlarge": 63.296,
    # CPU (job de cache e ML clássico, F8).
    "ml.m5.large": 0.115,
    "ml.m5.xlarge": 0.23,
    "ml.m5.2xlarge": 0.461,
    "ml.m5.4xlarge": 0.922,
    "ml.c5.2xlarge": 0.408,
    "ml.r5.2xlarge": 0.605,
    "ml.r5.4xlarge": 1.21,
}
DEFAULT_QUOTAS = {name: 1.0 for name in PRICES}


def _commit(model_id: str) -> str:
    return hashlib.sha1(model_id.encode()).hexdigest()  # noqa: S324 (não é segurança)


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


class World:
    def __init__(self, data: dict[str, Any] | None = None, state_path: Path | None = None):
        self.data = data or {}
        self.state_path = state_path
        self.models_fixture = json.loads((FIXTURES / "models.json").read_text(encoding="utf-8"))

    # --- carga e estado --------------------------------------------------------------------

    @classmethod
    def load(cls, world_path: str | Path, state_path: str | Path | None = None) -> World:
        text = Path(world_path).read_text(encoding="utf-8")
        data = YAML(typ="safe").load(text) or {}
        return cls(data, Path(state_path) if state_path else None)

    def state(self) -> dict[str, Any]:
        if self.state_path and self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"submitted": [], "cache_jobs": [], "stopped_pools": []}

    def save_state(self, state: dict[str, Any]) -> None:
        if self.state_path:
            self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # --- PlanEnvironment -------------------------------------------------------------------

    def identity(self) -> Identity:
        ident = self.data.get("identity") or {}
        if ident.get("ok", True) is False:
            return Identity(ok=False, error=ident.get("error", "Nenhuma credencial encontrada"))
        return Identity(
            ok=True,
            account=ACCOUNT,
            arn=f"arn:aws:sts::{ACCOUNT}:assumed-role/iu-ds/cientista",
            region=ident.get("region", REGION),
            expires_at=(_now() + timedelta(hours=8)).isoformat(),
        )

    def _model(self, model_id: str) -> dict[str, Any]:
        return (self.data.get("models") or {}).get(model_id) or {}

    def model_status(self, spec: Any, bucket: str | None) -> ModelStatus:
        if spec.base_model is None:  # ML clássico (F8)
            return ModelStatus(source="none", cache="n/a")
        if spec.base_model.startswith("s3://"):
            return ModelStatus(source="s3", cache="n/a", s3_uri=spec.base_model)
        fixture = self.models_fixture.get(spec.base_model)
        if fixture is None:
            return ModelStatus(
                source="hub",
                model_id=spec.base_model,
                revision=spec.base_model_revision,
                cache="miss",
                error="modelo não encontrado no Hub (simulado)",
            )
        commit = _commit(spec.base_model)
        cached = self._model(spec.base_model).get("cache", "miss") == "hit"
        bucket = bucket or BUCKET
        return ModelStatus(
            source="hub",
            model_id=spec.base_model,
            revision=spec.base_model_revision,
            commit=commit,
            cache="hit" if cached else "miss",
            s3_uri=f"s3://{bucket}/models/huggingface/{spec.base_model}/{commit}/",
            total_bytes=fixture["bytes"],
        )

    def price(self, instance_type: str, region: str | None) -> Price:
        usd = (self.data.get("prices") or {}).get(instance_type, PRICES.get(instance_type))
        return Price(usd_per_hour=usd, source="simulado" if usd else "indisponível")

    def last_run_config(self, bucket: str | None, name: str) -> tuple[str, dict] | None:
        last = (self.data.get("last_runs") or {}).get(name)
        return (last["job_name"], last["config"]) if last else None

    def check_data(self, uri: str) -> str | None:
        if uri in (self.data.get("datasets") or {}):
            return None
        return "NoSuchKey: o objeto não existe no bucket (simulado)"

    def available_warm_pools(self) -> list[WarmPoolPool]:
        stopped = set(self.state()["stopped_pools"])
        return [
            WarmPoolPool(
                job_name=p["job_name"],
                instance_type=p["instance_type"],
                instance_count=p.get("instance_count", 1),
                volume_size_gb=p.get("volume_size_gb", 50),
                role_arn=p.get("role_arn", ROLE),
            )
            for p in self.data.get("warm_pools") or []
            if p["job_name"] not in stopped
        ]

    # --- SizingEnvironment -----------------------------------------------------------------

    def model_files(self, spec: Any, model: ModelStatus) -> tuple[dict | None, str | None, None]:
        fixture = self.models_fixture.get(spec.base_model)
        # Sem tokenizer: o dimensionamento cai na contagem por caracteres (documentada).
        return (fixture["config"] if fixture else None), None, None

    def dataset_sample(self, uri: str) -> tuple[str, int, int]:
        info = (self.data.get("datasets") or {}).get(uri)
        if info is None:
            raise ValueError("NoSuchKey (simulado)")
        if "csv" in info:  # ML clássico (F8): o cabeçalho e as linhas vêm do caso
            text = info["csv"]
            total = int(info.get("total_bytes", len(text.encode())))
            return text, len(text.encode()), total
        rows = int(info.get("rows", 1000))
        prompt_chars = int(info.get("prompt_chars", 400))
        completion_chars = int(info.get("completion_chars", 600))
        lines = []
        for i in range(rows):
            # Varia o tamanho (±30%) para a distribuição ter p95 diferente da média.
            factor = 0.7 + 0.6 * ((i * 37) % 100) / 100
            row = {
                "prompt": "p" * int(prompt_chars * factor),
                "completion": "c" * int(completion_chars * factor),
            }
            lines.append(json.dumps(row))
        text = "\n".join(lines) + "\n"
        total = len(text.encode())
        sample_limit = 2 * 1024 * 1024
        if total <= sample_limit:
            return text, total, total
        sample = text.encode()[:sample_limit].decode(errors="ignore")
        return sample, sample_limit, total

    def training_quotas(self) -> dict[str, float] | None:
        quotas = self.data.get("quotas")
        if quotas == "indisponível":
            return None
        merged = dict(DEFAULT_QUOTAS)
        merged.update({k: float(v) for k, v in (quotas or {}).items()})
        return merged

    # --- Credenciais (doctor) --------------------------------------------------------------

    def credentials(self) -> dict[str, Any]:
        override = self.data.get("credentials")
        if override:
            base = {"ok": False, "source": None, "env_credentials_set": []}
            base.update(override)
            return base
        ident = self.identity()
        return {
            "ok": True,
            "source": "profile iu-ds",
            "account": ident.account,
            "arn": ident.arn,
            "region": ident.region,
            "expires_at": ident.expires_at,
            "env_credentials_set": [],
        }

    # --- Cache de modelos ------------------------------------------------------------------

    def hub_files(self, model_id: str) -> tuple[str, list[tuple[str, int | None]]]:
        fixture = self.models_fixture.get(model_id)
        if fixture is None:
            raise ValueError(f"Repositório {model_id} não encontrado no Hub (simulado)")
        return _commit(model_id), [
            ("config.json", 700),
            ("model.safetensors", fixture["bytes"]),
            ("tokenizer.json", 7_000_000),
            ("tokenizer_config.json", 7_000),
        ]

    def manifest(self, prefix: str) -> dict | None:
        for model_id, info in (self.data.get("models") or {}).items():
            if info.get("cache") == "hit" and model_id in prefix:
                return {"model_id": model_id, "commit": _commit(model_id)}
        return None

    def cached_models(self, bucket: str) -> list[dict]:
        out = []
        for model_id, info in (self.data.get("models") or {}).items():
            if info.get("cache") != "hit":
                continue
            commit = _commit(model_id)
            fixture = self.models_fixture.get(model_id, {})
            out.append(
                {
                    "model_id": model_id,
                    "commit": commit,
                    "total_bytes": fixture.get("bytes"),
                    "files": 4,
                    "cached_at": "2026-11-28T00:00:00Z",
                    "s3_uri": f"s3://{bucket}/models/huggingface/{model_id}/{commit}/",
                }
            )
        return out

    # --- Jobs (status, metrics, logs) ------------------------------------------------------

    def job(self, name: str) -> dict[str, Any] | None:
        jobs = dict(self.data.get("jobs") or {})
        for sub in self.state()["submitted"]:
            jobs.setdefault(
                sub["job_name"],
                {
                    "status": "InProgress",
                    "phase": "Starting",
                    "instance_type": sub["instance_type"],
                },
            )
        return jobs.get(name)

    def reader(self, name: str) -> FakeReader:
        info = self.job(name)
        if info is None:
            raise RuntimeError(
                "ValidationException: Requested resource not found "
                f"(training job {name} não existe, simulado)"
            )
        return FakeReader(name, info)


PHASES = ["Starting", "Pending", "Downloading", "Training", "Uploading"]


class FakeReader:
    """Mesma interface do RunReader (describe, poll_metrics, read_json, logs)."""

    def __init__(self, name: str, info: dict[str, Any]):
        self.name = name
        self.info = info
        self.metrics: list[dict] = []
        self.bucket = BUCKET

    def describe(self) -> dict[str, Any]:
        info = self.info
        status = info.get("status", "InProgress")
        phase = info.get("phase", "Training" if status == "InProgress" else status)
        minutes = info.get("phase_minutes", {"Starting": 1, "Pending": 3, "Downloading": 4})
        start = _now() - timedelta(minutes=int(info.get("elapsed_minutes", 20)))
        transitions, t = [], start
        last = PHASES.index(phase) if phase in PHASES else PHASES.index("Training")
        for p in PHASES[: last + 1]:
            item = {"Status": p, "StartTime": t}
            if p != phase or status != "InProgress":
                t = t + timedelta(minutes=int(minutes.get(p, 5)))
                item["EndTime"] = t
            transitions.append(item)
        job: dict[str, Any] = {
            "TrainingJobName": self.name,
            "TrainingJobStatus": status,
            "SecondaryStatus": phase if status == "InProgress" else status,
            "CreationTime": start,
            "ResourceConfig": {
                "InstanceType": info.get("instance_type", "ml.g5.xlarge"),
                "InstanceCount": 1,
            },
            "Environment": {"IU_AI_ENGINEER_TRACKING_BUCKET": BUCKET},
            "SecondaryStatusTransitions": transitions,
        }
        if status != "InProgress":
            job["TrainingEndTime"] = t
            job["BillableTimeInSeconds"] = int(info.get("billable_seconds", 600))
        if info.get("failure_reason"):
            job["FailureReason"] = info["failure_reason"]
        return job

    def poll_metrics(self) -> list[dict]:
        self.metrics = list(self.info.get("metrics") or [])
        return self.metrics

    def read_json(self, name: str) -> dict | None:
        files = {
            "status.json": self.info.get("status_json"),
            "error.json": self.info.get("error"),
            "eval/summary.json": self.info.get("summary"),
            "plan.json": self.info.get("plan"),
        }
        return files.get(name)

    def logs(self, tail: int) -> list[dict]:
        base = int(_now().timestamp() * 1000)
        lines = self.info.get("logs") or []
        return [{"timestamp": base + i, "message": line} for i, line in enumerate(lines)][-tail:]
