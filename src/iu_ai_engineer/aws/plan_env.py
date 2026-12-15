"""Implementação real do PlanEnvironment: STS, S3, Hugging Face Hub, Price List e SDK."""

from __future__ import annotations

import json
import os
from typing import Any

from iu_ai_engineer.aws.credentials import describe_credentials
from iu_ai_engineer.aws.pricing import training_price
from iu_ai_engineer.core.config import RUNS_PREFIX
from iu_ai_engineer.core.job_spec import JobSpec
from iu_ai_engineer.core.plan import Identity, ModelStatus, Price, WarmPoolPool
from iu_ai_engineer.models import cache

PLAN_FILE = "plan.json"  # gravado pelo submit no prefixo do run


class AwsPlanEnvironment:
    def __init__(self, profile: str | None = None, region: str | None = None) -> None:
        self._profile = profile
        self._region = region
        self._session: Any = None

    @property
    def boto_session(self) -> Any:
        return self._boto()

    def _boto(self) -> Any:
        if self._session is None:
            import boto3

            self._session = boto3.Session(profile_name=self._profile, region_name=self._region)
        return self._session

    def identity(self) -> Identity:
        data = describe_credentials(profile=self._profile, region=self._region)
        return Identity(
            ok=data["ok"],
            account=data.get("account"),
            arn=data.get("arn"),
            region=data.get("region"),
            expires_at=data.get("expires_at"),
            error=data.get("error"),
        )

    def model_status(self, spec: JobSpec, bucket: str | None) -> ModelStatus:
        if spec.base_model is None:  # ML clássico: não há modelo base
            return ModelStatus(source="none", cache="n/a")
        if spec.model_from_s3:
            return ModelStatus(source="s3", s3_uri=spec.base_model, cache="n/a")
        base: dict[str, Any] = {
            "source": "hub",
            "model_id": spec.base_model,
            "revision": spec.base_model_revision,
        }
        try:
            commit = cache.resolve_commit(
                spec.base_model, spec.base_model_revision, token=os.environ.get("HF_TOKEN")
            )
        except Exception as exc:
            return ModelStatus(**base, cache="unknown", error=f"Hub: {exc}")
        if not spec.use_model_cache:
            return ModelStatus(**base, commit=commit, cache="disabled")
        if not bucket:
            return ModelStatus(**base, commit=commit, cache="unknown", error="sem bucket")
        prefix = cache.cache_prefix(spec.base_model, commit)
        try:
            manifest = cache.read_manifest(self._boto().client("s3"), bucket, prefix)
        except Exception as exc:
            return ModelStatus(**base, commit=commit, cache="unknown", error=f"S3: {exc}")
        return ModelStatus(
            **base,
            commit=commit,
            cache="hit" if manifest else "miss",
            s3_uri=cache.s3_uri(bucket, prefix),
            total_bytes=(manifest or {}).get("total_bytes"),
        )

    def price(self, instance_type: str, region: str | None) -> Price:
        found = training_price(self._boto(), instance_type, region or "us-east-1")
        return Price(usd_per_hour=found.usd_per_hour, source=found.source)

    def last_run_config(self, bucket: str | None, name: str) -> tuple[str, dict] | None:
        if not bucket:
            return None
        s3 = self._boto().client("s3")
        latest: dict[str, Any] | None = None
        try:
            paginator = s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=f"{RUNS_PREFIX}/{name}-"):
                for obj in page.get("Contents", []):
                    if obj["Key"].endswith(f"/{PLAN_FILE}") and (
                        latest is None or obj["LastModified"] > latest["LastModified"]
                    ):
                        latest = obj
            if latest is None:
                return None
            body = s3.get_object(Bucket=bucket, Key=latest["Key"])["Body"].read()
        except Exception:  # sem permissão ou bucket vazio: o diff com o último run é opcional
            return None
        run_name = latest["Key"].split("/")[1]
        return run_name, json.loads(body).get("config", {})

    def check_data(self, uri: str) -> str | None:
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        s3 = self._boto().client("s3")
        try:
            if key and not key.endswith("/"):
                s3.head_object(Bucket=bucket, Key=key)
                return None
            found = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1).get("KeyCount", 0)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            if code in ("404", "NoSuchKey", "NotFound"):
                return "arquivo não encontrado"
            if code in ("403", "AccessDenied"):
                return "sem permissão de leitura (ou o arquivo não existe)"
            if code == "NoSuchBucket":
                return "bucket não existe"
            return f"não foi possível verificar: {exc}"
        return None if found else "nenhum arquivo nesse prefixo"

    def available_warm_pools(self) -> list[WarmPoolPool]:
        sm = self._boto().client("sagemaker")
        summaries = sm.list_training_jobs(WarmPoolStatusEquals="Available", MaxResults=20).get(
            "TrainingJobSummaries", []
        )
        pools = []
        for item in summaries:
            job = sm.describe_training_job(TrainingJobName=item["TrainingJobName"])
            res = job.get("ResourceConfig", {})
            pools.append(
                WarmPoolPool(
                    job_name=job["TrainingJobName"],
                    instance_type=res.get("InstanceType", ""),
                    instance_count=res.get("InstanceCount", 1),
                    volume_size_gb=res.get("VolumeSizeInGB", 0),
                    role_arn=job.get("RoleArn", ""),
                )
            )
        return pools

    # --- Dimensionamento ---------------------------------------------------------------

    MODEL_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
    SAMPLE_BYTES = 2 * 1024**2

    def model_files(
        self, spec: JobSpec, model: ModelStatus
    ) -> tuple[dict | None, str | None, dict | None]:
        """config.json e tokenizer do modelo: do S3 (cache ou URI s3://) ou do Hub."""
        texts: dict[str, str | None] = {}
        if model.s3_uri and model.cache in ("hit", "n/a"):
            bucket, _, prefix = model.s3_uri.removeprefix("s3://").partition("/")
            s3 = self._boto().client("s3")
            for name in self.MODEL_FILES:
                try:
                    body = s3.get_object(Bucket=bucket, Key=f"{prefix.rstrip('/')}/{name}")["Body"]
                    texts[name] = body.read().decode("utf-8")
                except Exception:
                    texts[name] = None
        elif model.source == "hub":
            from huggingface_hub import hf_hub_download

            for name in self.MODEL_FILES:
                try:
                    path = hf_hub_download(
                        spec.base_model,
                        name,
                        revision=model.commit or spec.base_model_revision,
                        token=os.environ.get("HF_TOKEN"),
                    )
                    with open(path, encoding="utf-8") as f:
                        texts[name] = f.read()
                except Exception:
                    texts[name] = None
        config = json.loads(texts["config.json"]) if texts.get("config.json") else None
        tok_config = (
            json.loads(texts["tokenizer_config.json"])
            if texts.get("tokenizer_config.json")
            else None
        )
        return config, texts.get("tokenizer.json"), tok_config

    def dataset_sample(self, uri: str) -> tuple[str, int, int]:
        """Primeiros ~2 MB do dataset (o 1º arquivo, se for um prefixo) e o tamanho total."""
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        s3 = self._boto().client("s3")
        if key and not key.endswith("/"):
            keys = [(key, s3.head_object(Bucket=bucket, Key=key)["ContentLength"])]
        else:
            keys = []
            paginator = s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=key):
                keys += [
                    (o["Key"], o["Size"])
                    for o in page.get("Contents", [])
                    if o["Key"].endswith((".jsonl", ".json"))
                ]
            if not keys:
                raise ValueError("nenhum arquivo .jsonl no prefixo")
        total = sum(size for _, size in keys)
        first_key, first_size = keys[0]
        end = min(first_size, self.SAMPLE_BYTES) - 1
        body = s3.get_object(Bucket=bucket, Key=first_key, Range=f"bytes=0-{end}")["Body"].read()
        # Se o 1º arquivo foi lido inteiro e é o único, a contagem é exata.
        return body.decode("utf-8", errors="ignore"), len(body), total

    def training_quotas(self) -> dict[str, float] | None:
        """Quota de instâncias para training jobs, por tipo (Service Quotas)."""
        client = self._boto().client("service-quotas")
        quotas: dict[str, float] = {}
        paginator = client.get_paginator("list_service_quotas")
        try:
            for page in paginator.paginate(ServiceCode="sagemaker"):
                for quota in page.get("Quotas", []):
                    name = quota.get("QuotaName", "")
                    if name.endswith(" for training job usage"):
                        quotas[name.removesuffix(" for training job usage")] = quota["Value"]
        except Exception:
            return None
        return quotas
