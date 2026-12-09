"""Endpoint de teste via boto3 (F4 · Playground).

Tudo aqui usa só o boto3 com as credenciais do profile (sem SDK do SageMaker), para funcionar
igual em contas diferentes. Recursos de um deploy (todos com o mesmo nome, `iu-<job>`):

1. **Model**: container LMI (vLLM) apontando para o modelo base (`HF_MODEL_ID` = prefixo do
   cache central no S3) com LoRA habilitado.
2. **Endpoint config** sem modelo (endpoint de inference components), variante `AllTraffic`.
3. **Endpoint** com as tags de TTL que o reaper lê.
4. **Inference component base** (`iu-<job>-base`): o modelo base carregado na GPU.
5. **Inference component adapter** (`iu-<job>-ft`): o `model.tar.gz` do treino em cima do base.

`deploy_step` é idempotente e não bloqueia: cada chamada olha o estado na AWS, cria o que falta e
responde em que etapa está. O terminal repete até ficar pronto; o agente repete o comando.
`teardown_step` faz o mesmo no sentido contrário.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

from iu_ai_engineer.aws import reaper_lambda
from iu_ai_engineer.aws.credentials import describe_credentials
from iu_ai_engineer.aws.pricing import hosting_price
from iu_ai_engineer.core.config import TOOL_TAG_KEY
from iu_ai_engineer.core.deploy_plan import DeployPlan, DeployRun, resource_names
from iu_ai_engineer.core.plan import Identity, Price

PLAN_FILE = "plan.json"
TIMEOUT_SECONDS = 900  # download do modelo e health check do container
STAGES = {
    "model": "Registrando o modelo (container LMI)",
    "endpoint": "Criando o endpoint (reservando a máquina com GPU)",
    "base": "Carregando o modelo base na GPU",
    "adapter": "Carregando o adapter do treino",
    "ready": "Endpoint pronto",
}


class EndpointError(Exception):
    pass


def _missing(exc: Exception) -> bool:
    return reaper_lambda._missing(exc)


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: Any) -> str | None:
    return value.isoformat(timespec="seconds") if isinstance(value, datetime) else value


def run_from_aws(job: dict[str, Any], record: dict[str, Any] | None) -> DeployRun:
    """Monta o DeployRun a partir do describe_training_job e do plan.json do run."""
    record = record or {}
    env = job.get("Environment") or {}
    config = record.get("config") or {}
    spec = config.get("spec") or {}
    model = record.get("model") or {}
    hps = spec.get("hyperparameters") or {}
    lora_r = hps.get("lora_r")
    project = (record.get("tags") or {}).get("project") or spec.get("project")
    task = spec.get("task") or env.get("IU_TASK")
    base_id = model.get("model_id") or (
        spec.get("base_model") if not str(spec.get("base_model", "")).startswith("s3://") else None
    )
    if base_id is None and not str(env.get("IU_BASE_MODEL", "")).startswith("s3://"):
        base_id = env.get("IU_BASE_MODEL")
    s3_uri = model.get("s3_uri")
    if model.get("cache") in ("disabled", "unknown"):
        s3_uri = None
    return DeployRun(
        job_name=job["TrainingJobName"],
        status=job["TrainingJobStatus"],
        failure_reason=job.get("FailureReason"),
        project=project,
        task=task,
        region=config.get("region"),
        bucket=env.get("IU_AI_ENGINEER_TRACKING_BUCKET") or record.get("tracking_bucket"),
        execution_role=job.get("RoleArn") or config.get("execution_role"),
        base_model_id=base_id,
        base_model_commit=model.get("commit") or env.get("IU_BASE_MODEL_REVISION"),
        base_model_s3=s3_uri,
        base_model_bytes=model.get("total_bytes"),
        adapter_uri=(job.get("ModelArtifacts") or {}).get("S3ModelArtifacts"),
        lora_r=int(lora_r) if lora_r not in (None, "") else None,
    )


class AwsDeployEnvironment:
    """Implementação real do DeployEnvironment e das ações do endpoint."""

    def __init__(self, profile: str | None = None, region: str | None = None) -> None:
        self._profile = profile
        self._region = region
        self._session: Any = None

    @property
    def boto_session(self) -> Any:
        if self._session is None:
            import boto3

            self._session = boto3.Session(profile_name=self._profile, region_name=self._region)
        return self._session

    @property
    def sm(self) -> Any:
        return self.boto_session.client("sagemaker")

    # ---- plano --------------------------------------------------------------------------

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

    def deploy_run(self, job_name: str) -> DeployRun | None:
        try:
            job = self.sm.describe_training_job(TrainingJobName=job_name)
        except Exception as exc:
            if _missing(exc):
                return None
            raise
        bucket = (job.get("Environment") or {}).get("IU_AI_ENGINEER_TRACKING_BUCKET")
        record = None
        if bucket:
            try:
                body = (
                    self.boto_session.client("s3")
                    .get_object(Bucket=bucket, Key=f"runs/{job_name}/{PLAN_FILE}")["Body"]
                    .read()
                )
                record = json.loads(body)
            except Exception:
                record = None
        run = run_from_aws(job, record)
        if run.region is None:
            run.region = self.boto_session.region_name
        return run

    def exists(self, uri: str) -> bool:
        bucket, _, key = uri.removeprefix("s3://").partition("/")
        s3 = self.boto_session.client("s3")
        try:
            if key and not key.endswith("/"):
                s3.head_object(Bucket=bucket, Key=key)
                return True
            return s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1).get("KeyCount", 0) > 0
        except Exception:
            return False

    def size_of(self, uri: str) -> int | None:
        bucket, _, prefix = uri.removeprefix("s3://").partition("/")
        total = 0
        try:
            pages = self.boto_session.client("s3").get_paginator("list_objects_v2")
            for page in pages.paginate(Bucket=bucket, Prefix=prefix):
                total += sum(
                    o["Size"]
                    for o in page.get("Contents", [])
                    if o["Key"].endswith((".safetensors", ".bin", ".pt"))
                )
        except Exception:
            return None
        return total or None

    def hosting_price(self, instance_type: str, region: str | None) -> Price:
        found = hosting_price(self.boto_session, instance_type, region or "us-east-1")
        return Price(usd_per_hour=found.usd_per_hour, source=found.source)

    def reaper_status(self) -> dict[str, Any]:
        from iu_ai_engineer.aws.reaper import status

        return status(self.boto_session)

    def reaper_install(self, log: Any = print) -> dict[str, Any]:
        from iu_ai_engineer.aws.reaper import install

        return install(self.boto_session, log)

    def reaper_uninstall(self) -> dict[str, Any]:
        from iu_ai_engineer.aws.reaper import uninstall

        return uninstall(self.boto_session)

    def reaper_run(self, dry_run: bool = True) -> dict[str, Any]:
        from iu_ai_engineer.aws.reaper import run_local

        return run_local(self.boto_session, dry_run)

    def endpoint_status(self, name: str) -> str | None:
        try:
            return self.sm.describe_endpoint(EndpointName=name)["EndpointStatus"]
        except Exception as exc:
            if _missing(exc):
                return None
            raise

    # ---- deploy -------------------------------------------------------------------------

    def _describe(self, call: str, **kwargs: Any) -> dict[str, Any] | None:
        try:
            return getattr(self.sm, call)(**kwargs)
        except Exception as exc:
            if _missing(exc):
                return None
            raise

    def deploy_step(self, plan: DeployPlan) -> dict[str, Any]:
        """Avança o deploy o quanto der, sem esperar: deployed, deploy_pending ou failed."""
        sm = self.sm
        names = plan.names
        tags = [{"Key": k, "Value": v} for k, v in plan.tags.items() if v != ""]

        if self._describe("describe_model", ModelName=names["model"]) is None:
            sm.create_model(
                ModelName=names["model"],
                ExecutionRoleArn=plan.execution_role,
                PrimaryContainer={"Image": plan.image["uri"], "Environment": plan.env},
                Tags=tags,
            )
        config = self._describe(
            "describe_endpoint_config", EndpointConfigName=names["endpoint_config"]
        )
        if config is None:
            sm.create_endpoint_config(
                EndpointConfigName=names["endpoint_config"],
                ExecutionRoleArn=plan.execution_role,
                ProductionVariants=[
                    {
                        "VariantName": reaper_lambda.VARIANT,
                        "InstanceType": plan.instance_type,
                        "InitialInstanceCount": 1,
                        "ModelDataDownloadTimeoutInSeconds": TIMEOUT_SECONDS,
                        "ContainerStartupHealthCheckTimeoutInSeconds": TIMEOUT_SECONDS,
                        "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
                    }
                ],
                Tags=tags,
            )

        endpoint = self._describe("describe_endpoint", EndpointName=names["endpoint"])
        if endpoint is None:
            created = _now().isoformat(timespec="seconds")
            sm.create_endpoint(
                EndpointName=names["endpoint"],
                EndpointConfigName=names["endpoint_config"],
                Tags=tags
                + [
                    {"Key": reaper_lambda.TAG_CREATED, "Value": created},
                    {"Key": "iu:base-component", "Value": names["base_component"]},
                    {"Key": "iu:adapter-component", "Value": names["adapter_component"]}
                    if plan.comparable
                    else {"Key": "iu:adapter-component", "Value": "-"},
                ],
            )
            return self._pending(plan, "endpoint", None, started_now=True)
        status = endpoint["EndpointStatus"]
        if status in ("Creating", "Updating", "SystemUpdating"):
            return self._pending(plan, "endpoint", endpoint.get("CreationTime"))
        if status in ("Failed", "Deleting", "OutOfService"):
            return self._failed(plan, "endpoint", status, endpoint.get("FailureReason"))

        base = self._describe(
            "describe_inference_component", InferenceComponentName=names["base_component"]
        )
        if base is None:
            sm.create_inference_component(
                InferenceComponentName=names["base_component"],
                EndpointName=names["endpoint"],
                VariantName=reaper_lambda.VARIANT,
                Specification={
                    "ModelName": names["model"],
                    "StartupParameters": {
                        "ModelDataDownloadTimeoutInSeconds": TIMEOUT_SECONDS,
                        "ContainerStartupHealthCheckTimeoutInSeconds": TIMEOUT_SECONDS,
                    },
                    "ComputeResourceRequirements": {
                        "NumberOfAcceleratorDevicesRequired": plan.compute["accelerators"],
                        "MinMemoryRequiredInMb": plan.compute["min_memory_mb"],
                    },
                },
                RuntimeConfig={"CopyCount": 1},
                Tags=tags,
            )
            return self._pending(plan, "base", None, started_now=True)
        verdict = self._component(plan, "base", base)
        if verdict:
            return verdict

        if plan.comparable:
            adapter = self._describe(
                "describe_inference_component", InferenceComponentName=names["adapter_component"]
            )
            if adapter is None:
                sm.create_inference_component(
                    InferenceComponentName=names["adapter_component"],
                    EndpointName=names["endpoint"],
                    Specification={
                        "BaseInferenceComponentName": names["base_component"],
                        "Container": {"ArtifactUrl": plan.adapter_uri},
                    },
                    Tags=tags,
                )
                return self._pending(plan, "adapter", None, started_now=True)
            verdict = self._component(plan, "adapter", adapter)
            if verdict:
                return verdict
        return {
            "status": "deployed",
            "stage": "ready",
            "stage_label": STAGES["ready"],
            "endpoint": names["endpoint"],
            "components": self.components(plan.names["endpoint"], plan.comparable),
        }

    def _component(self, plan: DeployPlan, stage: str, desc: dict[str, Any]) -> dict | None:
        status = desc["InferenceComponentStatus"]
        if status in ("Creating", "Updating"):
            return self._pending(plan, stage, desc.get("CreationTime"))
        if status in ("Failed", "Deleting"):
            return self._failed(plan, stage, status, desc.get("FailureReason"))
        return None

    def _pending(
        self, plan: DeployPlan, stage: str, since: Any, started_now: bool = False
    ) -> dict[str, Any]:
        elapsed = 0.0
        if isinstance(since, datetime):
            elapsed = (_now() - since).total_seconds()
        return {
            "status": "deploy_pending",
            "stage": stage,
            "stage_label": STAGES[stage],
            "started_now": started_now,
            "stage_elapsed_seconds": round(elapsed),
            "endpoint": plan.names["endpoint"],
        }

    def _failed(self, plan: DeployPlan, stage: str, status: str, reason: str | None) -> dict:
        return {
            "status": "failed",
            "stage": stage,
            "stage_label": STAGES[stage],
            "resource_status": status,
            "failure_reason": reason,
            "endpoint": plan.names["endpoint"],
        }

    @staticmethod
    def components(endpoint: str, comparable: bool) -> dict[str, str | None]:
        names = {
            "base": f"{endpoint}-base",
            "finetuned": f"{endpoint}-ft" if comparable else f"{endpoint}-base",
        }
        return names

    # ---- uso ----------------------------------------------------------------------------

    def invoke(self, endpoint: str, component: str, payload: dict[str, Any]) -> dict[str, Any]:
        runtime = self.boto_session.client("sagemaker-runtime")
        started = time.monotonic()
        response = runtime.invoke_endpoint(
            EndpointName=endpoint,
            InferenceComponentName=component,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload).encode("utf-8"),
        )
        body = response["Body"].read().decode("utf-8")
        return {"raw": body, "latency_ms": round((time.monotonic() - started) * 1000)}

    def touch(self, endpoint: str) -> None:
        """Marca a última invocação (o reaper conta a inatividade a partir daqui)."""
        try:
            arn = self.sm.describe_endpoint(EndpointName=endpoint)["EndpointArn"]
            stamp = _now().isoformat(timespec="seconds")
            self.sm.add_tags(
                ResourceArn=arn,
                Tags=[{"Key": reaper_lambda.TAG_LAST, "Value": stamp}],
            )
        except Exception:  # sem sagemaker:AddTags: o reaper ainda usa o CloudWatch
            pass

    def list_endpoints(self) -> list[dict[str, Any]]:
        sm = self.sm
        now = _now()
        out = []
        for ep in reaper_lambda._endpoints(sm):
            tags = reaper_lambda._tags(sm, ep["EndpointArn"])
            if TOOL_TAG_KEY not in tags:
                continue
            out.append(describe_endpoint_entry(ep, tags, now))
        return sorted(out, key=lambda e: e["created_at"] or "", reverse=True)

    def endpoint_entry(self, name: str) -> dict[str, Any] | None:
        ep = self._describe("describe_endpoint", EndpointName=name)
        if ep is None:
            return None
        tags = reaper_lambda._tags(self.sm, ep["EndpointArn"])
        if TOOL_TAG_KEY not in tags:
            return None
        return describe_endpoint_entry(ep, tags, _now())

    def teardown_step(self, endpoint: str) -> dict[str, Any]:
        step = reaper_lambda.delete_endpoint_resources(self.sm, endpoint)
        status = "teardown_pending" if step["pending"] else "deleted"
        return {
            "status": status,
            "endpoint": endpoint,
            "removed": step["deleted"],
            "pending": step["pending"],
        }


def describe_endpoint_entry(ep: dict[str, Any], tags: dict[str, str], now: datetime) -> dict:
    created = reaper_lambda.parse_time(tags.get(reaper_lambda.TAG_CREATED)) or ep.get(
        "CreationTime"
    )
    ttl = reaper_lambda.ttl_status(tags, created, now) if created else None
    usd = tags.get("iu:usd-per-hour")
    hours = (now - created).total_seconds() / 3600 if created else None
    comparable = tags.get("iu:kind") == "adapter"
    name = ep["EndpointName"]
    return {
        "endpoint": name,
        "status": ep.get("EndpointStatus"),
        "job_name": tags.get("iu:job"),
        "project": tags.get("project"),
        "instance_type": tags.get("iu:instance-type"),
        "comparable": comparable,
        "components": AwsDeployEnvironment.components(name, comparable),
        "created_at": _iso(created),
        "last_invoked": tags.get(reaper_lambda.TAG_LAST),
        "ttl": ttl,
        "usd_per_hour": float(usd) if usd else None,
        "cost_so_far_usd": round(float(usd) * hours, 2) if usd and hours is not None else None,
    }


def endpoint_names(job_name: str) -> dict[str, str]:
    return resource_names(job_name)
