"""Submit: transforma o job.yaml e o plano aprovado em training jobs do SageMaker (SDK v3).

Fluxo:
1. Em cache miss, roda antes o job de cache em CPU (espera terminar e confere o `_COMPLETE`).
2. Monta o source_dir: o código do usuário + o pacote `iu_tracking`.
3. Submete o treino com o ModelTrainer, sem esperar, com canais, tags e limites do plano.
4. Grava o plano em `runs/<job>/plan.json`: é a base do diff com o último run.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iu_ai_engineer.aws.plan_env import PLAN_FILE, AwsPlanEnvironment
from iu_ai_engineer.catalogs import images as images_catalog
from iu_ai_engineer.core.config import (
    CACHE_JOB_INSTANCE_TYPE,
    CACHE_JOB_MAX_RUN_SECONDS,
    DEFAULT_FRAMEWORK,
    DEFAULT_FRAMEWORK_VERSION,
    DEFAULT_PY_VERSION,
    RUNS_PREFIX,
    SAGEMAKER_PREFIX,
)
from iu_ai_engineer.core.job_spec import JobSpec
from iu_ai_engineer.core.plan import Plan, volume_size_gb
from iu_ai_engineer.models import cache

PACKAGE_DIR = Path(__file__).resolve().parents[1]
TRACKING_PKG = PACKAGE_DIR / "tracking"
FILL_JOB_SCRIPT = PACKAGE_DIR / "models" / "fill_job.py"

# O que não vai para o S3 junto com o código.
SOURCE_IGNORE = shutil.ignore_patterns(
    ".git", ".venv", "venv", "__pycache__", "*.pyc", ".ipynb_checkpoints", ".DS_Store", "job.yaml"
)
MAX_SOURCE_BYTES = 50 * 1024**2  # dados e pesos vão por canal, não no código
CHECKPOINT_DIR = "/opt/ml/checkpoints"  # o SageMaker sincroniza esta pasta com o S3
WARM_POOL_CACHE_DIR = "/opt/ml/sagemaker/warmpoolcache"  # sobrevive entre jobs do mesmo pool


class SubmitError(Exception):
    pass


@dataclass(frozen=True)
class SubmitResult:
    job_name: str
    run_prefix: str
    plan_uri: str
    cache_job_name: str | None = None
    checkpoint_uri: str | None = None


def select_requirements(target: Path, task: str) -> str | None:
    """Arquivo de requirements do job. QLoRA precisa do bitsandbytes."""
    plain = target / "requirements.txt"
    if task == "sft-qlora":
        if (target / "requirements-qlora.txt").is_file():
            return "requirements-qlora.txt"
        if plain.is_file() and "bitsandbytes" in plain.read_text(encoding="utf-8"):
            return "requirements.txt"
        raise SubmitError(
            "task sft-qlora precisa do bitsandbytes: crie requirements-qlora.txt (o `init` cria) "
            "ou adicione bitsandbytes ao requirements.txt."
        )
    return "requirements.txt" if plain.is_file() else None


def build_source_dir(source: Path, entry_point: str, target: Path) -> bool:
    """Copia o código para `target` e adiciona o `iu_tracking`. Devolve se há requirements.txt."""
    if not (source / entry_point).is_file():
        raise SubmitError(f"entry_point {entry_point} não encontrado em {source}")
    shutil.copytree(source, target, ignore=SOURCE_IGNORE, dirs_exist_ok=True)
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    if size > MAX_SOURCE_BYTES:
        raise SubmitError(
            f"source_dir tem {size / 1024**2:.0f} MiB (limite {MAX_SOURCE_BYTES // 1024**2} MiB). "
            "Dados e modelos devem ir pelo S3 (train_data, base_model), não junto com o código."
        )
    shutil.copytree(
        TRACKING_PKG,
        target / "iu_tracking",
        ignore=shutil.ignore_patterns("__pycache__"),
        dirs_exist_ok=True,
    )
    return (target / "requirements.txt").is_file()


def _sdk() -> dict[str, Any]:
    """Classes do SDK v3, importadas sob demanda (o import é lento e emite SyntaxWarning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        from sagemaker.core.helper.session_helper import Session
        from sagemaker.core.shapes import Channel, DataSource, S3DataSource
        from sagemaker.core.training.configs import (
            CheckpointConfig,
            Compute,
            InputData,
            SourceCode,
            StoppingCondition,
            Tag,
        )
        from sagemaker.train import ModelTrainer
    return {
        "Session": Session,
        "Channel": Channel,
        "DataSource": DataSource,
        "S3DataSource": S3DataSource,
        "ModelTrainer": ModelTrainer,
        "CheckpointConfig": CheckpointConfig,
        "Compute": Compute,
        "InputData": InputData,
        "SourceCode": SourceCode,
        "StoppingCondition": StoppingCondition,
        "Tag": Tag,
    }


def run_cache_job_for(
    *,
    model_id: str,
    commit: str,
    bucket: str,
    role: str,
    region: str | None,
    tags: dict[str, str],
    env: AwsPlanEnvironment,
    session: Any = None,
    log: Callable[[str], None] = print,
    instance_type: str = CACHE_JOB_INSTANCE_TYPE,
    total_bytes: int | None = None,
    wait: bool = True,
) -> str:
    """Roda o job de cache (CPU por padrão) que baixa o modelo do Hub e grava em models/.

    Com wait=True, espera terminar e confere o `_COMPLETE`. Devolve o nome do job.
    """
    sdk = _sdk()
    if session is None:
        session = sdk["Session"](
            boto_session=env.boto_session,
            default_bucket=bucket,
            default_bucket_prefix=SAGEMAKER_PREFIX,
        )
    prefix = cache.cache_prefix(model_id, commit)
    patterns = cache.select_allow_patterns(cache.list_repo_files(model_id, commit))
    try:
        image_uri = images_catalog.resolve(
            DEFAULT_FRAMEWORK,
            DEFAULT_FRAMEWORK_VERSION,
            DEFAULT_PY_VERSION,
            instance_type,
            region or "us-east-1",
        ).uri
    except images_catalog.ImageNotFound as exc:
        raise SubmitError(f"Imagem do job de cache não resolvida: {exc}") from exc

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy2(FILL_JOB_SCRIPT, Path(tmp) / "fill_job.py")
        (Path(tmp) / "requirements.txt").write_text("huggingface_hub>=0.25\n")
        trainer = sdk["ModelTrainer"](
            sagemaker_session=session,
            role=role,
            base_job_name="iu-model-cache",
            training_image=image_uri,
            source_code=sdk["SourceCode"](
                source_dir=tmp, entry_script="fill_job.py", requirements="requirements.txt"
            ),
            compute=sdk["Compute"](
                instance_type=instance_type,
                instance_count=1,
                volume_size_in_gb=volume_size_gb(total_bytes) if total_bytes else 100,
            ),
            stopping_condition=sdk["StoppingCondition"](
                max_runtime_in_seconds=CACHE_JOB_MAX_RUN_SECONDS
            ),
            environment={
                "IU_MODEL_ID": model_id,
                "IU_MODEL_COMMIT": commit,
                "IU_CACHE_BUCKET": bucket,
                "IU_CACHE_PREFIX": prefix,
                "IU_ALLOW_PATTERNS": json.dumps(patterns),
                "HF_HUB_DISABLE_TELEMETRY": "1",
            },
            tags=[sdk["Tag"](key=k, value=v) for k, v in tags.items()],
        )
        log(f"Job de cache em {instance_type}" + (" (aguarde)..." if wait else "."))
        trainer.train(wait=wait, logs=False)
    job_name = trainer._latest_training_job.training_job_name
    if wait:
        if not cache.read_manifest(env.boto_session.client("s3"), bucket, prefix):
            raise SubmitError(f"O job de cache {job_name} terminou sem gravar o _COMPLETE.")
        log(f"Modelo cacheado em {cache.s3_uri(bucket, prefix)} (job {job_name}).")
    return job_name


def run_cache_job(
    spec: JobSpec,
    plan: Plan,
    env: AwsPlanEnvironment,
    session: Any,
    log: Callable[[str], None],
) -> str:
    if not (plan.tracking_bucket and plan.model.commit and plan.execution_role.value):
        raise SubmitError("Cache miss sem bucket, commit ou role resolvidos.")
    log("Modelo fora do cache: rodando o job de cache antes do treino.")
    return run_cache_job_for(
        model_id=spec.base_model,
        commit=plan.model.commit,
        bucket=plan.tracking_bucket,
        role=plan.execution_role.value,
        region=plan.identity.region,
        tags=plan.tags,
        env=env,
        session=session,
        log=log,
    )


def _inputs(spec: JobSpec, plan: Plan, sdk: dict[str, Any]) -> list[Any]:
    inputs: list[Any] = [sdk["InputData"](channel_name="train", data_source=spec.train_data)]
    if spec.validation_data:
        inputs.append(sdk["InputData"](channel_name="validation", data_source=spec.validation_data))
    if plan.model.s3_uri and plan.model.cache != "disabled":
        if plan.model.input_mode == "FastFile":
            inputs.append(
                sdk["Channel"](
                    channel_name="model",
                    input_mode="FastFile",
                    data_source=sdk["DataSource"](
                        s3_data_source=sdk["S3DataSource"](
                            s3_data_type="S3Prefix",
                            s3_uri=plan.model.s3_uri,
                            s3_data_distribution_type="FullyReplicated",
                        )
                    ),
                )
            )
        else:
            inputs.append(sdk["InputData"](channel_name="model", data_source=plan.model.s3_uri))
    return inputs


def submit_job(
    spec: JobSpec,
    plan: Plan,
    job_dir: Path,
    env: AwsPlanEnvironment,
    log: Callable[[str], None] = print,
) -> SubmitResult:
    if not plan.ready:
        raise SubmitError("O plano tem bloqueios; corrija antes de submeter.")
    sdk = _sdk()
    bucket = plan.tracking_bucket
    assert bucket and plan.image.value and plan.execution_role.value  # garantidos por ready
    session = sdk["Session"](
        boto_session=env.boto_session, default_bucket=bucket, default_bucket_prefix=SAGEMAKER_PREFIX
    )
    tags = [sdk["Tag"](key=k, value=v) for k, v in plan.tags.items()]

    cache_job = None
    if plan.model.cache == "miss":
        cache_job = run_cache_job(spec, plan, env, session, log)

    environment = {
        "IU_AI_ENGINEER_TRACKING_BUCKET": bucket,
        "IU_PLAN_HASH": plan.hash,
        "IU_TASK": spec.task,
        "IU_FRAMEWORK_VERSION": (plan.image_info or {}).get("version") or "",
        "IU_IMAGE_CUDA": (plan.image_info or {}).get("cuda") or "",
        "IU_BASE_MODEL": spec.base_model,
        "IU_BASE_MODEL_REVISION": plan.model.commit or spec.base_model_revision,
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    limits = spec.limits
    stopping = sdk["StoppingCondition"](max_runtime_in_seconds=limits.max_run_seconds)
    if limits.use_spot:
        stopping = sdk["StoppingCondition"](
            max_runtime_in_seconds=limits.max_run_seconds,
            max_wait_time_in_seconds=limits.max_run_seconds * 2,
        )

    checkpoint = None
    checkpoint_uri = None
    if spec.checkpoints.enabled:
        # Um prefixo por submissão: um job novo com o mesmo nome não retoma o checkpoint de outro.
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        checkpoint_uri = (
            f"s3://{bucket}/{SAGEMAKER_PREFIX}/checkpoints/{spec.project}/{spec.name}/{stamp}/"
        )
        checkpoint = sdk["CheckpointConfig"](s3_uri=checkpoint_uri, local_path=CHECKPOINT_DIR)
        environment.update(
            IU_CHECKPOINT_DIR=CHECKPOINT_DIR,
            IU_SAVE_STEPS=str(spec.checkpoints.save_steps),
            IU_SAVE_TOTAL_LIMIT=str(spec.checkpoints.keep_last),
        )

    keep_alive = spec.warm_pool.keep_alive_minutes * 60
    if keep_alive:
        # Cache persistente do warm pool: o pip install do próximo job reaproveita os pacotes.
        environment["PIP_CACHE_DIR"] = f"{WARM_POOL_CACHE_DIR}/pip"

    source = (job_dir / spec.source_dir).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        build_source_dir(source, spec.entry_point, Path(tmp))
        requirements = select_requirements(Path(tmp), spec.task)
        trainer = sdk["ModelTrainer"](
            sagemaker_session=session,
            role=plan.execution_role.value,
            base_job_name=spec.name,
            training_image=plan.image.value,
            source_code=sdk["SourceCode"](
                source_dir=tmp,
                entry_script=spec.entry_point,
                requirements=requirements,
            ),
            compute=sdk["Compute"](
                instance_type=spec.instance_type,
                instance_count=spec.instance_count,
                volume_size_in_gb=plan.config["volume_size_gb"],
                enable_managed_spot_training=limits.use_spot,
                keep_alive_period_in_seconds=keep_alive or None,
            ),
            stopping_condition=stopping,
            checkpoint_config=checkpoint,
            environment=environment,
            hyperparameters={k: str(v) for k, v in spec.hyperparameters.items()},
            tags=tags,
        )
        trainer.train(input_data_config=_inputs(spec, plan, sdk), wait=False, logs=False)
    job_name = trainer._latest_training_job.training_job_name

    run_prefix = f"{RUNS_PREFIX}/{job_name}"
    record = {
        "job_name": job_name,
        "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "submitted_by": plan.identity.arn,
        "cache_job_name": cache_job,
        "checkpoint_uri": checkpoint_uri,
        **plan.model_dump(mode="json"),
    }
    env.boto_session.client("s3").put_object(
        Bucket=bucket,
        Key=f"{run_prefix}/{PLAN_FILE}",
        Body=json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"),
        ContentType="application/json",
    )
    return SubmitResult(
        job_name=job_name,
        run_prefix=f"s3://{bucket}/{run_prefix}/",
        plan_uri=f"s3://{bucket}/{run_prefix}/{PLAN_FILE}",
        cache_job_name=cache_job,
        checkpoint_uri=checkpoint_uri,
    )
