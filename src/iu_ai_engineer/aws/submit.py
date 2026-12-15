"""Submit: transforma o job.yaml e o plano aprovado em training jobs do SageMaker (SDK v3).

Fluxo:
1. Em cache miss, roda antes o job de cache em CPU. No terminal, espera terminar e confere o
   `_COMPLETE`; para o agente (`wait_cache=False`), inicia o job e devolve `CachePending` na hora.
   O mesmo submit, repetido, retoma: cache rodando → pendente; concluído → envia o treino; com
   falha → erro (outra tentativa só com `retry_cache=True`).
2. Monta o source_dir: o código do usuário + o pacote `iu_tracking`.
3. Submete o treino com o ModelTrainer, sem esperar, com canais, tags e limites do plano.
4. Grava o plano em `runs/<job>/plan.json`: é a base do diff com o último run.
"""

from __future__ import annotations

import contextlib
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
from iu_ai_engineer.core import datasets
from iu_ai_engineer.core.config import (
    CACHE_JOB_INSTANCE_TYPE,
    CACHE_JOB_MAX_RUN_SECONDS,
    DEFAULT_FRAMEWORK,
    DEFAULT_FRAMEWORK_VERSION,
    DEFAULT_PY_VERSION,
    RUNS_PREFIX,
    SAGEMAKER_PREFIX,
)
from iu_ai_engineer.core.datasets import AGENT_UPLOAD_LIMIT_BYTES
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


class UploadRequired(SubmitError):
    """Dataset local grande demais para o agente enviar (o comando passaria do tempo do harness)."""

    def __init__(self, item: dict) -> None:
        size = item["bytes"] / 1024**3
        super().__init__(
            f"O dataset {item['path']} tem {size:.1f} GB: envie antes, no seu terminal, com "
            f"`iu-ai-engineer datasets upload {item['path']}` e rode o submit de novo."
        )
        self.item = item


class CachePending(Exception):  # noqa: N818 - não é erro: o job de cache está rodando
    """O modelo está sendo baixado para o cache central; repita o submit para enviar o treino."""

    def __init__(self, job_name: str, elapsed_seconds: float, started: bool) -> None:
        super().__init__(f"Job de cache {job_name} rodando há {elapsed_seconds:.0f}s")
        self.job_name = job_name
        self.elapsed_seconds = elapsed_seconds
        self.started = started  # True: este submit acabou de iniciar o job de cache


CACHE_JOB_PREFIX = "iu-model-cache"
CACHE_FAILURE_WINDOW_HOURS = 24
CACHE_POLL_SECONDS = 15.0


@dataclass(frozen=True)
class SubmitResult:
    job_name: str
    run_prefix: str
    plan_uri: str
    cache_job_name: str | None = None
    checkpoint_uri: str | None = None


def multi_gpu(spec: JobSpec) -> bool:
    """Instância com mais de uma GPU num job de LLM: roda com torchrun."""
    from iu_ai_engineer.catalogs import instances
    from iu_ai_engineer.core import tasks

    if tasks.is_tabular(spec.task):
        return False
    info = instances.get(spec.instance_type) or {}
    return int(info.get("gpu_count") or 1) > 1


def select_requirements(target: Path, task: str) -> str | None:
    """Arquivo de requirements do job. QLoRA precisa do bitsandbytes."""
    from iu_ai_engineer.core import tasks

    plain = target / "requirements.txt"
    if task == "lightgbm":
        lgbm = target / "requirements-lightgbm.txt"
        if not lgbm.exists():
            raise SubmitError(
                "task lightgbm precisa do pacote lightgbm: crie requirements-lightgbm.txt "
                "(o `init` cria) com `-r requirements.txt` e `lightgbm`."
            )
        return lgbm.name
    if tasks.is_qlora(task):
        if (target / "requirements-qlora.txt").is_file():
            return "requirements-qlora.txt"
        if plain.is_file() and "bitsandbytes" in plain.read_text(encoding="utf-8"):
            return "requirements.txt"
        raise SubmitError(
            f"task {task} precisa do bitsandbytes: crie requirements-qlora.txt (o `init` cria) "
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
        from sagemaker.train.distributed import Torchrun
    return {
        "Torchrun": Torchrun,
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
    for_job: str | None = None,
    project: str | None = None,
    submitted_by: str | None = None,
) -> str:
    """Roda o job de cache (CPU por padrão) que baixa o modelo do Hub e grava em models/.

    Grava `runs/<job de cache>/plan.json` (tipo `model_cache`) para o studio mostrar o job desde o
    início. Com wait=True, espera terminar e confere o `_COMPLETE`. Devolve o nome do job.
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
            base_job_name=CACHE_JOB_PREFIX,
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
                **({"IU_FOR_JOB": for_job} if for_job else {}),
            },
            tags=[sdk["Tag"](key=k, value=v) for k, v in tags.items()],
        )
        log(f"Job de cache em {instance_type}" + (" (aguarde)..." if wait else "."))
        trainer.train(wait=False, logs=False)
    job_name = trainer._latest_training_job.training_job_name
    write_cache_tracking(
        env,
        bucket,
        job_name,
        {
            "kind": "model_cache",
            "job_name": job_name,
            "for_job": for_job,
            "submitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "submitted_by": submitted_by,
            "model": {
                "model_id": model_id,
                "commit": commit,
                "s3_uri": cache.s3_uri(bucket, prefix),
            },
            "tags": {**tags, **({"project": project} if project else {})},
            "instance_type": instance_type,
        },
    )
    if wait:
        wait_cache_job(env, job_name, log)
        if not cache.read_manifest(env.boto_session.client("s3"), bucket, prefix):
            raise SubmitError(f"O job de cache {job_name} terminou sem gravar o _COMPLETE.")
        log(f"Modelo cacheado em {cache.s3_uri(bucket, prefix)} (job {job_name}).")
    return job_name


def write_cache_tracking(env: Any, bucket: str, job_name: str, record: dict[str, Any]) -> None:
    """`runs/<job de cache>/plan.json`: o studio descobre o job de cache como qualquer run."""
    # O tracking do cache é só para o studio: uma falha aqui não impede o treino.
    with contextlib.suppress(Exception):
        env.boto_session.client("s3").put_object(
            Bucket=bucket,
            Key=f"{RUNS_PREFIX}/{job_name}/{PLAN_FILE}",
            Body=json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )


def wait_cache_job(env: Any, job_name: str, log: Callable[[str], None]) -> None:
    """Espera o job de cache terminar (modo terminal); erro se ele falhar ou parar."""
    import time

    sm = env.boto_session.client("sagemaker")
    last = None
    while True:
        job = sm.describe_training_job(TrainingJobName=job_name)
        status = job["TrainingJobStatus"]
        if status == "Completed":
            return
        if status in ("Failed", "Stopped"):
            reason = job.get("FailureReason") or status
            raise SubmitError(f"O job de cache {job_name} terminou com {status}: {reason}")
        phase = job.get("SecondaryStatus")
        if phase != last:
            log(f"Job de cache: {phase}")
            last = phase
        time.sleep(CACHE_POLL_SECONDS)


def latest_cache_job(env: Any, model_id: str, commit: str) -> dict[str, Any] | None:
    """O job de cache mais recente para este modelo e commit (qualquer estado), ou None."""
    sm = env.boto_session.client("sagemaker")
    summaries = sm.list_training_jobs(
        NameContains=CACHE_JOB_PREFIX, SortBy="CreationTime", SortOrder="Descending", MaxResults=20
    ).get("TrainingJobSummaries", [])
    for item in summaries:
        job = sm.describe_training_job(TrainingJobName=item["TrainingJobName"])
        environment = job.get("Environment") or {}
        if (
            environment.get("IU_MODEL_ID") == model_id
            and environment.get("IU_MODEL_COMMIT") == commit
        ):
            return job
    return None


def cache_status(env: Any, model_id: str, commit: str, retry: bool) -> str | None:
    """Para o submit do agente: nome do job de cache rodando (pendente), None se não há nenhum.

    Um job de cache que falhou nas últimas 24 h vira erro, para não tentar de novo em loop sem o
    usuário saber; `retry=True` ignora a falha e deixa iniciar outro.
    """
    job = latest_cache_job(env, model_id, commit)
    if job is None:
        return None
    status = job["TrainingJobStatus"]
    if status in ("InProgress", "Stopping"):
        return job["TrainingJobName"]
    created = job.get("CreationTime")
    recent = (
        isinstance(created, datetime)
        and (datetime.now(UTC) - created).total_seconds() < CACHE_FAILURE_WINDOW_HOURS * 3600
    )
    if status in ("Failed", "Stopped") and recent and not retry:
        reason = job.get("FailureReason") or status
        raise SubmitError(
            f"O job de cache {job['TrainingJobName']} terminou com {status}: {reason}. "
            "Para tentar de novo, rode o submit com --retry-cache."
        )
    return None


def _elapsed(env: Any, job_name: str) -> float:
    job = env.boto_session.client("sagemaker").describe_training_job(TrainingJobName=job_name)
    created = job.get("CreationTime")
    return (datetime.now(UTC) - created).total_seconds() if isinstance(created, datetime) else 0.0


def run_cache_job(
    spec: JobSpec,
    plan: Plan,
    env: AwsPlanEnvironment,
    session: Any,
    log: Callable[[str], None],
    wait: bool = True,
    retry: bool = False,
) -> str:
    """Garante o modelo no cache antes do treino.

    wait=True (terminal): inicia o job de cache e espera. wait=False (agente): se já há um job de
    cache rodando para o modelo, ou se acabou de iniciar um, levanta `CachePending`.
    """
    if not (plan.tracking_bucket and plan.model.commit and plan.execution_role.value):
        raise SubmitError("Cache miss sem bucket, commit ou role resolvidos.")
    if not wait:
        running = cache_status(env, spec.base_model, plan.model.commit, retry)
        if running:
            raise CachePending(running, _elapsed(env, running), started=False)
    log("Modelo fora do cache: rodando o job de cache antes do treino.")
    job_name = run_cache_job_for(
        model_id=spec.base_model,
        commit=plan.model.commit,
        bucket=plan.tracking_bucket,
        role=plan.execution_role.value,
        region=plan.identity.region,
        tags=plan.tags,
        env=env,
        session=session,
        log=log,
        wait=wait,
        for_job=spec.name,
        project=spec.project,
        submitted_by=plan.identity.arn,
    )
    if not wait:
        raise CachePending(job_name, 0.0, started=True)
    return job_name


def upload_datasets(
    plan: Plan, env: Any, log: Callable[[str], None], interactive: bool = True
) -> None:
    """Envia os datasets locais do plano para o bucket (só os que ainda não estão lá)."""
    pending = [d for d in plan.datasets if not d.get("uploaded")]
    if not interactive:
        for item in pending:
            if item["bytes"] > AGENT_UPLOAD_LIMIT_BYTES:
                raise UploadRequired(item)
    s3 = env.boto_session.client("s3") if pending else None
    for item in pending:
        name = Path(item["local_path"]).name
        size_mb = item["bytes"] / 1024**2
        marks = {25, 50, 75}

        def progress(sent: int, total: int, name: str = name, marks: set = marks) -> None:
            pct = int(100 * sent / total) if total else 100
            for mark in sorted(marks):
                if pct >= mark:
                    log(f"Enviando {name}: {mark}%")
                    marks.discard(mark)

        log(f"Enviando o dataset {name} ({size_mb:.1f} MB) para {item['s3_uri']}")
        datasets.upload(item, s3, progress)
        item["uploaded"] = True


def data_uri(plan: Plan, field: str, value: str | None) -> str | None:
    """URI do canal: a do job.yaml ou, para um arquivo local, o destino no bucket."""
    for item in plan.datasets:
        if item["field"] == field:
            return item["s3_uri"]
    return value


def _inputs(spec: JobSpec, plan: Plan, sdk: dict[str, Any]) -> list[Any]:
    train = data_uri(plan, "train_data", spec.train_data)
    inputs: list[Any] = [sdk["InputData"](channel_name="train", data_source=train)]
    validation = data_uri(plan, "validation_data", spec.validation_data)
    if validation:
        inputs.append(sdk["InputData"](channel_name="validation", data_source=validation))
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
    wait_cache: bool = True,
    retry_cache: bool = False,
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

    upload_datasets(plan, env, log, interactive=wait_cache)

    cache_job = None
    if plan.model.cache == "miss":
        cache_job = run_cache_job(spec, plan, env, session, log, wait=wait_cache, retry=retry_cache)
    elif plan.model.cache == "hit" and plan.model.commit and not spec.model_from_s3:
        # O cache pode ter sido feito por um submit anterior deste mesmo job (fluxo do agente):
        # o job de cache entra no registro do run para o studio somar tempo e custo.
        try:
            recent = latest_cache_job(env, spec.base_model, plan.model.commit)
        except Exception:
            recent = None
        mine = recent and (recent.get("Environment") or {}).get("IU_FOR_JOB") == spec.name
        if mine and recent["TrainingJobStatus"] == "Completed":
            ended = recent.get("TrainingEndTime")
            fresh = (
                isinstance(ended, datetime)
                and (datetime.now(UTC) - ended).total_seconds() < 6 * 3600
            )
            if fresh:
                cache_job = recent["TrainingJobName"]

    environment = {
        "IU_AI_ENGINEER_TRACKING_BUCKET": bucket,
        "IU_PLAN_HASH": plan.hash,
        "IU_TASK": spec.task,
        "IU_FRAMEWORK_VERSION": (plan.image_info or {}).get("version") or "",
        "IU_IMAGE_CUDA": (plan.image_info or {}).get("cuda") or "",
        "IU_BASE_MODEL": spec.base_model or "",
        "IU_BASE_MODEL_REVISION": plan.model.commit or spec.base_model_revision,
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if spec.tabular is not None:
        # ML clássico (F8): o template lê alvo, tipo de problema e colunas de id daqui.
        environment["IU_TABULAR"] = json.dumps(spec.tabular.model_dump(mode="json"))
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
            # Várias GPUs na instância (F7): torchrun com um processo por GPU (DDP no LoRA/QLoRA,
            # FSDP no full fine-tuning). Uma GPU: o script roda direto, como antes.
            distributed=sdk["Torchrun"]() if multi_gpu(spec) else None,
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
