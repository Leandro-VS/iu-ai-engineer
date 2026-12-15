"""Plano de um job: o dry-run único usado pelo CLI, pelo agente e pelo studio.

O plano junta o que vai ser submetido (a config resolvida) e o que o usuário precisa revisar
antes de confirmar: identidade, bucket, role, imagem, instância, custo, limites, tags, status do
cache do modelo, diffs e violações.

O `hash` cobre só o que será submetido. O submit vai recusar um `--plan-hash` diferente, para
garantir que o job submetido é exatamente o que o usuário revisou.

Toda consulta externa (STS, S3, Hub, Price List, SDK do SageMaker) passa por um
`PlanEnvironment`, para o plano ser testável sem AWS. A implementação real fica em
`iu_ai_engineer.aws.plan_env`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from iu_ai_engineer import __version__
from iu_ai_engineer.catalogs import images as images_catalog
from iu_ai_engineer.catalogs import instances as instances_catalog
from iu_ai_engineer.core import datasets, tabular, tasks
from iu_ai_engineer.core.config import (
    CACHE_JOB_INSTANCE_TYPE,
    CACHE_JOB_MAX_RUN_SECONDS,
    EXECUTION_ROLE_ENV,
    FASTFILE_THRESHOLD_BYTES,
    RUNS_PREFIX,
)
from iu_ai_engineer.core.job_spec import JobSpec
from iu_ai_engineer.core.policies import Violation, resolve_tracking_bucket, validate_job
from iu_ai_engineer.core.script_check import check_script

PLAN_VERSION = 1

CacheState = Literal["hit", "miss", "disabled", "unknown", "n/a"]


class Identity(BaseModel):
    ok: bool
    account: str | None = None
    arn: str | None = None
    region: str | None = None
    expires_at: str | None = None
    error: str | None = None


class Resolved(BaseModel):
    """Um valor resolvido e de onde ele veio (job.yaml, variável de ambiente, SDK...)."""

    value: str | None
    source: str


class ModelStatus(BaseModel):
    source: Literal["hub", "s3", "none"]  # none: ML clássico (sem modelo base)
    model_id: str | None = None
    revision: str | None = None
    commit: str | None = None
    cache: CacheState
    s3_uri: str | None = None
    total_bytes: int | None = None
    input_mode: Literal["File", "FastFile"] = "File"
    error: str | None = None


class Price(BaseModel):
    usd_per_hour: float | None
    source: str


class CostEstimate(BaseModel):
    usd_per_hour: float | None
    price_source: str
    worst_case_usd: float | None
    max_cost_usd: float
    cache_job_worst_case_usd: float | None = None
    warm_pool_idle_usd: float | None = None
    note: str = (
        "Pior caso: preço on-demand × max_run_seconds × instâncias. "
        "O custo real é pelo tempo faturado e costuma ser bem menor."
    )


class WarmPoolPool(BaseModel):
    """Um warm pool disponível na conta (de um job anterior)."""

    job_name: str
    instance_type: str
    instance_count: int
    volume_size_gb: int
    role_arn: str


class WarmPoolPlan(BaseModel):
    keep_alive_minutes: int
    idle_worst_case_usd: float | None = None
    reuse_from: str | None = None  # job cujo pool deve ser reaproveitado
    other_available: list[str] = []  # pools disponíveis que não casam (seguem cobrando)


class Change(BaseModel):
    key: str
    before: Any = None
    after: Any = None


class Plan(BaseModel):
    plan_version: int = PLAN_VERSION
    tool_version: str = __version__
    created_at: str
    ready: bool
    hash: str
    identity: Identity
    tracking_bucket: str | None
    run_prefix: str | None
    execution_role: Resolved
    image: Resolved
    image_info: dict | None = None
    gpu: dict | None = None
    sizing: dict | None = None
    model: ModelStatus
    warm_pool: WarmPoolPlan | None = None
    cost: CostEstimate
    tags: dict[str, str]
    config: dict[str, Any]
    diff_vs_template: list[Change]
    last_run: str | None = None
    diff_vs_last_run: list[Change] | None = None
    violations: list[dict[str, str]]
    warnings: list[str]
    datasets: list[dict[str, Any]] = []  # arquivos locais que o submit envia para o bucket
    script: dict[str, Any] | None = None  # checagem do train.py (core/script_check.py)


class PlanEnvironment(Protocol):
    def identity(self) -> Identity: ...

    def model_status(self, spec: JobSpec, bucket: str | None) -> ModelStatus: ...

    def price(self, instance_type: str, region: str | None) -> Price: ...

    def last_run_config(self, bucket: str | None, name: str) -> tuple[str, dict] | None:
        """Nome e `config` do plano do último run com esse nome, se houver."""
        ...

    def check_data(self, uri: str) -> str | None:
        """None se o dataset existe e é legível; senão, o motivo."""
        ...

    def available_warm_pools(self) -> list[WarmPoolPool]:
        """Warm pools com status Available na conta e região."""
        ...


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):  # dict vazio some: {} e "sem chaves" são a mesma coisa
            out.update(flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def diff(before: dict[str, Any], after: dict[str, Any]) -> list[Change]:
    a, b = flatten(before), flatten(after)
    return [
        Change(key=k, before=a.get(k), after=b.get(k))
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k)
    ]


def template_baseline(spec: JobSpec) -> dict[str, Any]:
    """O template do `init` com os campos de identificação do job, para destacar o que mudou."""
    from iu_ai_engineer.core.job_file import INIT_FIELDS, template_values

    values = template_values(tasks.template_for(spec.task))
    current = spec.model_dump(mode="json")
    for field in INIT_FIELDS:
        if current.get(field) is not None:
            values[field] = current[field]
    if tasks.is_tabular(spec.task):
        # A coluna alvo identifica o job; o framework vem da task.
        values["tabular"] = {**values.get("tabular", {}), "target": current["tabular"]["target"]}
        values.pop("framework", None)
    return JobSpec.model_validate(values).model_dump(mode="json")


BASE_VOLUME_GB = 50


def volume_size_gb(total_bytes: int | None, full: bool = False, checkpoints_kept: int = 0) -> int:
    """Disco do job: folga para o modelo (cópia, cache e saída) além do mínimo de 50 GB.

    No full fine-tuning (F7) a saída é o modelo inteiro e cada checkpoint leva pesos + estados do
    otimizador (~7× o tamanho do modelo em bf16)."""
    if not total_bytes:
        return BASE_VOLUME_GB
    size = total_bytes * 3
    if full:
        size += total_bytes * 7 * (checkpoints_kept + 1 if checkpoints_kept else 0)
    return max(BASE_VOLUME_GB, math.ceil(size / 1024**3) + 20)


def resolve_image(
    spec: JobSpec, region: str | None
) -> tuple[Resolved, tuple[str, str] | None, dict | None]:
    """Imagem do job pelo catálogo: (imagem, suporte da AWS, dados da imagem no catálogo)."""

    def info(image: images_catalog.Image) -> dict:
        keys = ("framework", "version", "py_version", "processor", "cuda", "eop")
        return {k: image.entry.get(k) for k in keys}

    if spec.image_uri:
        found = images_catalog.find_by_uri(spec.image_uri)
        resolved = Resolved(value=spec.image_uri, source="job.yaml")
        return resolved, (found.support() if found else None), (info(found) if found else None)
    if not region:
        return Resolved(value=None, source="região AWS não definida"), None, None
    fw = spec.framework
    try:
        image = images_catalog.resolve(
            fw.name, fw.version, fw.py_version, spec.instance_type, region
        )
    except images_catalog.ImageNotFound as exc:
        return Resolved(value=None, source=str(exc)), None, None
    return Resolved(value=image.uri, source="catálogo"), image.support(), info(image)


def compatibility_problems(
    spec: JobSpec, image_info: dict | None
) -> tuple[list[Violation], list[str]]:
    """Incompatibilidades entre tarefa, instância e imagem, com causa e correção explicadas."""
    violations: list[Violation] = []
    warnings: list[str] = []
    gpu_family = images_catalog.processor_for(spec.instance_type) == "gpu"
    gpu = instances_catalog.get(spec.instance_type)
    if tasks.is_tabular(spec.task):
        if gpu_family and spec.task != "xgboost":
            warnings.append(
                f"{spec.task} não usa GPU: a {spec.instance_type} cobra a GPU sem proveito. "
                "Prefira uma instância de CPU (ex.: ml.m5.xlarge)."
            )
        elif gpu_family:
            warnings.append(
                "XGBoost com GPU: o template usa device=cuda. Para datasets pequenos, uma "
                "instância de CPU (ml.m5) costuma sair mais barata."
            )
        return violations, warnings
    if not gpu_family:
        if tasks.is_qlora(spec.task):
            violations.append(
                Violation(
                    rule="qlora-needs-gpu",
                    message=f"QLoRA carrega o modelo em 4 bits com o bitsandbytes, que precisa de "
                    f"GPU, e a {spec.instance_type} não tem GPU.",
                    fix="Use uma instância com GPU (ex.: ml.g5.xlarge) ou task: "
                    f"{tasks.with_adapter(spec.task, 'lora')}.",
                )
            )
        else:
            warnings.append(
                f"A {spec.instance_type} não tem GPU: fine-tuning de LLM em CPU é dezenas de vezes "
                "mais lento e costuma sair mais caro que uma instância com GPU."
            )
        return violations, warnings
    if gpu is None:
        warnings.append(
            f"A {spec.instance_type} não está no catálogo de instâncias com GPU: não foi possível "
            "conferir a compatibilidade da GPU com a imagem."
        )
        return violations, warnings
    if tasks.is_full(spec.task):
        if not gpu["bf16"]:
            violations.append(
                Violation(
                    rule="full-needs-bf16",
                    message=f"Full fine-tuning treina em bf16, e a GPU {gpu['gpu']} da "
                    f"{spec.instance_type} não tem bf16.",
                    fix="Use g5, g6, g6e, p4d ou p5, ou task: "
                    f"{tasks.with_adapter(spec.task, 'lora')}.",
                )
            )
        warnings.append(
            "Full fine-tuning: todos os pesos são treinados e o resultado é o modelo inteiro "
            "(do tamanho do modelo base), não um adapter. Custa bem mais memória e tempo que o "
            "LoRA; use quando o LoRA não chega na qualidade necessária."
        )
        if spec.checkpoints.enabled:
            warnings.append(
                "Checkpoints no full fine-tuning guardam pesos e estados do otimizador (~7× o "
                "tamanho do modelo cada): o disco do job e o S3 crescem na mesma proporção."
            )
    if gpu["gpu_count"] > 1:
        how = (
            "FSDP divide pesos, gradientes e otimizador entre elas"
            if tasks.is_full(spec.task)
            else "DDP treina uma cópia por GPU e divide o batch"
        )
        warnings.append(
            f"A {spec.instance_type} tem {gpu['gpu_count']} GPUs: o job roda com torchrun "
            f"({how}). O batch efetivo é batch × acumulação × {gpu['gpu_count']}."
        )
    cuda = (image_info or {}).get("cuda") or ""
    major, minor = (int(x) for x in gpu["compute_capability"].split("."))
    if cuda.startswith("cu13") and (major, minor) < (7, 5):
        version = (image_info or {}).get("version")
        violations.append(
            Violation(
                rule="gpu-too-old",
                message=f"A imagem PyTorch {version} usa CUDA {cuda}, que só suporta GPUs com "
                f"compute capability 7.5 ou mais. A GPU {gpu['gpu']} da {spec.instance_type} tem "
                f"{gpu['compute_capability']}: o treino falharia ao usar a GPU.",
                fix="Use uma instância g4dn, g5, g6, g6e, p4d ou p5, ou uma imagem com CUDA 12 "
                "(PyTorch 2.8 ou anterior, já fora do período de patches da AWS).",
            )
        )
    return violations, warnings


def plan_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def resolve_execution_role(spec: JobSpec) -> Resolved:
    if spec.execution_role:
        return Resolved(value=spec.execution_role, source="job.yaml")
    if os.environ.get(EXECUTION_ROLE_ENV):
        return Resolved(value=os.environ[EXECUTION_ROLE_ENV], source=EXECUTION_ROLE_ENV)
    return Resolved(value=None, source="não definida")


def _worst_case(price: Price, seconds: int, count: int) -> float | None:
    if price.usd_per_hour is None:
        return None
    return round(price.usd_per_hour * seconds / 3600 * count, 2)


def build_plan(
    spec: JobSpec,
    env: PlanEnvironment,
    *,
    cli_bucket: str | None = None,
    job_dir: Any = None,
) -> Plan:
    violations: list[Violation] = list(validate_job(spec, cli_bucket=cli_bucket))
    warnings: list[str] = []

    identity = env.identity()
    if not identity.ok:
        violations.append(
            Violation(
                rule="aws-credentials",
                message=f"Credenciais AWS indisponíveis: {identity.error}",
                fix="Rode `iu-ai-engineer doctor` e siga a skill aws-auth.",
            )
        )

    bucket = resolve_tracking_bucket(spec, cli_bucket)
    role = resolve_execution_role(spec)
    if role.value is None:
        violations.append(
            Violation(
                rule="execution-role-required",
                message="Nenhuma execution role definida para o training job.",
                fix=f"Defina execution_role no job.yaml ou a variável {EXECUTION_ROLE_ENV}.",
            )
        )

    image, image_support, image_info = resolve_image(spec, identity.region)
    compat_violations, compat_warnings = compatibility_problems(spec, image_info)
    violations += compat_violations
    warnings += compat_warnings
    if image.value is None:
        violations.append(
            Violation(
                rule="image-required",
                message=f"Não foi possível resolver a imagem DLC: {image.source}.",
                fix="Confira framework.version e framework.py_version (`iu-ai-engineer images "
                "list`) ou a região.",
            )
        )
    elif image_support is None:
        violations.append(
            Violation(
                rule="image-not-in-catalog",
                message="O image_uri do job.yaml não é uma DLC do catálogo.",
                fix="Remova image_uri para usar framework, ou escolha uma imagem de "
                "`iu-ai-engineer images list`.",
            )
        )
    elif image_support[0] in ("ended", "ending") or (
        image_support[0] == "unknown" and spec.framework.name == "pytorch"
    ):
        newest = images_catalog.latest(
            spec.framework.name, images_catalog.processor_for(spec.instance_type)
        )
        hint = (
            f" Considere framework.version {newest['version']} ({newest['py_version']})."
            if newest and newest["version"] != spec.framework.version
            else ""
        )
        warnings.append(f"Imagem {image_support[1]}.{hint}")

    local_datasets: list[datasets.LocalDataset] = []
    for label, uri in (("train_data", spec.train_data), ("validation_data", spec.validation_data)):
        if datasets.is_local(uri):
            found = datasets.describe(label, uri, job_dir, spec.project, bucket)
            if isinstance(found, str):
                violations.append(
                    Violation(
                        rule="dataset-not-found",
                        message=f"{label} ({uri}): {found}",
                        fix="Confira o caminho no job.yaml (relativo à pasta do job.yaml).",
                    )
                )
                continue
            if found.s3_uri and identity.ok:
                found.uploaded = env.check_data(found.s3_uri) is None
            local_datasets.append(found)
            continue
        problem = env.check_data(uri) if uri and identity.ok else None
        if problem:
            violations.append(
                Violation(
                    rule="dataset-not-found",
                    message=f"{label} ({uri}): {problem}",
                    fix="Confira a URI no job.yaml e se o arquivo foi enviado para o bucket.",
                )
            )

    if tasks.is_tabular(spec.task) and spec.tabular and datasets.is_local(spec.train_data):
        # CSV local: confere a coluna alvo no cabeçalho antes de subir o arquivo.
        local = datasets.resolve(spec.train_data, job_dir)
        problem = (
            tabular.local_header_problem(local, spec.tabular.target) if local.exists() else None
        )
        if problem:
            violations.append(
                Violation(
                    rule="tabular-target-missing",
                    message=problem,
                    fix="Ajuste tabular.target no job.yaml para o nome exato da coluna.",
                )
            )

    model = (
        ModelStatus(source="none", cache="n/a")
        if tasks.is_tabular(spec.task)
        else env.model_status(spec, bucket)
    )
    if model.total_bytes is not None and model.total_bytes > FASTFILE_THRESHOLD_BYTES:
        model.input_mode = "FastFile"
    if model.error:
        warnings.append(f"Status do modelo incompleto: {model.error}")

    price = env.price(spec.instance_type, identity.region)
    worst = _worst_case(price, spec.limits.max_run_seconds, spec.instance_count)
    cost = CostEstimate(
        usd_per_hour=price.usd_per_hour,
        price_source=price.source,
        worst_case_usd=worst,
        max_cost_usd=spec.limits.max_cost_usd,
    )
    if worst is None:
        warnings.append(f"Preço de {spec.instance_type} indisponível: custo não estimado.")
    elif worst > spec.limits.max_cost_usd:
        violations.append(
            Violation(
                rule="cost-limit",
                message=(
                    f"O pior caso (US$ {worst:.2f}) passa do limite de "
                    f"US$ {spec.limits.max_cost_usd:.2f}."
                ),
                fix="Reduza limits.max_run_seconds ou aumente limits.max_cost_usd.",
            )
        )
    if spec.limits.use_spot:
        warnings.append("Spot ativado: o custo mostrado é on-demand; com spot tende a ser menor.")
        if not spec.checkpoints.enabled:
            warnings.append(
                "Spot sem checkpoints: se a AWS interromper a máquina, o treino recomeça do zero. "
                "Considere checkpoints.enabled: true."
            )
    sizing = None
    if tasks.is_tabular(spec.task):
        if identity.ok or datasets.is_local(spec.train_data):
            try:
                sizing, sizing_warnings = tabular.plan_summary(spec, env, price, job_dir=job_dir)
                warnings += sizing_warnings
            except Exception as exc:  # informativo: nunca derruba o plano
                warnings.append(f"Dimensionamento indisponível: {exc}")
    elif identity.ok and hasattr(env, "model_files"):
        from iu_ai_engineer.core.sizing_report import size_current

        try:
            sizing, sizing_warnings = size_current(spec, env, model, price, job_dir=job_dir)
            warnings += sizing_warnings
        except Exception as exc:  # o dimensionamento é informativo: nunca derruba o plano
            warnings.append(f"Dimensionamento indisponível: {exc}")

    warm = None
    if spec.warm_pool.enabled:
        keep = spec.warm_pool.keep_alive_minutes
        idle = _worst_case(price, keep * 60, spec.instance_count)
        cost.warm_pool_idle_usd = idle
        warm = WarmPoolPlan(keep_alive_minutes=keep, idle_worst_case_usd=idle)
        if spec.limits.use_spot:
            violations.append(
                Violation(
                    rule="warm-pool-spot",
                    message="A AWS não suporta warm pool com instâncias spot.",
                    fix="Use limits.use_spot: false ou warm_pool.keep_alive_minutes: 0.",
                )
            )
        if worst is not None and idle is not None and worst + idle > spec.limits.max_cost_usd:
            violations.append(
                Violation(
                    rule="cost-limit",
                    message=(
                        f"Treino (US$ {worst:.2f}) + máquina ociosa no warm pool "
                        f"(US$ {idle:.2f}) passam do limite de US$ {spec.limits.max_cost_usd:.2f}."
                    ),
                    fix="Reduza warm_pool.keep_alive_minutes ou limits.max_run_seconds, "
                    "ou aumente limits.max_cost_usd.",
                )
            )
        warnings.append(
            f"Warm pool: a máquina fica ligada por até {keep} min após o job, cobrando instância "
            "e disco. Encerre antes com `iu-ai-engineer warm-pool stop <job>`."
        )

    if model.cache == "miss":
        cache_price = env.price(CACHE_JOB_INSTANCE_TYPE, identity.region)
        cost.cache_job_worst_case_usd = _worst_case(cache_price, CACHE_JOB_MAX_RUN_SECONDS, 1)
        warnings.append(
            f"Modelo fora do cache: um job de cache em {CACHE_JOB_INSTANCE_TYPE} "
            "roda antes do treino."
        )

    volume = volume_size_gb(
        model.total_bytes,
        full=tasks.is_full(spec.task),
        checkpoints_kept=spec.checkpoints.keep_last if spec.checkpoints.enabled else 0,
    )
    try:
        pools = env.available_warm_pools() if identity.ok else []
    except Exception:  # sem permissão para listar: o reaproveitamento é só informativo
        pools = []
    matching = [
        p
        for p in pools
        if (p.instance_type, p.instance_count, p.volume_size_gb, p.role_arn)
        == (spec.instance_type, spec.instance_count, volume, role.value)
    ]
    others = [p.job_name for p in pools if p not in matching]
    if matching and not spec.limits.use_spot:
        if warm is None:
            warm = WarmPoolPlan(keep_alive_minutes=0)
        warm.reuse_from = matching[0].job_name
    if others:
        if warm is None:
            warm = WarmPoolPlan(keep_alive_minutes=0)
        warm.other_available = others
        warnings.append(
            f"Há warm pool(s) disponível(is) que este job não vai reaproveitar e que seguem "
            f"cobrando: {', '.join(others)}. Encerre com `iu-ai-engineer warm-pool stop <job>`."
        )

    tags = spec.tags()
    config = {
        "spec": spec.model_dump(mode="json"),
        "account": identity.account,
        "region": identity.region,
        "tracking_bucket": bucket,
        "execution_role": role.value,
        "image_uri": image.value,
        # Estado do cache (hit/miss) e o modo de entrada que deriva dele ficam fora do hash: o
        # cache terminar entre o ok do usuário e o envio do treino não muda o que foi aprovado.
        "model": {"commit": model.commit, "s3_uri": model.s3_uri},
        "volume_size_gb": volume,
        "tags": tags,
    }
    if local_datasets:
        # O conteúdo do arquivo entra no hash: mudar o dataset pede um novo ok.
        config["datasets"] = {d.field: d.sha256 for d in local_datasets}

    # Script de treino: avisos se faltar uma peça de que o job ou as ferramentas dependem.
    script = check_script(job_dir, spec) if tasks.is_llm(spec.task) else None
    if script:
        warnings += script["warnings"]
    if tasks.is_custom(spec.task):
        warnings.append(
            "Script próprio (task: custom): o formato do dataset não é conferido e a memória e o "
            "tempo são estimados como se fosse SFT com LoRA."
        )

    last = env.last_run_config(bucket, spec.name)
    last_name, diff_last = (None, None)
    if last is not None:
        last_name, last_config = last
        diff_last = diff(last_config.get("spec", {}), config["spec"])

    return Plan(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        ready=not violations,
        hash=plan_hash(config),
        identity=identity,
        tracking_bucket=bucket,
        run_prefix=f"{RUNS_PREFIX}/{spec.name}-<timestamp>/" if bucket else None,
        execution_role=role,
        image=image,
        image_info=image_info,
        gpu=instances_catalog.get(spec.instance_type),
        sizing=sizing,
        model=model,
        warm_pool=warm,
        cost=cost,
        tags=tags,
        config=config,
        diff_vs_template=diff(template_baseline(spec), config["spec"]),
        last_run=last_name,
        diff_vs_last_run=diff_last,
        violations=[v.to_dict() for v in violations],
        warnings=warnings,
        datasets=[d.to_dict() for d in local_datasets],
        script=script,
    )


def _usd(value: float | None) -> str:
    return "n/d" if value is None else f"US$ {value:.2f}"


def _duration(seconds: int) -> str:
    hours, rest = divmod(seconds, 3600)
    return f"{hours} h {rest // 60:02d} min" if hours else f"{rest // 60} min"


def render_plan(plan: Plan) -> str:
    """Texto do plano para o terminal. O studio e o agente usam o JSON."""
    spec = plan.config["spec"]
    limits = spec["limits"]
    model = plan.model
    lines = [
        f"Plano do job {spec['name']} (projeto {spec['project']})  hash {plan.hash}",
        "",
        f"  Conta/região:  {plan.identity.account or 'n/d'} / {plan.identity.region or 'n/d'}",
        f"  Identidade:    {plan.identity.arn or plan.identity.error}",
        f"  Bucket:        {plan.tracking_bucket or 'n/d'}  ({plan.run_prefix or '-'})",
        f"  Role:          {plan.execution_role.value or 'n/d'}  [{plan.execution_role.source}]",
        f"  Imagem:        {plan.image.value or 'n/d'}  [{plan.image.source}]",
        f"  Tarefa:        {spec['task']}",
        "  GPU:           "
        + (
            f"{plan.gpu['gpu']} {plan.gpu['vram_gib']} GiB × {plan.gpu['gpu_count']} "
            f"(compute {plan.gpu['compute_capability']}, "
            f"{'com' if plan.gpu['bf16'] else 'sem'} bf16)"
            if plan.gpu
            else (
                "não usa (ML clássico em CPU)"
                if tasks.is_tabular(spec["task"])
                else "sem GPU ou fora do catálogo"
            )
        ),
        f"  Instância:     {spec['instance_type']} × {spec['instance_count']}"
        f"{'  (spot)' if limits['use_spot'] else ''}",
    ]
    if model.source == "none":
        tab = spec.get("tabular") or {}
        lines.append("  Modelo:        não se aplica (ML clássico, treina do zero)")
        lines.append(
            f"  Alvo:          {tab.get('target')} ({tab.get('problem_type')}), "
            f"imagem {spec['framework']['name']} {spec['framework']['version']}"
        )
    elif model.source == "s3":
        lines.append(f"  Modelo:        {model.s3_uri}")
    else:
        commit = (model.commit or "?")[:12]
        lines.append(f"  Modelo:        {model.model_id}@{model.revision} ({commit})")
    if model.source != "none":
        lines.append(f"  Cache/entrada: {model.cache}, {model.input_mode}")
    for item in plan.datasets:
        size = f"{item['bytes'] / 1024**2:.1f} MB".replace(".", ",")
        where = "já está no bucket" if item.get("uploaded") else "enviado no submit"
        lines.append(f"  Dataset local: {item['path']} ({size}) → {item['s3_uri']} [{where}]")
    lines += [
        f"  Limites:       {_duration(limits['max_run_seconds'])}, "
        f"até {_usd(limits['max_cost_usd'])}",
        f"  Custo:         {_usd(plan.cost.usd_per_hour)}/h [{plan.cost.price_source}], "
        f"pior caso {_usd(plan.cost.worst_case_usd)}",
    ]
    if plan.cost.cache_job_worst_case_usd is not None:
        lines.append(f"  Job de cache:  pior caso {_usd(plan.cost.cache_job_worst_case_usd)}")
    ckpt = spec["checkpoints"]
    lines.append(
        "  Checkpoints:   "
        + (
            f"a cada {ckpt['save_steps']} passos, mantém {ckpt['keep_last']}"
            if ckpt["enabled"]
            else "desligados"
        )
    )
    sz = plan.sizing or {}
    tab_ds = (sz.get("dataset") or {}) if "target_found" in (sz.get("dataset") or {}) else None
    if tab_ds:
        rows = tab_ds.get("estimated_rows")
        lines.append(
            f"  Dataset:       {tab_ds['format']}"
            + (f", ~{rows} linhas" if rows else "")
            + (f", {tab_ds['features']} features" if tab_ds.get("features") else "")
            + (
                f", problema {tab_ds['inferred_problem']} (inferido)"
                if tab_ds.get("inferred_problem")
                else ""
            )
        )
    if sz.get("ram_needed_gib") is not None:
        minutes = f", ~{math.ceil(sz['train_seconds'] / 60)} min" if sz.get("train_seconds") else ""
        lines.append(
            f"  RAM:           ~{sz['ram_needed_gib']:.1f} de {sz['ram_gib']} GiB"
            f"{minutes}, estimativa"
        )
    if sz.get("memory"):
        line = (
            f"  Memória GPU:   ~{sz['memory']['total']:.1f} de {sz['usable_gib']:.1f} GiB "
            f"({sz['memory_share']:.0%}), estimativa"
        )
        if sz.get("train_seconds") is not None:
            line += f"; treino ~{max(1, round(sz['train_seconds'] / 60))} min"
        lines.append(line)
    if sz.get("dataset") and "exact_count" in sz["dataset"]:
        ds = sz["dataset"]
        lines.append(
            f"  Dataset:       {'~' if not ds['exact_count'] else ''}{ds['examples']} exemplos, "
            f"média {ds['avg_tokens']:.0f} tokens (p95 {ds['p95_tokens']})"
        )
    wp = plan.warm_pool
    if wp and wp.keep_alive_minutes:
        lines.append(
            f"  Warm pool:     {wp.keep_alive_minutes} min após o job, "
            f"ociosa até {_usd(wp.idle_worst_case_usd)}"
        )
    else:
        lines.append("  Warm pool:     desligado")
    if wp and wp.reuse_from:
        lines.append(f"  Reaproveita:   provavelmente a máquina do job {wp.reuse_from}")
    lines.append(f"  Tags:          {', '.join(f'{k}={v}' for k, v in plan.tags.items())}")

    lines += ["", "  Hiperparâmetros:"]
    hps = spec.get("hyperparameters") or {}
    lines += [f"    {k}: {v}" for k, v in hps.items()] or ["    (nenhum)"]

    if plan.diff_vs_template:
        lines += ["", "  Diferente do template:"]
        lines += [f"    {c.key}: {c.before} → {c.after}" for c in plan.diff_vs_template]
    if plan.last_run:
        lines += ["", f"  Mudanças desde o último run ({plan.last_run}):"]
        lines += [f"    {c.key}: {c.before} → {c.after}" for c in plan.diff_vs_last_run or []]
        if not plan.diff_vs_last_run:
            lines.append("    nenhuma")

    if plan.warnings:
        lines += ["", "  Avisos:"] + [f"    - {w}" for w in plan.warnings]
    if plan.violations:
        lines += ["", "  Bloqueios:"]
        lines += [f"    - [{v['rule']}] {v['message']} {v['fix']}" for v in plan.violations]
    lines += [
        "",
        "Pronto para submeter."
        if plan.ready
        else "Não pode ser submetido até corrigir os bloqueios.",
        "Para mudar algo, edite o job.yaml e rode o estimate de novo.",
    ]
    return "\n".join(lines)
