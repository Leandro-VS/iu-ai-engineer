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
from iu_ai_engineer.core.config import (
    CACHE_JOB_INSTANCE_TYPE,
    CACHE_JOB_MAX_RUN_SECONDS,
    EXECUTION_ROLE_ENV,
    FASTFILE_THRESHOLD_BYTES,
    RUNS_PREFIX,
)
from iu_ai_engineer.core.job_spec import JobSpec
from iu_ai_engineer.core.policies import Violation, resolve_tracking_bucket, validate_job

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
    source: Literal["hub", "s3"]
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


class PlanEnvironment(Protocol):
    def identity(self) -> Identity: ...

    def resolve_image(self, spec: JobSpec, region: str | None) -> Resolved: ...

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

    values = template_values()
    current = spec.model_dump(mode="json")
    for field in INIT_FIELDS:
        values[field] = current[field]
    return JobSpec.model_validate(values).model_dump(mode="json")


BASE_VOLUME_GB = 50


def volume_size_gb(total_bytes: int | None) -> int:
    """Disco do job: folga para o modelo (cópia, cache e saída) além do mínimo de 50 GB."""
    if not total_bytes:
        return BASE_VOLUME_GB
    return max(BASE_VOLUME_GB, math.ceil(total_bytes * 3 / 1024**3) + 20)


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


def build_plan(spec: JobSpec, env: PlanEnvironment, *, cli_bucket: str | None = None) -> Plan:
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

    if spec.image_uri:
        image = Resolved(value=spec.image_uri, source="job.yaml")
    else:
        image = env.resolve_image(spec, identity.region)
    if image.value is None:
        violations.append(
            Violation(
                rule="image-required",
                message=f"Não foi possível resolver a imagem DLC ({image.source}).",
                fix="Defina image_uri no job.yaml ou confira framework.version e py_version.",
            )
        )

    for label, uri in (("train_data", spec.train_data), ("validation_data", spec.validation_data)):
        problem = env.check_data(uri) if uri and identity.ok else None
        if problem:
            violations.append(
                Violation(
                    rule="dataset-not-found",
                    message=f"{label} ({uri}): {problem}",
                    fix="Confira a URI no job.yaml e se o arquivo foi enviado para o bucket.",
                )
            )

    model = env.model_status(spec, bucket)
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

    volume = volume_size_gb(model.total_bytes)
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
        "model": {
            "commit": model.commit,
            "s3_uri": model.s3_uri,
            "cache": model.cache,
            "input_mode": model.input_mode,
        },
        "volume_size_gb": volume,
        "tags": tags,
    }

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
        f"  Instância:     {spec['instance_type']} × {spec['instance_count']}"
        f"{'  (spot)' if limits['use_spot'] else ''}",
    ]
    if model.source == "s3":
        lines.append(f"  Modelo:        {model.s3_uri}")
    else:
        commit = (model.commit or "?")[:12]
        lines.append(f"  Modelo:        {model.model_id}@{model.revision} ({commit})")
    lines.append(f"  Cache/entrada: {model.cache}, {model.input_mode}")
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
