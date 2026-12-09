"""Plano de deploy de um modelo treinado num endpoint temporário de teste (F4 · Playground).

Arquitetura (decidida no design): o modelo base sai do cache central no S3 (`models/...`) e o
adapter LoRA/QLoRA do treino (`model.tar.gz`, com o adapter e o tokenizer na raiz) entra como
**inference component adapter** em cima dele, no container LMI (vLLM). Assim o mesmo endpoint
responde como o modelo treinado (adapter) e como o modelo base (sem adapter), sem uma segunda
cópia do modelo na GPU: é isso que deixa o playground comparar lado a lado de graça.

A comparação lado a lado só existe para adapters (LoRA/QLoRA). Técnicas que geram um modelo
inteiro novo (full fine-tuning) mostram só o modelo treinado: comparar exigiria uma segunda
cópia do modelo e dobraria o custo.

Igual ao submit: o plano tem hash; o `deploy --yes` exige `--plan-hash` igual ao do plano atual.
Estado do endpoint (criando, pronto) fica fora do hash.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from iu_ai_engineer import __version__
from iu_ai_engineer.catalogs import instances
from iu_ai_engineer.catalogs.images import ImageNotFound, resolve_inference
from iu_ai_engineer.core.config import (
    DEPLOY_LMI_VERSION,
    DEPLOY_MAX_MODEL_LEN,
    ENDPOINT_TTL,
    PROJECT_TAG_KEY,
    TOOL_TAG_KEY,
)
from iu_ai_engineer.core.plan import Identity, Price

DEPLOY_PLAN_VERSION = 1
ADAPTER_TASKS = {"sft-lora", "sft-qlora"}
# Ordem aproximada de preço de hosting (mais barata primeiro). A primeira em que o modelo cabe
# é a escolhida; o preço real vem da Price List API.
CANDIDATES = (
    "ml.g6.xlarge",
    "ml.g5.xlarge",
    "ml.g6e.xlarge",
    "ml.g6.12xlarge",
    "ml.g5.12xlarge",
    "ml.g6e.12xlarge",
    "ml.p4d.24xlarge",
)
GPU_MEMORY_UTILIZATION = 0.9
OVERHEAD_GIB = 3.0  # KV cache mínimo, ativações, CUDA graphs e o adapter
LORA_RANKS = (16, 32, 64, 128, 256)
DEFAULT_LORA_R = 16  # default do template lora-sft
NAME_BUDGET = 54  # "iu-" + 54 = 57; sobra espaço para "-base" e "-ft" (limite de 63)


class DeployRun(BaseModel):
    """O que se sabe do run treinado (describe do training job + plan.json do run)."""

    job_name: str
    status: str
    failure_reason: str | None = None
    project: str | None = None
    task: str | None = None
    region: str | None = None
    bucket: str | None = None
    execution_role: str | None = None
    base_model_id: str | None = None
    base_model_commit: str | None = None
    base_model_s3: str | None = None
    base_model_bytes: int | None = None
    adapter_uri: str | None = None
    lora_r: int | None = None


class DeployPlan(BaseModel):
    plan_version: int = DEPLOY_PLAN_VERSION
    tool_version: str = __version__
    created_at: str
    ready: bool
    hash: str
    identity: Identity
    job_name: str
    project: str | None
    task: str | None
    kind: Literal["adapter", "full"]
    comparable: bool
    names: dict[str, str]
    base_model: dict[str, Any]
    adapter_uri: str | None
    image: dict[str, Any]
    instance_type: str | None
    instance_reason: str
    gpu: dict[str, Any] | None
    tensor_parallel: int
    compute: dict[str, int]
    env: dict[str, str]
    execution_role: str | None
    price: Price
    ttl: dict[str, int]
    worst_case_usd: float | None
    reaper: dict[str, Any]
    endpoint_status: str | None = None
    tags: dict[str, str]
    violations: list[dict[str, str]]
    warnings: list[str]


class DeployEnvironment(Protocol):
    def identity(self) -> Identity: ...
    def deploy_run(self, job_name: str) -> DeployRun | None: ...
    def exists(self, uri: str) -> bool: ...
    def size_of(self, uri: str) -> int | None: ...
    def hosting_price(self, instance_type: str, region: str | None) -> Price: ...
    def reaper_status(self) -> dict[str, Any]: ...
    def endpoint_status(self, name: str) -> str | None: ...


def is_adapter(task: str | None) -> bool:
    return task in ADAPTER_TASKS


def _short(job_name: str, budget: int) -> str:
    if len(job_name) <= budget:
        return job_name
    digest = hashlib.sha1(job_name.encode()).hexdigest()[:8]
    return f"{job_name[: budget - 9].rstrip('-')}-{digest}"


def resource_names(job_name: str) -> dict[str, str]:
    """Nomes dos recursos. Model e endpoint config usam o mesmo nome do endpoint, então o
    teardown e o reaper conseguem achar tudo só pelo nome do endpoint."""
    endpoint = f"iu-{_short(job_name, NAME_BUDGET)}"
    return {
        "endpoint": endpoint,
        "endpoint_config": endpoint,
        "model": endpoint,
        "base_component": f"{endpoint}-base",
        "adapter_component": f"{endpoint}-ft",
    }


def lora_rank(r: int | None) -> int:
    value = r or DEFAULT_LORA_R
    return next((rank for rank in LORA_RANKS if rank >= value), LORA_RANKS[-1])


def needed_gib(model_bytes: int) -> float:
    return model_bytes / 1024**3 + OVERHEAD_GIB


def fits(instance_type: str, model_bytes: int | None) -> tuple[bool, int, str]:
    """(cabe, grau de tensor parallel, motivo)."""
    info = instances.get(instance_type)
    if not info:
        return False, 1, f"{instance_type} não está no catálogo de instâncias com GPU"
    count = int(info["gpu_count"])
    usable = info["vram_gib"] * GPU_MEMORY_UTILIZATION
    if model_bytes is None:
        return True, count, "tamanho do modelo desconhecido"
    need = needed_gib(model_bytes)
    ok = need <= usable * count
    detail = (
        f"precisa de ~{need:.1f} GiB de VRAM, pesos em 16 bits + {OVERHEAD_GIB:.0f} GiB de "
        f"KV cache e overhead; {instance_type} tem {count} × {info['vram_gib']} GiB"
    )
    return ok, count, detail


def choose_instance(model_bytes: int | None) -> tuple[str | None, int, str]:
    for candidate in CANDIDATES:
        ok, count, detail = fits(candidate, model_bytes)
        if ok and model_bytes is None:
            return candidate, count, "tamanho do modelo desconhecido: a mais barata da lista"
        if ok:
            return candidate, count, f"a mais barata em que o modelo cabe ({detail})"
    return None, 1, "o modelo não cabe em nenhuma instância candidata"


def container_env(
    run: DeployRun, base_location: str, dtype: str, tp: int, max_model_len: int
) -> dict[str, str]:
    env = {
        "HF_MODEL_ID": base_location,
        "OPTION_ROLLING_BATCH": "vllm",
        "OPTION_DTYPE": dtype,
        "OPTION_MAX_MODEL_LEN": str(max_model_len),
        "OPTION_TENSOR_PARALLEL_DEGREE": str(tp),
        "OPTION_GPU_MEMORY_UTILIZATION": str(GPU_MEMORY_UTILIZATION),
        "OPTION_MAX_ROLLING_BATCH_SIZE": "8",
        "SERVING_FAIL_FAST": "true",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if is_adapter(run.task):
        env.update(
            OPTION_ENABLE_LORA="true",
            OPTION_MAX_LORAS="2",
            OPTION_MAX_CPU_LORAS="2",
            OPTION_MAX_LORA_RANK=str(lora_rank(run.lora_r)),
        )
    return env


def plan_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _violation(code: str, message: str, fix: str) -> dict[str, str]:
    return {"code": code, "message": message, "fix": fix}


def build_deploy_plan(
    job_name: str,
    env: DeployEnvironment,
    *,
    instance_type: str | None = None,
    lmi_version: str = DEPLOY_LMI_VERSION,
    max_model_len: int = DEPLOY_MAX_MODEL_LEN,
) -> DeployPlan:
    identity = env.identity()
    violations: list[dict[str, str]] = []
    warnings: list[str] = []
    names = resource_names(job_name)
    run = env.deploy_run(job_name) if identity.ok else None
    if not identity.ok:
        violations.append(
            _violation(
                "aws_credentials",
                f"Credenciais AWS indisponíveis: {identity.error}",
                "Faça o login na conta certa (skill aws-auth) e rode de novo.",
            )
        )
    if run is None:
        run = DeployRun(job_name=job_name, status="NotFound")
        if identity.ok:
            violations.append(
                _violation(
                    "job_not_found",
                    f"Training job {job_name} não encontrado nesta conta/região.",
                    "Confira o nome com `iu-ai-engineer status <job>` e a região do profile.",
                )
            )
    elif run.status != "Completed":
        detail = f" ({run.failure_reason})" if run.failure_reason else ""
        violations.append(
            _violation(
                "job_not_completed",
                f"O treino está em {run.status}{detail}; só dá para testar um treino concluído.",
                "Espere o job terminar (`iu-ai-engineer status <job> --watch`).",
            )
        )

    region = run.region or identity.region
    kind: Literal["adapter", "full"] = "adapter" if is_adapter(run.task) else "full"
    if run.status == "Completed" and kind == "full":
        violations.append(
            _violation(
                "task_sem_deploy",
                f"Deploy da tarefa {run.task} ainda não é suportado (só adapters LoRA/QLoRA).",
                "Registrado no TODO; por enquanto teste o modelo fora do iu-ai-engineer.",
            )
        )

    # Adapter treinado (model.tar.gz).
    if run.status == "Completed":
        if not run.adapter_uri:
            violations.append(
                _violation(
                    "no_model_artifacts",
                    "O job não registrou artefatos de modelo (ModelArtifacts vazio).",
                    "Confira os logs do treino (`iu-ai-engineer logs <job>`).",
                )
            )
        elif not env.exists(run.adapter_uri):
            violations.append(
                _violation(
                    "model_artifacts_missing",
                    f"O artefato do modelo não está mais no S3: {run.adapter_uri}",
                    "O arquivo foi apagado; treine de novo para gerar o adapter.",
                )
            )

    # Modelo base: cache central (ou URI s3:// do job.yaml); sem isso, baixa do Hub no endpoint.
    base_location = run.base_model_s3 or run.base_model_id
    base_bytes = run.base_model_bytes
    if run.base_model_s3:
        if not env.exists(run.base_model_s3):
            fix = (
                f"Refaça o cache: `iu-ai-engineer models cache {run.base_model_id} --revision "
                f"{run.base_model_commit}`"
                if run.base_model_id and run.base_model_commit
                else "Confira se o modelo base ainda está no S3."
            )
            violations.append(
                _violation(
                    "base_model_missing",
                    f"O modelo base não está mais no S3: {run.base_model_s3}",
                    fix,
                )
            )
        elif base_bytes is None:
            base_bytes = env.size_of(run.base_model_s3)
    elif run.base_model_id and run.status == "Completed":
        warnings.append(
            f"O modelo base não veio do cache central: o endpoint baixa {run.base_model_id} do "
            "Hugging Face Hub ao subir (precisa de internet e pode ser mais lento)."
        )
    elif run.status == "Completed":
        violations.append(
            _violation(
                "base_model_unknown",
                "Não deu para descobrir o modelo base do run (plan.json ausente?).",
                "Confira se o job foi submetido pelo iu-ai-engineer.",
            )
        )
    if base_bytes is None and run.status == "Completed":
        warnings.append(
            "Tamanho do modelo base desconhecido: a instância foi escolhida sem conferir a VRAM."
        )

    # Instância.
    if instance_type:
        ok, tp, detail = fits(instance_type, base_bytes)
        reason = f"escolhida pelo usuário: {detail}"
        if not ok:
            violations.append(
                _violation(
                    "instance_too_small",
                    f"O modelo não cabe em {instance_type}: {detail}",
                    "Rode sem --instance-type para o CLI escolher uma instância que caiba.",
                )
            )
    else:
        instance_type, tp, reason = choose_instance(base_bytes)
        if instance_type is None:
            violations.append(
                _violation(
                    "no_instance_fits",
                    reason,
                    "Use --instance-type com uma instância maior (ex.: ml.p4d.24xlarge).",
                )
            )
    gpu = instances.get(instance_type) if instance_type else None
    if gpu and gpu["gpu_count"] > 1 and base_bytes and tp > 1:
        reason += f"; o modelo é dividido entre {tp} GPUs (tensor parallel)"
    dtype = "bf16" if gpu and gpu.get("bf16") else "fp16"
    host_gib = gpu["host_memory_gib"] if gpu else 16
    weights_gib = (base_bytes or 0) / 1024**3
    min_memory_mb = int(1024 * min(host_gib * 0.75, max(4.0, weights_gib + 2)))
    compute = {"accelerators": tp, "min_memory_mb": min_memory_mb}

    image: dict[str, Any] = {"version": lmi_version}
    if region:
        try:
            found = resolve_inference("djl-lmi", lmi_version, region)
            image.update(uri=found.uri, tag=found.entry["tag"])
        except ImageNotFound as exc:
            violations.append(
                _violation("image_not_found", str(exc), "Use --lmi-version com uma versão listada.")
            )

    if not run.execution_role and run.status == "Completed":
        violations.append(
            _violation(
                "execution_role",
                "Execution role do treino desconhecida (o endpoint usa a mesma role).",
                "Confira o plan.json do run ou defina IU_AI_ENGINEER_EXECUTION_ROLE.",
            )
        )

    reaper = env.reaper_status() if identity.ok else {"installed": False}
    if identity.ok and not reaper.get("installed"):
        violations.append(
            _violation(
                "reaper_missing",
                "O reaper dos endpoints não está instalado nesta conta/região: sem ele, um "
                "endpoint esquecido seguiria cobrando GPU.",
                "Peça a um admin da conta para rodar `iu-ai-engineer reaper install` (uma vez "
                "por conta e região).",
            )
        )
    elif reaper.get("outdated"):
        warnings.append(
            "O reaper instalado está desatualizado; peça a um admin para rodar "
            "`iu-ai-engineer reaper install` de novo."
        )

    price = (
        env.hosting_price(instance_type, region)
        if instance_type
        else Price(usd_per_hour=None, source="indisponível")
    )
    if price.source == "fallback-aproximado":
        warnings.append("Preço aproximado: a Price List API não respondeu.")
    ttl = {"idle_seconds": ENDPOINT_TTL.idle_seconds, "max_seconds": ENDPOINT_TTL.max_seconds}
    worst = round(price.usd_per_hour * ttl["max_seconds"] / 3600, 2) if price.usd_per_hour else None
    if run.task == "sft-qlora":
        warnings.append(
            "QLoRA: o adapter foi treinado sobre o modelo base em 4 bits e é servido sobre o "
            "base em 16 bits (prática comum; as respostas podem variar um pouco)."
        )

    env_vars = container_env(run, base_location or "", dtype, tp, max_model_len)
    tags = {
        TOOL_TAG_KEY: __version__,
        PROJECT_TAG_KEY: run.project or "",
        "iu:job": job_name,
        "iu:kind": kind,
        "iu:instance-type": instance_type or "",
        "iu:ttl-idle-seconds": str(ttl["idle_seconds"]),
        "iu:ttl-max-seconds": str(ttl["max_seconds"]),
    }
    if price.usd_per_hour is not None:
        tags["iu:usd-per-hour"] = f"{price.usd_per_hour:.4f}"
    config = {
        "job_name": job_name,
        "names": names,
        "image": image.get("uri"),
        "instance_type": instance_type,
        "compute": compute,
        "env": env_vars,
        "adapter_uri": run.adapter_uri,
        "execution_role": run.execution_role,
        "ttl": ttl,
        "tags": {k: v for k, v in tags.items() if k != "iu:usd-per-hour"},
    }
    status = env.endpoint_status(names["endpoint"]) if identity.ok else None
    return DeployPlan(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        ready=not violations,
        hash=plan_hash(config),
        identity=identity,
        job_name=job_name,
        project=run.project,
        task=run.task,
        kind=kind,
        comparable=kind == "adapter",
        names=names,
        base_model={
            "model_id": run.base_model_id,
            "commit": run.base_model_commit,
            "s3_uri": run.base_model_s3,
            "bytes": base_bytes,
        },
        adapter_uri=run.adapter_uri,
        image=image,
        instance_type=instance_type,
        instance_reason=reason,
        gpu=gpu,
        tensor_parallel=tp,
        compute=compute,
        env=env_vars,
        execution_role=run.execution_role,
        price=price,
        ttl=ttl,
        worst_case_usd=worst,
        reaper=reaper,
        endpoint_status=status,
        tags=tags,
        violations=violations,
        warnings=warnings,
    )


def _hours(seconds: int) -> str:
    return f"{seconds // 3600} h" if seconds % 3600 == 0 else f"{seconds // 60} min"


def render_deploy_plan(plan: DeployPlan) -> str:
    usd = plan.price.usd_per_hour
    price = f"US$ {usd:.2f}/h ({plan.price.source})" if usd is not None else "indisponível"
    worst = f"US$ {plan.worst_case_usd:.2f}" if plan.worst_case_usd is not None else "n/d"
    base = plan.base_model.get("s3_uri") or plan.base_model.get("model_id") or "desconhecido"
    size = plan.base_model.get("bytes")
    size_text = f" ({size / 1024**3:.1f} GiB)" if size else ""
    lines = [
        f"Plano de deploy · {plan.job_name}",
        f"  Endpoint:      {plan.names['endpoint']}"
        + (f" (já existe: {plan.endpoint_status})" if plan.endpoint_status else ""),
        f"  Modelo base:   {base}{size_text}",
        f"  Adapter:       {plan.adapter_uri or '-'}",
        "  Comparação:    "
        + (
            "lado a lado com o modelo base (mesma GPU, sem custo extra)"
            if plan.comparable
            else "só o modelo treinado"
        ),
        f"  Instância:     {plan.instance_type or '-'} · {plan.instance_reason}",
        f"  Imagem:        LMI {plan.image.get('tag') or plan.image.get('version')}",
        f"  Custo:         {price} · pior caso {worst} (TTL de vida)",
        f"  TTL:           apagado após {_hours(plan.ttl['idle_seconds'])} sem uso ou "
        f"{_hours(plan.ttl['max_seconds'])} de vida (reaper na AWS)",
    ]
    if plan.warnings:
        lines.append("Avisos:")
        lines += [f"  - {w}" for w in plan.warnings]
    if plan.violations:
        lines.append("Bloqueios:")
        for v in plan.violations:
            lines.append(f"  ✗ {v['message']}")
            lines.append(f"    → {v['fix']}")
    lines.append(f"Hash do plano: {plan.hash}")
    return "\n".join(lines)
