"""Reaper dos endpoints de teste: código da Lambda e regra de TTL (F4).

Este arquivo vai sozinho no zip da Lambda (`iu-ai-engineer reaper install`), então só usa a
biblioteca padrão e o boto3 que já vem no runtime. O CLI e o studio importam daqui a mesma
regra de TTL, para mostrar ao usuário exatamente o que o reaper vai fazer.

Regra: um endpoint com a tag `iu-ai-engineer` é apagado quando passa o TTL de inatividade
(tag `iu:ttl-idle-seconds`, default 1 h sem invocações) ou o TTL de vida (tag
`iu:ttl-max-seconds`, default 8 h), o que vier primeiro. Endpoints em `Failed` são apagados na
hora. A última invocação vem da tag `iu:last-invoked` (gravada pelo CLI e pelo studio a cada
prompt) e, como reforço, da métrica `Invocations` do CloudWatch.

A ordem de remoção é: inference components (adapter e base), endpoint, endpoint config e model.
Apagar um inference component leva alguns minutos; o reaper não espera: apaga o que der e
termina o resto na próxima execução (a cada 10 min).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any

TAG_TOOL = "iu-ai-engineer"
TAG_IDLE = "iu:ttl-idle-seconds"
TAG_MAX = "iu:ttl-max-seconds"
TAG_CREATED = "iu:created-at"
TAG_LAST = "iu:last-invoked"
NAME_PREFIX = "iu-"
DEFAULT_IDLE_SECONDS = 3600
DEFAULT_MAX_SECONDS = 8 * 3600
VARIANT = "AllTraffic"


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _int(value: str | None, default: int) -> int:
    try:
        return int(value) if value else default
    except ValueError:
        return default


def ttl_status(
    tags: dict[str, str],
    created: datetime,
    now: datetime | None = None,
    last_activity: datetime | None = None,
) -> dict[str, Any]:
    """Quanto falta para o endpoint expirar e por qual regra."""
    now = now or datetime.now(UTC)
    idle = _int(tags.get(TAG_IDLE), DEFAULT_IDLE_SECONDS)
    max_age = _int(tags.get(TAG_MAX), DEFAULT_MAX_SECONDS)
    candidates = [created, parse_time(tags.get(TAG_LAST)), last_activity]
    last = max(t for t in candidates if t is not None)
    idle_left = idle - (now - last).total_seconds()
    max_left = max_age - (now - created).total_seconds()
    left = min(idle_left, max_left)
    reason = "inatividade" if idle_left <= max_left else "tempo de vida"
    return {
        "idle_seconds": idle,
        "max_seconds": max_age,
        "last_activity": last.isoformat(timespec="seconds"),
        "idle_left_seconds": round(idle_left),
        "max_left_seconds": round(max_left),
        "expires_in_seconds": max(0, round(left)),
        "expires_at": (now + timedelta(seconds=max(0.0, left))).isoformat(timespec="seconds"),
        "expired": left <= 0,
        "reason": reason,
    }


def tag_dict(tags: list[dict[str, str]]) -> dict[str, str]:
    return {t["Key"]: t["Value"] for t in tags}


def _tags(sm: Any, arn: str) -> dict[str, str]:
    out: list[dict[str, str]] = []
    token = None
    while True:
        kwargs = {"ResourceArn": arn, **({"NextToken": token} if token else {})}
        page = sm.list_tags(**kwargs)
        out += page.get("Tags", [])
        token = page.get("NextToken")
        if not token:
            return tag_dict(out)


def last_invocation(cw: Any, endpoint: str, now: datetime, window_seconds: int) -> datetime | None:
    """Último período de 5 min com invocações no CloudWatch (melhor esforço)."""
    try:
        data = cw.get_metric_statistics(
            Namespace="AWS/SageMaker",
            MetricName="Invocations",
            Dimensions=[
                {"Name": "EndpointName", "Value": endpoint},
                {"Name": "VariantName", "Value": VARIANT},
            ],
            StartTime=now - timedelta(seconds=window_seconds),
            EndTime=now,
            Period=300,
            Statistics=["Sum"],
        )
    except Exception:
        return None
    points = [p["Timestamp"] for p in data.get("Datapoints", []) if p.get("Sum", 0) > 0]
    return max(points) if points else None


def _missing(exc: Exception) -> bool:
    text = str(exc)
    return "Could not find" in text or "does not exist" in text or "ValidationException" in text


def delete_endpoint_resources(sm: Any, name: str, dry_run: bool = False) -> dict[str, Any]:
    """Um passo da remoção. Devolve o que foi apagado e o que ainda falta (`pending`)."""
    deleted: list[str] = []
    pending: list[str] = []
    components = []
    token = None
    while True:
        kwargs = {"EndpointNameEquals": name, **({"NextToken": token} if token else {})}
        try:
            page = sm.list_inference_components(**kwargs)
        except Exception as exc:
            if _missing(exc):
                break
            raise
        components += page.get("InferenceComponents", [])
        token = page.get("NextToken")
        if not token:
            break
    # Adapters antes do base (apagar o base também apaga os adapters, mas assim fica explícito).
    components.sort(key=lambda c: 0 if c["InferenceComponentName"].endswith("-ft") else 1)
    for comp in components:
        comp_name = comp["InferenceComponentName"]
        status = comp.get("InferenceComponentStatus")
        if status != "Deleting":
            if not dry_run:
                try:
                    sm.delete_inference_component(InferenceComponentName=comp_name)
                except Exception as exc:
                    if not _missing(exc):
                        raise
            deleted.append(f"inference-component/{comp_name}")
        pending.append(f"inference-component/{comp_name}")
    if components:
        return {"deleted": deleted, "pending": pending}

    try:
        endpoint = sm.describe_endpoint(EndpointName=name)
    except Exception as exc:
        if not _missing(exc):
            raise
        endpoint = None
    if endpoint is not None:
        if endpoint["EndpointStatus"] != "Deleting":
            if not dry_run:
                sm.delete_endpoint(EndpointName=name)
            deleted.append(f"endpoint/{name}")
        pending.append(f"endpoint/{name}")
        return {"deleted": deleted, "pending": pending}

    # Config e model usam o mesmo nome do endpoint (convenção do iu-ai-engineer).
    for kind, call, key in (
        ("endpoint-config", "delete_endpoint_config", "EndpointConfigName"),
        ("model", "delete_model", "ModelName"),
    ):
        try:
            if not dry_run:
                getattr(sm, call)(**{key: name})
            deleted.append(f"{kind}/{name}")
        except Exception as exc:
            if not _missing(exc):
                raise
    return {"deleted": deleted, "pending": []}


def _endpoints(sm: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    token = None
    while True:
        kwargs = {"NameContains": NAME_PREFIX, "MaxResults": 100}
        if token:
            kwargs["NextToken"] = token
        page = sm.list_endpoints(**kwargs)
        out += [e for e in page.get("Endpoints", []) if e["EndpointName"].startswith(NAME_PREFIX)]
        token = page.get("NextToken")
        if not token:
            return out


def _orphan_configs(sm: Any, live: set[str]) -> list[dict[str, Any]]:
    """Endpoint configs da ferramenta cujo endpoint já não existe (sobras de uma remoção)."""
    out: list[dict[str, Any]] = []
    token = None
    while True:
        kwargs = {"NameContains": NAME_PREFIX, "MaxResults": 100}
        if token:
            kwargs["NextToken"] = token
        page = sm.list_endpoint_configs(**kwargs)
        for cfg in page.get("EndpointConfigs", []):
            name = cfg["EndpointConfigName"]
            if name.startswith(NAME_PREFIX) and name not in live:
                out.append(cfg)
        token = page.get("NextToken")
        if not token:
            return out


def reap(sm: Any, cw: Any, now: datetime | None = None, dry_run: bool = False) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    actions: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    endpoints = _endpoints(sm)
    for ep in endpoints:
        name = ep["EndpointName"]
        try:
            tags = _tags(sm, ep["EndpointArn"])
            if TAG_TOOL not in tags:
                continue
            created = parse_time(tags.get(TAG_CREATED)) or ep["CreationTime"]
            if ep["EndpointStatus"] == "Failed":
                reason = "endpoint em Failed"
            else:
                window = _int(tags.get(TAG_IDLE), DEFAULT_IDLE_SECONDS) + 600
                status = ttl_status(tags, created, now, last_invocation(cw, name, now, window))
                if not status["expired"]:
                    left = status["expires_in_seconds"]
                    kept.append({"endpoint": name, "expires_in_seconds": left})
                    continue
                reason = f"TTL de {status['reason']}"
            step = delete_endpoint_resources(sm, name, dry_run)
            actions.append({"endpoint": name, "reason": reason, **step})
        except Exception as exc:  # um endpoint com erro não impede os outros
            errors.append({"endpoint": name, "error": str(exc)})

    live = {e["EndpointName"] for e in endpoints}
    for cfg in _orphan_configs(sm, live):
        name = cfg["EndpointConfigName"]
        try:
            tags = _tags(sm, cfg["EndpointConfigArn"])
            if TAG_TOOL not in tags or (now - cfg["CreationTime"]).total_seconds() < 1800:
                continue  # recém-criado: o deploy pode estar criando o endpoint agora
            step = delete_endpoint_resources(sm, name, dry_run)
            actions.append({"endpoint": name, "reason": "sobra sem endpoint", **step})
        except Exception as exc:
            errors.append({"endpoint": name, "error": str(exc)})
    return {
        "checked_at": now.isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "actions": actions,
        "kept": kept,
        "errors": errors,
    }


def handler(event: Any, context: Any) -> dict[str, Any]:  # pragma: no cover - roda na AWS
    import boto3

    dry_run = os.environ.get("IU_REAPER_DRY_RUN", "false").lower() == "true"
    result = reap(boto3.client("sagemaker"), boto3.client("cloudwatch"), dry_run=dry_run)
    print(json.dumps(result, default=str))
    return result
