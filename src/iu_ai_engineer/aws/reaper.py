"""Instalação do reaper dos endpoints via boto3 (F4).

O reaper é uma Lambda agendada pelo EventBridge a cada 10 minutos. Ele apaga os endpoints de
teste do iu-ai-engineer que passaram do TTL (1 h sem uso ou 8 h de vida), mesmo com o laptop de
quem criou desligado. A regra fica em `reaper_lambda.py`, o único arquivo do zip da Lambda.

Quem instala: um admin da conta, uma vez por conta e região (`iu-ai-engineer reaper install`).
Cria, com as credenciais do profile:

- IAM role `iu-ai-engineer-endpoint-reaper` (assumida pela Lambda), com permissão para listar e
  apagar só recursos do SageMaker com nome `iu-*`, ler o CloudWatch e gravar logs.
- Lambda `iu-ai-engineer-endpoint-reaper` (Python 3.12).
- Regra do EventBridge `iu-ai-engineer-endpoint-reaper` (rate(10 minutes)) com a Lambda de alvo.

Quem só usa (cientista): o `deploy` confere se o reaper existe (`lambda:GetFunction` e
`events:DescribeRule`) e recusa criar endpoint sem ele.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import time
import zipfile
from collections.abc import Callable
from importlib import resources
from typing import Any

from iu_ai_engineer import __version__
from iu_ai_engineer.core.config import TOOL_TAG_KEY

NAME = "iu-ai-engineer-endpoint-reaper"
SCHEDULE = "rate(10 minutes)"
RUNTIME = "python3.12"
HANDLER = "reaper_lambda.handler"
LOG_RETENTION_DAYS = 14
TRUST = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }
    ],
}


def role_policy(account: str, region: str) -> dict[str, Any]:
    arn = f"arn:aws:sagemaker:{region}:{account}"
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "Listar",
                "Effect": "Allow",
                "Action": [
                    "sagemaker:ListEndpoints",
                    "sagemaker:ListEndpointConfigs",
                    "sagemaker:ListInferenceComponents",
                    "sagemaker:ListTags",
                    "cloudwatch:GetMetricStatistics",
                ],
                "Resource": "*",
            },
            {
                "Sid": "ApagarSoRecursosDoIuAiEngineer",
                "Effect": "Allow",
                "Action": [
                    "sagemaker:DescribeEndpoint",
                    "sagemaker:DeleteEndpoint",
                    "sagemaker:DescribeEndpointConfig",
                    "sagemaker:DeleteEndpointConfig",
                    "sagemaker:DeleteModel",
                    "sagemaker:DescribeInferenceComponent",
                    "sagemaker:DeleteInferenceComponent",
                ],
                "Resource": [
                    f"{arn}:endpoint/iu-*",
                    f"{arn}:endpoint-config/iu-*",
                    f"{arn}:model/iu-*",
                    f"{arn}:inference-component/iu-*",
                ],
            },
            {
                "Sid": "Logs",
                "Effect": "Allow",
                "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
                "Resource": f"arn:aws:logs:{region}:{account}:log-group:/aws/lambda/{NAME}*",
            },
        ],
    }


def lambda_zip() -> bytes:
    source = (resources.files("iu_ai_engineer") / "aws" / "reaper_lambda.py").read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo("reaper_lambda.py", date_time=(2026, 1, 1, 0, 0, 0))
        info.external_attr = 0o644 << 16
        zf.writestr(info, source)
    return buffer.getvalue()


def code_sha256(data: bytes) -> str:
    """Mesmo formato do CodeSha256 da Lambda (base64 do sha256)."""
    return base64.b64encode(hashlib.sha256(data).digest()).decode()


def _missing(exc: Exception) -> bool:
    code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
    return code in ("ResourceNotFoundException", "NoSuchEntity", "NoSuchEntityException")


def status(session: Any) -> dict[str, Any]:
    """Instalado? Atualizado? Usa só leitura (lambda:GetFunction, events:DescribeRule)."""
    out: dict[str, Any] = {"installed": False, "name": NAME, "region": session.region_name}
    try:
        fn = session.client("lambda").get_function(FunctionName=NAME)
    except Exception as exc:
        out["missing"] = ["lambda"]
        if not _missing(exc):
            out["error"] = f"lambda:GetFunction: {exc}"
        return out
    config = fn["Configuration"]
    out["version"] = (fn.get("Tags") or {}).get(TOOL_TAG_KEY)
    out["outdated"] = config.get("CodeSha256") != code_sha256(lambda_zip())
    try:
        rule = session.client("events").describe_rule(Name=NAME)
    except Exception as exc:
        out["missing"] = ["schedule"]
        if not _missing(exc):
            out["error"] = f"events:DescribeRule: {exc}"
        return out
    out["schedule"] = rule.get("ScheduleExpression")
    out["state"] = rule.get("State")
    out["installed"] = rule.get("State") == "ENABLED"
    return out


def install(session: Any, log: Callable[[str], None] = print) -> dict[str, Any]:
    account = session.client("sts").get_caller_identity()["Account"]
    region = session.region_name
    iam = session.client("iam")
    lam = session.client("lambda")
    events = session.client("events")
    tags = {TOOL_TAG_KEY: __version__, "project": "iu-ai-engineer"}

    log("Criando a role da Lambda")
    try:
        role_arn = iam.get_role(RoleName=NAME)["Role"]["Arn"]
        iam.update_assume_role_policy(RoleName=NAME, PolicyDocument=json.dumps(TRUST))
    except Exception as exc:
        if not _missing(exc):
            raise
        role_arn = iam.create_role(
            RoleName=NAME,
            AssumeRolePolicyDocument=json.dumps(TRUST),
            Description="Reaper dos endpoints de teste do iu-ai-engineer",
            Tags=[{"Key": k, "Value": v} for k, v in tags.items()],
        )["Role"]["Arn"]
    iam.put_role_policy(
        RoleName=NAME,
        PolicyName=NAME,
        PolicyDocument=json.dumps(role_policy(account, region)),
    )

    log("Publicando o código da Lambda")
    code = lambda_zip()
    try:
        lam.get_function(FunctionName=NAME)
        lam.update_function_code(FunctionName=NAME, ZipFile=code)
        _wait_lambda(lam)
        lam.update_function_configuration(FunctionName=NAME, Role=role_arn, Timeout=300)
        fn_arn = lam.get_function(FunctionName=NAME)["Configuration"]["FunctionArn"]
        lam.tag_resource(Resource=fn_arn, Tags=tags)
    except Exception as exc:
        if not _missing(exc):
            raise
        fn_arn = _create_function(lam, role_arn, code, tags)
    _wait_lambda(lam)
    # Grupo de logs com retenção; se já existe ou falta permissão, a Lambda cria o grupo sozinha.
    with contextlib.suppress(Exception):
        session.client("logs").create_log_group(logGroupName=f"/aws/lambda/{NAME}", tags=tags)
    with contextlib.suppress(Exception):
        session.client("logs").put_retention_policy(
            logGroupName=f"/aws/lambda/{NAME}", retentionInDays=LOG_RETENTION_DAYS
        )

    log("Agendando a execução a cada 10 minutos")
    rule_arn = events.put_rule(
        Name=NAME,
        ScheduleExpression=SCHEDULE,
        State="ENABLED",
        Description="Apaga endpoints de teste do iu-ai-engineer que passaram do TTL",
        Tags=[{"Key": k, "Value": v} for k, v in tags.items()],
    )["RuleArn"]
    events.put_targets(Rule=NAME, Targets=[{"Id": "reaper", "Arn": fn_arn}])
    try:
        lam.add_permission(
            FunctionName=NAME,
            StatementId="eventbridge-schedule",
            Action="lambda:InvokeFunction",
            Principal="events.amazonaws.com",
            SourceArn=rule_arn,
        )
    except Exception as exc:
        if "ResourceConflict" not in str(exc):
            raise
    return {"installed": True, "function_arn": fn_arn, "rule_arn": rule_arn, "role_arn": role_arn}


def _create_function(lam: Any, role_arn: str, code: bytes, tags: dict[str, str]) -> str:
    # A role recém-criada leva alguns segundos para poder ser assumida pela Lambda.
    for attempt in range(12):
        try:
            return lam.create_function(
                FunctionName=NAME,
                Runtime=RUNTIME,
                Role=role_arn,
                Handler=HANDLER,
                Code={"ZipFile": code},
                Timeout=300,
                MemorySize=256,
                Description="Apaga endpoints de teste do iu-ai-engineer que passaram do TTL",
                Environment={"Variables": {"IU_REAPER_DRY_RUN": "false"}},
                Tags=tags,
            )["FunctionArn"]
        except Exception as exc:
            if "cannot be assumed" not in str(exc) or attempt == 11:
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


def _wait_lambda(lam: Any) -> None:
    try:
        lam.get_waiter("function_updated_v2").wait(FunctionName=NAME)
    except Exception:
        time.sleep(3)


def uninstall(session: Any) -> dict[str, Any]:
    removed = []
    events = session.client("events")
    try:
        events.remove_targets(Rule=NAME, Ids=["reaper"])
        events.delete_rule(Name=NAME)
        removed.append("schedule")
    except Exception as exc:
        if not _missing(exc):
            raise
    try:
        session.client("lambda").delete_function(FunctionName=NAME)
        removed.append("lambda")
    except Exception as exc:
        if not _missing(exc):
            raise
    iam = session.client("iam")
    try:
        iam.delete_role_policy(RoleName=NAME, PolicyName=NAME)
        iam.delete_role(RoleName=NAME)
        removed.append("role")
    except Exception as exc:
        if not _missing(exc):
            raise
    return {"installed": False, "removed": removed}


def run_local(session: Any, dry_run: bool = True) -> dict[str, Any]:
    """Executa a mesma regra da Lambda com as credenciais do profile (bom para conferir)."""
    from iu_ai_engineer.aws import reaper_lambda

    return reaper_lambda.reap(
        session.client("sagemaker"), session.client("cloudwatch"), dry_run=dry_run
    )
