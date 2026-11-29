"""Diagnóstico das credenciais usado pelo `iu-ai-engineer doctor`."""

from __future__ import annotations

import contextlib
import os
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

# Variáveis que, se definidas, têm prioridade sobre o profile da AWS CLI.
ENV_CREDENTIAL_VARS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")


def describe_credentials(profile: str | None = None, region: str | None = None) -> dict[str, Any]:
    """Mostra de onde vem a credencial, qual identidade ela representa e quando expira.

    Nunca devolve os valores das chaves.
    """
    result: dict[str, Any] = {
        "ok": False,
        "profile": profile or os.environ.get("AWS_PROFILE"),
        "env_credentials_set": [v for v in ENV_CREDENTIAL_VARS if os.environ.get(v)],
    }

    try:
        session = boto3.Session(profile_name=profile, region_name=region)
    except BotoCoreError as exc:
        result["error"] = str(exc)
        return result

    result["region"] = session.region_name
    try:
        credentials = session.get_credentials()
    except Exception as exc:  # ex.: MissingDependencyException do provider do `aws login`
        result["error"] = f"Não foi possível carregar as credenciais: {exc}"
        return result
    if credentials is None:
        result["error"] = "Nenhuma credencial encontrada (nem env vars, nem profile da AWS CLI)."
        return result

    result["source"] = credentials.method
    # Credenciais de assume-role são carregadas sob demanda: sem isso _expiry_time fica None.
    # Se falhar, o erro real aparece no STS logo abaixo.
    with contextlib.suppress(Exception):
        credentials.get_frozen_credentials()
    expiry = getattr(credentials, "_expiry_time", None)
    result["expires_at"] = expiry.isoformat() if expiry else None

    try:
        identity = session.client("sts").get_caller_identity()
    except ClientError as exc:
        result["error"] = f"Credencial encontrada, mas inválida ou expirada: {exc}"
        return result
    except Exception as exc:  # rede, proxy ou resposta inesperada (ex.: ResponseParserError)
        result["error"] = f"Não foi possível falar com o STS: {exc}"
        return result

    result.update(
        ok=True,
        account=identity["Account"],
        arn=identity["Arn"],
    )
    if not session.region_name:
        result["ok"] = False
        result["error"] = "Credencial válida, mas sem região definida (AWS_REGION ou profile)."

    # TODO(F1): checar permissões mínimas (bucket de tracking, SageMaker, ECR das DLCs)
    #           e quotas das instâncias mais usadas.
    return result
