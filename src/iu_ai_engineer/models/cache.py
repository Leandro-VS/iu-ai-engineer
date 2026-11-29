"""Cache central de modelos do Hugging Face no S3.

Layout (no mesmo bucket do projeto):
    s3://<bucket>/models/huggingface/<org>/<modelo>/<commit-sha>/
        config.json, *.safetensors, tokenizer...   arquivos do modelo
        _COMPLETE                                  manifesto, gravado por último

A chave usa o commit do repositório no Hub, não só o nome: um modelo atualizado no Hub
nunca é confundido com a versão antiga do cache. Um prefixo sem `_COMPLETE` é cache miss.
Só o job de cache (execution role) escreve em `models/`; os usuários só leem.
"""

from __future__ import annotations

import json
import re
from typing import Any

from iu_ai_engineer.core.config import MODELS_PREFIX

COMPLETE_MARKER = "_COMPLETE"
HF_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Só o necessário para carregar e treinar: pula cópias em .bin, ONNX, GGUF, etc.
DEFAULT_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "*.py",
    "LICENSE*",
    "README.md",
]


def validate_model_id(model_id: str) -> str:
    if not HF_MODEL_ID_RE.match(model_id) or model_id.split("/")[1] in (".", ".."):
        raise ValueError(f"ID de modelo do Hugging Face inválido: {model_id!r} (esperado org/nome)")
    return model_id


def cache_prefix(model_id: str, commit: str) -> str:
    validate_model_id(model_id)
    if not COMMIT_SHA_RE.match(commit):
        raise ValueError(f"Commit inválido: {commit!r} (esperado sha de 40 caracteres)")
    return f"{MODELS_PREFIX}/huggingface/{model_id}/{commit}"


def s3_uri(bucket: str, prefix: str) -> str:
    return f"s3://{bucket}/{prefix.rstrip('/')}/"


def select_allow_patterns(filenames: list[str]) -> list[str]:
    """Padrões de download. Repositórios antigos sem safetensors precisam dos pesos em .bin."""
    patterns = list(DEFAULT_ALLOW_PATTERNS)
    if not any(name.endswith(".safetensors") for name in filenames):
        patterns.append("*.bin")
    return patterns


def resolve_commit(model_id: str, revision: str = "main", token: str | None = None) -> str:
    """Resolve uma revision (branch, tag ou sha) para o commit atual no Hub."""
    validate_model_id(model_id)
    if COMMIT_SHA_RE.match(revision):
        return revision
    from huggingface_hub import HfApi

    return HfApi(token=token).model_info(model_id, revision=revision).sha


def list_repo_files(model_id: str, commit: str, token: str | None = None) -> list[str]:
    from huggingface_hub import HfApi

    info = HfApi(token=token).model_info(model_id, revision=commit)
    return [s.rfilename for s in (info.siblings or [])]


def read_manifest(s3: Any, bucket: str, prefix: str) -> dict | None:
    """Devolve o manifesto se o modelo está completo no cache, ou None (cache miss)."""
    try:
        body = s3.get_object(Bucket=bucket, Key=f"{prefix}/{COMPLETE_MARKER}")["Body"].read()
    except Exception as exc:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if code in ("NoSuchKey", "404", "NotFound"):
            return None
        raise
    return json.loads(body)
