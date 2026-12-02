"""Catálogo de instâncias de treino com GPU (VRAM, quantidade, compute capability, bf16)."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any


@lru_cache(maxsize=1)
def load_instances() -> dict[str, Any]:
    path = resources.files("iu_ai_engineer") / "catalogs" / "instances.json"
    return json.loads(path.read_text(encoding="utf-8"))


def get(instance_type: str) -> dict[str, Any] | None:
    """Dados da GPU da instância, ou None (instância sem GPU ou fora do catálogo)."""
    return load_instances()["instances"].get(instance_type)


def capability(instance_type: str) -> tuple[int, int] | None:
    info = get(instance_type)
    if not info:
        return None
    major, minor = info["compute_capability"].split(".")
    return int(major), int(minor)
