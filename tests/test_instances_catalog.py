from __future__ import annotations

import json
from importlib import resources

from iu_ai_engineer.catalogs import instances


def test_instances_match_sagemaker_sdk_gpu_info():
    """Confere quantidade e memória de GPU contra o arquivo do próprio SDK, onde ele cobre."""
    path = resources.files("sagemaker.core") / "image_uri_config" / "instance_gpu_info.json"
    sdk = json.loads(path.read_text())["us-east-1"]
    checked = 0
    for name, info in instances.load_instances()["instances"].items():
        if name in sdk:
            assert sdk[name]["Count"] == info["gpu_count"], name
            per_gpu_gib = sdk[name]["TotalGpuMemoryInMiB"] / sdk[name]["Count"] / 1024
            # O SDK registra a memória utilizável (ex.: A10G ~22,4 GiB de 24 nominais).
            assert abs(per_gpu_gib - info["vram_gib"]) <= 2, name
            checked += 1
    assert checked >= 15


def test_capability_and_bf16():
    assert instances.capability("ml.g4dn.xlarge") == (7, 5)
    assert instances.get("ml.g5.xlarge")["bf16"] is True
    assert instances.get("ml.m5.xlarge") is None
