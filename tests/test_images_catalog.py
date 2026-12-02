from __future__ import annotations

import json
from datetime import date

import pytest
from typer.testing import CliRunner

from iu_ai_engineer.catalogs import images
from iu_ai_engineer.cli import main as cli


def test_catalog_is_generated_and_has_supported_gpu_image():
    catalog = images.load_catalog()
    assert catalog["generated_at"] and catalog["images"]
    newest = images.latest("pytorch", "gpu")
    assert newest["eop"] and newest["cuda"]


def test_resolve_by_instance_family_and_region():
    gpu = images.resolve("pytorch", "2.10.0", "py313", "ml.g5.xlarge", "us-east-1")
    assert gpu.uri.endswith("pytorch-training:2.10.0-gpu-py313")
    cpu = images.resolve("pytorch", "2.10.0", "py313", "ml.m5.xlarge", "sa-east-1")
    assert ".sa-east-1.amazonaws.com/" in cpu.uri and cpu.uri.endswith("2.10.0-cpu-py313")
    with pytest.raises(images.ImageNotFound, match="Disponíveis"):
        images.resolve("pytorch", "2.10.0", "py311", "ml.g5.xlarge", "us-east-1")


def test_support_states():
    image = images.resolve("pytorch", "2.10.0", "py313", "ml.g5.xlarge", "us-east-1")
    assert image.support(date(2026, 12, 1))[0] == "ok"
    assert image.support(date(2027, 1, 1))[0] == "ending"
    assert image.support(date(2027, 2, 1))[0] == "ended"


def test_find_by_uri_accepts_short_and_full_tags():
    base = "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:"
    assert images.find_by_uri(base + "2.10.0-gpu-py313")
    assert images.find_by_uri(base + "2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker")
    assert images.find_by_uri(base + "inventada") is None
    assert (
        images.find_by_uri(
            "999999999999.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.10.0-gpu-py313"
        )
        is None
    )


def test_images_cli():
    runner = CliRunner()
    out = runner.invoke(cli.app, ["--json", "images", "resolve", "ml.g4dn.xlarge"]).output
    data = json.loads(out)
    assert data["ok"] and data["uri"].endswith("2.10.0-gpu-py313")
    listed = json.loads(runner.invoke(cli.app, ["--json", "images", "list", "--all"]).output)
    assert any(i["version"] == "2.8.0" for i in listed["images"])
