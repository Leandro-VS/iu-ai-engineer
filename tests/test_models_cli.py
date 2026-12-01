from __future__ import annotations

import io
import json

import pytest
from test_plan import FakeEnv
from typer.testing import CliRunner

from iu_ai_engineer.cli import main as cli
from iu_ai_engineer.models import cache

# Commit do Hugging Face Hub (não é segredo).
SHA = "7ae557604adf67be50417f59c2c2f167def9a775"  # pragma: allowlist secret
ROLE = "arn:aws:iam::123456789012:role/sm-exec"
FILES = [
    ("config.json", 700),
    ("model.safetensors", 988_000_000),
    ("onnx/model.onnx", 2_000_000_000),
    ("tokenizer.json", 7_000_000),
]
runner = CliRunner()


def test_matched_files_follow_allow_patterns():
    patterns = cache.select_allow_patterns([n for n, _ in FILES])
    names = [n for n, _ in cache.matched_files(FILES, patterns)]
    assert names == ["config.json", "model.safetensors", "tokenizer.json"]


class FakeS3:
    def __init__(self, objects):
        self.objects = objects

    def get_paginator(self, name):
        s3 = self

        class P:
            def paginate(self, Bucket, Prefix):  # noqa: N803
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                yield {"Contents": [{"Key": k} for k in keys]}

        return P()

    def get_object(self, Bucket, Key):  # noqa: N803
        return {"Body": io.BytesIO(self.objects[Key].encode())}


def test_list_cached_reads_manifests_only_for_complete_prefixes():
    base = f"models/huggingface/Qwen/Qwen2.5-0.5B-Instruct/{SHA}"
    s3 = FakeS3(
        {
            f"{base}/config.json": "{}",
            f"{base}/_COMPLETE": json.dumps(
                {
                    "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                    "commit": SHA,
                    "total_bytes": 10,
                    "files": [{"name": "a"}],
                    "cached_at": "2026-11-28T00:00:00Z",
                }
            ),
            "models/huggingface/org/incompleto/" + "a" * 40 + "/config.json": "{}",
        }
    )
    entries = cache.list_cached(s3, "b")
    assert len(entries) == 1
    assert entries[0]["commit"] == SHA and entries[0]["files"] == 1
    assert entries[0]["s3_uri"] == f"s3://b/{base}/"


@pytest.fixture
def fakes(monkeypatch):
    calls: list = []
    monkeypatch.setattr(cli, "_plan_env", lambda profile, region: FakeEnv())
    monkeypatch.setattr(cli, "_hub_files", lambda model_id, revision: (SHA, FILES))
    monkeypatch.setattr(cli, "_run_cache", lambda **kw: calls.append(kw) or "iu-model-cache-1")
    monkeypatch.delenv("IU_AI_ENGINEER_EXECUTION_ROLE", raising=False)
    return calls


def test_models_cache_skips_when_already_cached(fakes, monkeypatch):
    monkeypatch.setattr(cli, "_read_manifest", lambda env, bucket, prefix: {"commit": SHA})
    result = runner.invoke(
        cli.app, ["--json", "models", "cache", "Qwen/Qwen2.5-0.5B-Instruct", "--bucket", "b"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["already_cached"] is True
    assert fakes == []


def test_models_cache_shows_plan_then_runs_with_yes(fakes, monkeypatch):
    monkeypatch.setattr(cli, "_read_manifest", lambda env, bucket, prefix: None)
    args = [
        "--json",
        "models",
        "cache",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "--bucket",
        "b",
        "--role",
        ROLE,
        "--instance-type",
        "ml.g5.xlarge",
    ]
    plan = json.loads(runner.invoke(cli.app, args).output)
    assert plan["submitted"] is False
    assert plan["plan"]["files"] == 3
    assert plan["plan"]["worst_case_usd"] == 1.41  # 1 h × US$ 1,41/h
    assert fakes == []

    result = runner.invoke(cli.app, [*args, "--yes"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["job_name"] == "iu-model-cache-1"
    assert fakes[0]["commit"] == SHA and fakes[0]["instance_type"] == "ml.g5.xlarge"
    assert fakes[0]["tags"]["project"] == "model-cache"


def test_models_cache_requires_role_on_miss(fakes, monkeypatch):
    monkeypatch.setattr(cli, "_read_manifest", lambda env, bucket, prefix: None)
    result = runner.invoke(
        cli.app, ["--json", "models", "cache", "Qwen/Qwen2.5-0.5B-Instruct", "--bucket", "b"]
    )
    assert result.exit_code == 1
    assert json.loads(result.output)["error"] == "execution_role_required"


def test_models_list(monkeypatch):
    monkeypatch.setattr(cli, "_plan_env", lambda profile, region: FakeEnv())
    monkeypatch.setattr(
        cli,
        "_list_cached",
        lambda env, bucket: [
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "commit": SHA,
                "total_bytes": 988_000_000,
                "cached_at": "2026-11-28T00:00:00Z",
            }
        ],
    )
    out = runner.invoke(cli.app, ["models", "list", "--bucket", "b"]).output
    assert "Qwen/Qwen2.5-0.5B-Instruct" in out and SHA[:12] in out and "0.92 GiB" in out
