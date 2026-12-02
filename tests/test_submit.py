from __future__ import annotations

from pathlib import Path

import pytest
from test_plan import FakeEnv
from typer.testing import CliRunner

from iu_ai_engineer.aws.submit import (
    MAX_SOURCE_BYTES,
    SubmitError,
    SubmitResult,
    build_source_dir,
    volume_size_gb,
)
from iu_ai_engineer.cli import main as cli

runner = CliRunner()


def test_source_dir_copies_code_and_tracking_but_not_job_yaml(tmp_path: Path):
    src = tmp_path / "src"
    (src / ".git").mkdir(parents=True)
    (src / "train.py").write_text("print('oi')")
    (src / "requirements.txt").write_text("peft\n")
    (src / "job.yaml").write_text("name: x")
    (src / "configs").mkdir()
    (src / "configs" / "extra.yaml").write_text("a: 1")
    out = tmp_path / "out"

    assert build_source_dir(src, "train.py", out) is True
    assert (out / "train.py").exists()
    assert (out / "configs" / "extra.yaml").exists()
    assert (out / "iu_tracking" / "writer.py").exists()
    assert not (out / "job.yaml").exists()
    assert not (out / ".git").exists()


def test_source_dir_errors(tmp_path: Path):
    with pytest.raises(SubmitError, match="entry_point"):
        build_source_dir(tmp_path, "train.py", tmp_path / "out")
    (tmp_path / "train.py").write_text("")
    (tmp_path / "pesos.bin").write_bytes(b"0" * (MAX_SOURCE_BYTES + 1))
    with pytest.raises(SubmitError, match="MiB"):
        build_source_dir(tmp_path, "train.py", tmp_path / "out2")


def test_volume_size():
    assert volume_size_gb(None) == 50
    assert volume_size_gb(20 * 1024**3) == 80


JOB_YAML = """
name: qwen-lora
project: demo
task: sft-lora
base_model: Qwen/Qwen2.5-0.5B-Instruct
train_data: s3://b/datasets/train.jsonl
instance_type: ml.g5.xlarge
tracking_bucket: b
execution_role: arn:aws:iam::123456789012:role/sm-exec
"""


@pytest.fixture
def job(tmp_path: Path, monkeypatch) -> tuple[Path, list]:
    path = tmp_path / "job.yaml"
    path.write_text(JOB_YAML)
    calls: list = []
    monkeypatch.setattr(cli, "_plan_env", lambda profile, region: FakeEnv())

    def fake_submit(spec, plan, job_dir, env):
        calls.append(plan.hash)
        return SubmitResult(
            job_name="qwen-lora-1",
            run_prefix="s3://b/runs/qwen-lora-1/",
            plan_uri="s3://b/runs/qwen-lora-1/plan.json",
        )

    monkeypatch.setattr(cli, "_submit", fake_submit)
    monkeypatch.delenv("IU_AI_ENGINEER_EXECUTION_ROLE", raising=False)
    return path, calls


def test_submit_without_yes_only_shows_plan(job):
    path, calls = job
    result = runner.invoke(cli.app, ["--json", "submit", str(path)])
    assert result.exit_code == 0, result.output
    assert '"submitted": false' in result.output
    assert calls == []


def test_submit_requires_matching_plan_hash(job):
    path, calls = job
    result = runner.invoke(cli.app, ["--json", "submit", str(path), "--yes"])
    assert result.exit_code == 1
    assert "plan_hash_mismatch" in result.output

    result = runner.invoke(cli.app, ["--json", "submit", str(path), "--yes", "--plan-hash", "x"])
    assert result.exit_code == 1
    assert calls == []


def test_submit_with_reviewed_hash(job):
    import json

    path, calls = job
    plan = json.loads(runner.invoke(cli.app, ["--json", "estimate", str(path)]).output)["plan"]
    result = runner.invoke(
        cli.app, ["--json", "submit", str(path), "--yes", "--plan-hash", plan["hash"]]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["job_name"] == "qwen-lora-1"
    assert calls == [plan["hash"]]

    # No terminal, a dica de acompanhamento já vem com o painel ao vivo.
    human = runner.invoke(cli.app, ["submit", str(path), "--yes", "--plan-hash", plan["hash"]])
    assert "Acompanhe com: iu-ai-engineer status qwen-lora-1 --watch" in human.output


def test_sdk_exposes_every_class_the_submit_uses():
    from iu_ai_engineer.aws.submit import _sdk

    assert {"Session", "ModelTrainer", "InputData", "Channel", "CheckpointConfig", "Tag"} <= set(
        _sdk()
    )
