from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from iu_ai_engineer.cli import main as cli
from iu_ai_engineer.core.job_file import (
    JobFileError,
    init_job,
    parse_value,
    set_values,
)
from iu_ai_engineer.core.job_spec import load_job_spec

runner = CliRunner()


def test_parse_value():
    assert parse_value("1e-4") == 0.0001
    assert parse_value("false") is False
    assert parse_value("16") == 16
    assert parse_value("null") is None
    assert parse_value("ml.g5.xlarge") == "ml.g5.xlarge"
    assert parse_value("s3://b/x.jsonl") == "s3://b/x.jsonl"
    assert parse_value("2.8.0") == "2.8.0"


def test_init_creates_files_and_fills_values(tmp_path: Path):
    files = init_job(
        tmp_path, {"name": "meu-job", "project": "demo", "train_data": "s3://b/d/train.jsonl"}
    )
    assert sorted(p.name for p in files) == [
        "job.yaml",
        "requirements-qlora.txt",
        "requirements.txt",
        "train.py",
    ]
    text = (tmp_path / "job.yaml").read_text()
    assert "# ID do Hub ou URI s3://" in text  # comentários preservados
    spec = load_job_spec(tmp_path / "job.yaml")
    assert spec.name == "meu-job" and spec.train_data == "s3://b/d/train.jsonl"

    with pytest.raises(JobFileError, match="--force"):
        init_job(tmp_path, {"name": "outro"})
    init_job(tmp_path, {"name": "outro"}, force=True)
    assert load_job_spec(tmp_path / "job.yaml").name == "outro"


def test_set_validates_and_preserves_comments(tmp_path: Path):
    init_job(tmp_path, {"name": "meu-job"})
    job = tmp_path / "job.yaml"
    changes = set_values(
        job,
        [
            ("hyperparameters.learning_rate", 1e-4),
            ("limits.use_spot", True),
            ("checkpoints.enabled", True),
        ],
    )
    assert ("hyperparameters.learning_rate", 0.0002, 0.0001) in changes
    spec = load_job_spec(job)
    assert spec.hyperparameters["learning_rate"] == 0.0001
    assert spec.limits.use_spot and spec.checkpoints.enabled
    assert "# desligados por padrão" in job.read_text()

    before = job.read_text()
    with pytest.raises(JobFileError, match="instance_type"):
        set_values(job, [("instance_type", "g5.xlarge")])
    with pytest.raises(JobFileError, match="campo_inexistente"):
        set_values(job, [("campo_inexistente", 1)])
    assert job.read_text() == before  # nada gravado quando inválido

    assert set_values(job, [("execution_role", "arn:aws:iam::1:role/x")], dry_run=True)
    assert "execution_role" not in load_job_spec(job).model_dump(exclude_none=True)


def test_init_and_set_cli(tmp_path: Path):
    result = runner.invoke(
        cli.app,
        [
            "--json",
            "init",
            str(tmp_path),
            "--name",
            "Meu Job!",
            "--train-data",
            "s3://b/d/train.jsonl",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["values"]["name"] == "meu-job" and data["values"]["project"] == "meu-job"
    assert data["warnings"] == []

    job = tmp_path / "job.yaml"
    result = runner.invoke(
        cli.app, ["--json", "set", "hyperparameters.epochs=3", "--job", str(job)]
    )
    assert json.loads(result.output)["changes"] == [
        {"key": "hyperparameters.epochs", "before": 1, "after": 3}
    ]
    result = runner.invoke(cli.app, ["set", "limits.max_cost_usd=-1", "--job", str(job)])
    assert result.exit_code == 1 and "inválido" in result.output
