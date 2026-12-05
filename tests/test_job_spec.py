from pathlib import Path

import pytest
from pydantic import ValidationError

from iu_ai_engineer import __version__
from iu_ai_engineer.core.config import JOB_LIMIT_DEFAULTS
from iu_ai_engineer.core.job_spec import JobSpec, load_job_spec
from iu_ai_engineer.core.policies import validate_job

EXAMPLE = Path(__file__).parents[1] / "src/iu_ai_engineer/templates/lora-sft/job.yaml"


def _spec(**overrides):
    base = {
        "name": "teste-lora",
        "project": "demo",
        "task": "sft-lora",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "train_data": "s3://bucket/train.jsonl",
        "instance_type": "ml.g5.xlarge",
    }
    base.update(overrides)
    return JobSpec.model_validate(base)


def test_example_job_is_valid():
    spec = load_job_spec(EXAMPLE)
    assert spec.task == "sft-lora"
    assert validate_job(spec, cli_bucket="meu-bucket") == []


def test_defaults_and_tags():
    spec = _spec()
    assert spec.limits.max_run_seconds == JOB_LIMIT_DEFAULTS.max_run_seconds
    assert spec.tags() == {"iu-ai-engineer": __version__, "project": "demo"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("train_data", "https://exemplo.com/train.jsonl"),  # local é aceito; outra URI não
        ("instance_type", "g5.xlarge"),
        ("name", "nome com espaço"),
        ("task", "dpo"),
    ],
)
def test_invalid_fields(field, value):
    with pytest.raises(ValidationError):
        _spec(**{field: value})


def test_policy_requires_bucket(monkeypatch):
    monkeypatch.delenv("IU_AI_ENGINEER_TRACKING_BUCKET", raising=False)
    rules = {v.rule for v in validate_job(_spec())}
    assert "tracking-bucket-required" in rules


def test_policy_single_instance():
    rules = {v.rule for v in validate_job(_spec(instance_count=2), cli_bucket="b")}
    assert "single-instance-v1" in rules


def test_base_model_hub_or_s3():
    assert not _spec().model_from_s3
    spec = _spec(base_model="s3://bucket/models/meu-modelo/")
    assert spec.model_from_s3
    with pytest.raises(ValidationError):
        _spec(base_model="modelo-sem-org")
