"""F7: full fine-tuning (várias GPUs com FSDP; LoRA/QLoRA com DDP)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_plan import FakeEnv
from test_sizing import LLAMA_8B
from test_template_qlora import TEMPLATE

from iu_ai_engineer.aws.submit import multi_gpu
from iu_ai_engineer.catalogs import instances
from iu_ai_engineer.core import tasks
from iu_ai_engineer.core.job_file import init_job, set_values
from iu_ai_engineer.core.job_spec import load_job_spec
from iu_ai_engineer.core.plan import build_plan, volume_size_gb
from iu_ai_engineer.core.sizing import (
    GIB,
    TrainSetup,
    estimate_memory,
    evaluate,
    shape_from_config,
    train_seconds,
    variants,
)


def test_full_tasks():
    assert "sft-full" in tasks.TASKS and "dpo-full" in tasks.TASKS
    assert tasks.is_full("orpo-full") and not tasks.is_full("orpo-lora")
    assert tasks.with_adapter("sft-full", "lora") == "sft-lora"


def test_full_memory_is_sharded_across_gpus():
    shape = shape_from_config(LLAMA_8B)
    setup = TrainSetup(task="sft-full", batch=1, seq_len=512, gradient_checkpointing=True)
    one = estimate_memory(shape, setup, True, gpus=1)
    eight = estimate_memory(shape, setup, True, gpus=8)
    assert one.weights + one.adapter_and_optimizer == pytest.approx(shape.params * 16)
    assert eight.weights == pytest.approx(one.weights / 8)
    assert eight.activations == one.activations  # ativações são por GPU
    assert one.weights_on_host == pytest.approx(shape.params * 2)
    dpo = estimate_memory(shape, TrainSetup(task="dpo-full", batch=1, seq_len=512), True, gpus=8)
    assert dpo.weights == pytest.approx(2 * eight.weights)  # + modelo de referência


def test_full_8b_fits_on_p4d_not_on_one_gpu():
    shape = shape_from_config(LLAMA_8B)
    setup = TrainSetup(task="sft-full", batch=1, seq_len=1024, gradient_checkpointing=True)
    p4d = evaluate(
        "ml.p4d.24xlarge", instances.get("ml.p4d.24xlarge"), shape, setup, 1e6, 37.7, None
    )
    g5 = evaluate("ml.g5.2xlarge", instances.get("ml.g5.2xlarge"), shape, setup, 1e6, 1.5, None)
    assert p4d.fits and not g5.fits
    assert any("FSDP" in n for n in p4d.notes)
    t4 = evaluate("ml.g4dn.12xlarge", instances.get("ml.g4dn.12xlarge"), shape, setup, 1e6, 4, None)
    assert not t4.fits and any("bf16" in n for n in t4.notes)


def test_multi_gpu_divides_time():
    shape = shape_from_config(LLAMA_8B)
    setup = TrainSetup(task="sft-lora", batch=2, seq_len=512)
    one = train_seconds(shape, setup, 1e6, instances.get("ml.g5.2xlarge"))
    four = train_seconds(shape, setup, 1e6, instances.get("ml.g5.12xlarge"))
    assert four == pytest.approx(one / (4 * 0.9))
    full = train_seconds(
        shape,
        TrainSetup(task="sft-full", batch=2, seq_len=512),
        1e6,
        instances.get("ml.g5.2xlarge"),
    )
    assert full == pytest.approx(one * 1.5)  # 6N × 4N FLOPs por token


def test_full_variants_suggest_lora():
    labels = [
        label for label, _ in variants(TrainSetup(task="dpo-full", batch=2, seq_len=512), None)
    ]
    assert any(label.startswith("task: dpo-lora") for label in labels)
    assert not any("qlora" in label for label in labels)


def test_volume_grows_with_full_checkpoints():
    eight_b = 16 * GIB
    assert volume_size_gb(eight_b) == 68
    assert volume_size_gb(eight_b, full=True) == 68
    assert volume_size_gb(eight_b, full=True, checkpoints_kept=2) == 68 + 16 * 7 * 3


@pytest.fixture
def role(monkeypatch):
    monkeypatch.setenv("IU_AI_ENGINEER_EXECUTION_ROLE", "arn:aws:iam::1:role/sm")


def test_plan_full_on_multi_gpu_and_t4(tmp_path: Path, role):
    init_job(
        tmp_path,
        {
            "name": "job-x",
            "project": "p",
            "task": "sft-full",
            "instance_type": "ml.g5.12xlarge",
            "train_data": "s3://b/d.jsonl",
        },
    )
    spec = load_job_spec(tmp_path / "job.yaml")
    assert multi_gpu(spec)
    plan = build_plan(spec, FakeEnv(), cli_bucket="b", job_dir=tmp_path)
    assert plan.ready, plan.violations
    assert any("modelo inteiro" in w for w in plan.warnings)
    assert any("torchrun" in w and "FSDP" in w for w in plan.warnings)
    set_values(tmp_path / "job.yaml", [("instance_type", "ml.g4dn.xlarge")])
    spec = load_job_spec(tmp_path / "job.yaml")
    assert not multi_gpu(spec)
    plan = build_plan(spec, FakeEnv(), cli_bucket="b", job_dir=tmp_path)
    assert "full-needs-bf16" in [v["rule"] for v in plan.violations]


def test_plan_lora_on_multi_gpu_uses_ddp(tmp_path: Path, role):
    init_job(
        tmp_path,
        {
            "name": "job-x",
            "project": "p",
            "instance_type": "ml.g6.12xlarge",
            "train_data": "s3://b/d.jsonl",
        },
    )
    plan = build_plan(
        load_job_spec(tmp_path / "job.yaml"), FakeEnv(), cli_bucket="b", job_dir=tmp_path
    )
    assert any("DDP" in w for w in plan.warnings)


def test_template_is_rank_aware_and_saves_full_model():
    text = (TEMPLATE / "train.py").read_text()
    assert "NullWriter()" in text and "MAIN = RANK == 0" in text
    assert "trainer.save_model(str(MODEL_DIR))" in text
    assert '"fsdp": "full_shard auto_wrap"' in text
    assert 'device_map={"": LOCAL_RANK}' in text
