from __future__ import annotations

import pytest

from iu_ai_engineer.core.job_spec import JobSpec
from iu_ai_engineer.core.plan import (
    Identity,
    ModelStatus,
    Price,
    Resolved,
    WarmPoolPool,
    build_plan,
    diff,
    render_plan,
)

ROLE = "arn:aws:iam::123456789012:role/sm-exec"


class FakeEnv:
    def __init__(self, **overrides):
        self.identity_value = overrides.get(
            "identity", Identity(ok=True, account="123456789012", arn="arn:x", region="us-east-1")
        )
        self.image_value = overrides.get("image", Resolved(value="img:1", source="fake"))
        self.model_value = overrides.get(
            "model",
            ModelStatus(
                source="hub",
                model_id="Qwen/Qwen2.5-0.5B-Instruct",
                revision="main",
                commit="abc123",
                cache="hit",
                s3_uri="s3://b/models/x/",
                total_bytes=1_000_000,
            ),
        )
        self.prices = overrides.get("prices", {"ml.g5.xlarge": 1.41, "ml.m5.xlarge": 0.23})
        self.last = overrides.get("last")
        self.missing = overrides.get("missing", {})
        self.pools = overrides.get("pools", [])

    def identity(self):
        return self.identity_value

    def resolve_image(self, spec, region):
        return self.image_value

    def model_status(self, spec, bucket):
        return self.model_value.model_copy()

    def price(self, instance_type, region):
        usd = self.prices.get(instance_type)
        return Price(usd_per_hour=usd, source="fake" if usd else "indisponível")

    def last_run_config(self, bucket, name):
        return self.last

    def check_data(self, uri):
        return self.missing.get(uri)

    def available_warm_pools(self):
        return self.pools


def make_spec(**overrides) -> JobSpec:
    data = {
        "name": "qwen-lora",
        "project": "demo",
        "task": "sft-lora",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "train_data": "s3://b/datasets/train.jsonl",
        "instance_type": "ml.g5.xlarge",
        "tracking_bucket": "b",
        "execution_role": ROLE,
        "hyperparameters": {"epochs": 1, "learning_rate": 0.0002},
    }
    data.update(overrides)
    return JobSpec.model_validate(data)


@pytest.fixture(autouse=True)
def _no_role_env(monkeypatch):
    monkeypatch.delenv("IU_AI_ENGINEER_EXECUTION_ROLE", raising=False)
    monkeypatch.delenv("IU_AI_ENGINEER_TRACKING_BUCKET", raising=False)


def test_ready_plan_has_resolved_config_and_cost():
    plan = build_plan(make_spec(), FakeEnv())
    assert plan.ready, plan.violations
    assert plan.image.value == "img:1"
    assert plan.execution_role.source == "job.yaml"
    assert plan.config["tags"]["project"] == "demo"
    # 4 h (default) × US$ 1,41/h
    assert plan.cost.worst_case_usd == pytest.approx(5.64)
    assert "spot" in " ".join(plan.warnings).lower()
    assert "qwen-lora" in render_plan(plan)


def test_hash_ignores_created_at_and_changes_with_config():
    env = FakeEnv()
    a = build_plan(make_spec(), env)
    b = build_plan(make_spec(), env)
    c = build_plan(make_spec(hyperparameters={"epochs": 2}), env)
    assert a.hash == b.hash
    assert a.hash != c.hash


def test_blocks_when_worst_case_exceeds_cost_limit():
    spec = make_spec(limits={"max_run_seconds": 36000, "max_cost_usd": 5, "use_spot": False})
    plan = build_plan(spec, FakeEnv())
    assert not plan.ready
    assert [v["rule"] for v in plan.violations] == ["cost-limit"]


def test_blocks_without_role_image_and_credentials():
    env = FakeEnv(
        identity=Identity(ok=False, error="sem credencial"),
        image=Resolved(value=None, source="SDK do SageMaker não instalado"),
    )
    plan = build_plan(make_spec(execution_role=None), env)
    rules = {v["rule"] for v in plan.violations}
    assert {"aws-credentials", "execution-role-required", "image-required"} <= rules


def test_role_from_env(monkeypatch):
    monkeypatch.setenv("IU_AI_ENGINEER_EXECUTION_ROLE", ROLE)
    plan = build_plan(make_spec(execution_role=None), FakeEnv())
    assert plan.execution_role.source == "IU_AI_ENGINEER_EXECUTION_ROLE"


def test_cache_miss_adds_cache_job_cost_and_large_model_uses_fastfile():
    miss = ModelStatus(source="hub", model_id="m/x", revision="main", commit="c", cache="miss")
    plan = build_plan(make_spec(), FakeEnv(model=miss))
    assert plan.cost.cache_job_worst_case_usd == pytest.approx(0.23)

    big = ModelStatus(source="hub", model_id="m/x", cache="hit", total_bytes=20 * 1024**3)
    assert build_plan(make_spec(), FakeEnv(model=big)).model.input_mode == "FastFile"


def test_diff_vs_template_and_last_run():
    spec = make_spec(
        limits={"max_run_seconds": 7200, "max_cost_usd": 10, "use_spot": False},
        hyperparameters={
            "epochs": 2,
            "learning_rate": 0.0002,
            "lora_r": 16,
            "lora_alpha": 32,
            "per_device_train_batch_size": 4,
        },
    )
    last_spec = make_spec(hyperparameters={"epochs": 3, "learning_rate": 0.0002})
    env = FakeEnv(last=("qwen-lora-20261128-120000", {"spec": last_spec.model_dump(mode="json")}))
    plan = build_plan(spec, env)

    changed = {c.key: (c.before, c.after) for c in plan.diff_vs_template}
    assert changed["limits.max_run_seconds"] == (3600, 7200)
    assert changed["hyperparameters.epochs"] == (1, 2)
    assert "execution_role" in changed  # o template não define role
    assert not {"name", "project", "base_model", "train_data", "instance_type"} & changed.keys()

    assert plan.last_run == "qwen-lora-20261128-120000"
    keys = {c.key: (c.before, c.after) for c in plan.diff_vs_last_run}
    assert keys["hyperparameters.epochs"] == (3, 2)


def test_diff_reports_added_and_removed_keys():
    changes = diff({"a": 1, "b": {"c": 2}}, {"a": 1, "b": {"d": 3}})
    assert [(c.key, c.before, c.after) for c in changes] == [
        ("b.c", 2, None),
        ("b.d", None, 3),
    ]


def test_blocks_when_dataset_is_missing():
    env = FakeEnv(missing={"s3://b/datasets/train.jsonl": "arquivo não encontrado"})
    plan = build_plan(make_spec(), env)
    assert [v["rule"] for v in plan.violations] == ["dataset-not-found"]


def test_spot_without_checkpoints_warns_and_checkpoints_default_off():
    spec = make_spec()
    assert spec.checkpoints.enabled is False
    assert spec.limits.use_spot is True  # default
    plan = build_plan(spec, FakeEnv())
    assert any("Spot sem checkpoints" in w for w in plan.warnings)
    assert "Checkpoints:   desligados" in render_plan(plan)

    on = make_spec(checkpoints={"enabled": True, "save_steps": 50})
    plan_on = build_plan(on, FakeEnv())
    assert not any("Spot sem checkpoints" in w for w in plan_on.warnings)
    assert "a cada 50 passos" in render_plan(plan_on)
    assert plan_on.hash != plan.hash


def test_warm_pool_off_by_default_and_blocks_with_spot():
    plan = build_plan(make_spec(), FakeEnv())
    assert plan.warm_pool is None
    assert "Warm pool:     desligado" in render_plan(plan)

    spot = make_spec(warm_pool={"keep_alive_minutes": 30})  # use_spot é true por padrão
    assert "warm-pool-spot" in {v["rule"] for v in build_plan(spot, FakeEnv()).violations}


def test_warm_pool_cost_and_limit():
    limits = {"max_run_seconds": 3600, "max_cost_usd": 10, "use_spot": False}
    spec = make_spec(limits=limits, warm_pool={"keep_alive_minutes": 30})
    plan = build_plan(spec, FakeEnv())
    assert plan.ready, plan.violations
    assert plan.cost.warm_pool_idle_usd == pytest.approx(0.70)  # 30 min × US$ 1,41/h
    assert "30 min após o job" in render_plan(plan)

    tight = make_spec(limits={**limits, "max_cost_usd": 2}, warm_pool={"keep_alive_minutes": 60})
    rules = [v["rule"] for v in build_plan(tight, FakeEnv()).violations]
    assert rules == ["cost-limit"]


def test_warm_pool_reuse_and_other_pools():
    limits = {"max_run_seconds": 3600, "max_cost_usd": 10, "use_spot": False}
    same = WarmPoolPool(
        job_name="qwen-lora-old",
        instance_type="ml.g5.xlarge",
        instance_count=1,
        volume_size_gb=50,
        role_arn=ROLE,
    )
    other = WarmPoolPool(
        job_name="outro-job",
        instance_type="ml.g4dn.xlarge",
        instance_count=1,
        volume_size_gb=50,
        role_arn=ROLE,
    )
    plan = build_plan(make_spec(limits=limits), FakeEnv(pools=[same, other]))
    assert plan.warm_pool.reuse_from == "qwen-lora-old"
    assert plan.warm_pool.other_available == ["outro-job"]
    assert any("seguem cobrando" in w for w in plan.warnings)
