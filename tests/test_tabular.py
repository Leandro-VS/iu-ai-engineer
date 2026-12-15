"""F8: ML clássico (XGBoost, scikit-learn, LightGBM) em dados tabulares."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_plan import FakeEnv

from iu_ai_engineer.aws.submit import multi_gpu, select_requirements
from iu_ai_engineer.catalogs import images
from iu_ai_engineer.core import tabular, tasks
from iu_ai_engineer.core.job_file import init_job, set_values, template_files
from iu_ai_engineer.core.job_spec import JobSpec, load_job_spec
from iu_ai_engineer.core.plan import Price, build_plan, render_plan, template_baseline
from iu_ai_engineer.core.sizing_report import render_sizing, size_job

CSV = "id,age,plan,usage,churn\n" + "".join(
    f"{i},{20 + i % 50},{['basic', 'pro'][i % 2]},{i % 7}.5,{['no', 'yes'][i % 3 == 0]}\n"
    for i in range(400)
)


@pytest.fixture
def role(monkeypatch):
    monkeypatch.setenv("IU_AI_ENGINEER_EXECUTION_ROLE", "arn:aws:iam::1:role/sm")
    monkeypatch.delenv("IU_AI_ENGINEER_TRACKING_BUCKET", raising=False)


def make_job(tmp_path: Path, task: str = "xgboost", target: str = "churn") -> Path:
    data = tmp_path / "churn.csv"
    data.write_text(CSV)
    init_job(
        tmp_path,
        {
            "name": "churn",
            "project": "p",
            "task": task,
            "train_data": str(data),
            "tabular.target": target,
        },
        template="tabular",
    )
    return tmp_path / "job.yaml"


def test_tabular_tasks_and_defaults():
    assert {"xgboost", "sklearn", "lightgbm"} <= set(tasks.TASKS)
    assert tasks.is_tabular("lightgbm") and not tasks.is_tabular("sft-lora")
    assert tasks.split("xgboost") == ("xgboost", None)
    assert tasks.template_for("sklearn") == "tabular"
    assert tasks.template_for("dpo-qlora") == "lora-sft"
    assert tasks.default_framework("lightgbm")[0] == "sklearn"


def test_spec_requires_target_and_fills_framework():
    base = {
        "name": "x",
        "project": "p",
        "train_data": "s3://b/t.csv",
        "instance_type": "ml.m5.xlarge",
    }
    with pytest.raises(ValueError, match="tabular"):
        JobSpec.model_validate({**base, "task": "xgboost"})
    spec = JobSpec.model_validate({**base, "task": "xgboost", "tabular": {"target": "y"}})
    assert spec.base_model is None and spec.framework.name == "xgboost"
    spec = JobSpec.model_validate({**base, "task": "lightgbm", "tabular": {"target": "y"}})
    assert spec.framework.name == "sklearn"
    with pytest.raises(ValueError, match="framework"):
        JobSpec.model_validate(
            {
                **base,
                "task": "sklearn",
                "tabular": {"target": "y"},
                "framework": {"name": "pytorch"},
            }
        )
    with pytest.raises(ValueError, match="base_model"):
        JobSpec.model_validate({**base, "task": "sft-lora"})


def test_native_images_resolve():
    xgb = images.resolve("xgboost", "3.0-5", "py3", "ml.m5.xlarge", "us-east-1")
    assert xgb.uri.endswith("/sagemaker-xgboost:3.0-5")
    gpu = images.resolve("xgboost", "3.0-5", "py3", "ml.g4dn.xlarge", "us-east-1")
    assert gpu.uri == xgb.uri  # a mesma imagem serve CPU e GPU
    sk = images.resolve("sklearn", "1.4-2", "py3", "ml.m5.xlarge", "us-east-1")
    assert sk.uri.endswith("/sagemaker-scikit-learn:1.4-2-cpu-py3")


def test_init_copies_tabular_template(tmp_path: Path):
    job = make_job(tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert set(template_files("tabular")) <= names
    assert "requirements-lightgbm.txt" in names
    spec = load_job_spec(job)
    assert spec.tabular.target == "churn" and spec.instance_type == "ml.m5.xlarge"


def test_plan_tabular_ready_without_model(tmp_path: Path, role):
    job = make_job(tmp_path)
    spec = load_job_spec(job)
    plan = build_plan(spec, FakeEnv(), cli_bucket="b", job_dir=tmp_path)
    assert plan.ready, plan.violations
    assert plan.model.source == "none"
    assert plan.image.value.endswith("/sagemaker-xgboost:3.0-5")
    assert plan.sizing and plan.sizing["fits"] and plan.sizing["dataset"]["target_found"]
    text = render_plan(plan)
    assert "não se aplica" in text and "Alvo:" in text and "RAM:" in text
    assert not any("GPU" in w for w in plan.warnings)
    assert template_baseline(spec)["task"] == "xgboost"


def test_plan_blocks_missing_target(tmp_path: Path, role):
    job = make_job(tmp_path, target="cancelou")
    plan = build_plan(load_job_spec(job), FakeEnv(), cli_bucket="b", job_dir=tmp_path)
    rules = [v["rule"] for v in plan.violations]
    assert "tabular-target-missing" in rules
    assert any("churn" in v["message"] for v in plan.violations)


def test_plan_warns_sklearn_on_gpu(tmp_path: Path, role):
    job = make_job(tmp_path, task="sklearn")
    set_values(job, [("instance_type", "ml.g5.xlarge")])
    plan = build_plan(load_job_spec(job), FakeEnv(), cli_bucket="b", job_dir=tmp_path)
    assert any("não usa GPU" in w for w in plan.warnings)


def test_submit_pieces(tmp_path: Path):
    job = make_job(tmp_path, task="lightgbm")
    spec = load_job_spec(job)
    assert not multi_gpu(spec)
    assert select_requirements(tmp_path, "lightgbm") == "requirements-lightgbm.txt"
    assert select_requirements(tmp_path, "xgboost") == "requirements.txt"


def test_stats_infers_problem_and_rows():
    stats = tabular.compute_stats(CSV, len(CSV), len(CSV) * 10, "churn")
    assert stats.target_found and stats.inferred_problem == "classification"
    assert stats.features == 4
    assert stats.estimated_rows == pytest.approx(4000, rel=0.05)
    reg = "x,y\n" + "".join(f"{i},{i * 1.5}\n" for i in range(100))
    assert tabular.compute_stats(reg, len(reg), len(reg), "y").inferred_problem == "regression"
    missing = tabular.compute_stats(CSV, len(CSV), len(CSV), "nope")
    assert missing.target_found is False and "nope" in missing.problems[0]
    semicolon = "a;b;alvo\n1;2;x\n3;4;y\n"
    assert tabular.compute_stats(semicolon, 99, 99, "alvo").target_found


class SizeEnv(FakeEnv):
    def price(self, instance_type, region):
        vcpus, _ = tabular.CPU_INSTANCES.get(instance_type, (1, 1))
        return Price(usd_per_hour=0.05 * vcpus, source="fake")


def test_size_tabular_recommends_cpu(tmp_path: Path):
    job = make_job(tmp_path)
    spec = load_job_spec(job)
    report = size_job(spec, SizeEnv(), None, "us-east-1", "custo", job_dir=tmp_path)
    assert report["kind"] == "tabular"
    assert report["recommendation"]["instance_type"] in tabular.CPU_INSTANCES
    assert all(o["fits"] for o in report["options"])
    text = render_sizing(report)
    assert "ML clássico" in text and "Recomendação" in text


def test_ram_need_blocks_small_instances():
    big = tabular.TabularStats(format="csv", total_bytes=4 * 1024**3, columns=["a", "y"])
    spec = JobSpec.model_validate(
        {
            "name": "x",
            "project": "p",
            "task": "xgboost",
            "train_data": "s3://b/t.csv",
            "instance_type": "ml.m5.xlarge",
            "tabular": {"target": "y"},
        }
    )
    small = tabular.evaluate_cpu("ml.m5.xlarge", big, spec, 0.23)
    large = tabular.evaluate_cpu("ml.r5.4xlarge", big, spec, 1.21)
    assert not small["fits"] and large["fits"]


def test_template_contract():
    text = (Path(tabular.__file__).parents[1] / "templates" / "tabular" / "train.py").read_text()
    for needle in (
        "from iu_tracking import S3RunWriter",
        "SM_CHANNEL_TRAIN",
        "SM_MODEL_DIR",
        "IU_TABULAR",
        "eval/summary.json",
        "error.json",
        "set_total_steps",
        "iu_model.json",
    ):
        assert needle in text, needle
    for mark in ("✏️", "⚠️", "🚫"):
        assert mark in text
    env = json.loads(json.dumps({"target": "y"}))
    assert env["target"] == "y"


def test_studio_labels_for_tabular():
    from iu_ai_engineer.studio import run_page
    from iu_ai_engineer.studio.store import RunRecord, model_type

    snapshot = json.dumps({"step": 40, "max_steps": 200})
    rec = RunRecord(
        run_id="r",
        experiment_id="e",
        job_name="churn-1",
        project="p",
        start_ms=None,
        end_ms=None,
        mlflow_status="RUNNING",
        tags={"iu.task": "xgboost", "iu.status": "InProgress", "iu.snapshot": snapshot},
        params={},
        metrics={},
    )
    assert run_page.step_word(rec) == "rodada"
    assert "Memória GPU" not in run_page.numbers(rec)
    assert model_type("xgboost") == "xgboost-model"
    assert model_type("sft-full") == "full-model"
    assert model_type("sft-lora") == "lora-adapter"
