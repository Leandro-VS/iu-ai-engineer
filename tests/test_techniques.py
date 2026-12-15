"""F6: técnicas (DPO, ORPO, KTO, CPT, custom): schema, formato do dataset, memória e template."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_sizing import LLAMA_8B
from test_template_qlora import TEMPLATE

from iu_ai_engineer.aws.submit import select_requirements
from iu_ai_engineer.catalogs import instances
from iu_ai_engineer.core import tasks
from iu_ai_engineer.core.dataset_stats import compute_stats, parse_rows, row_problem
from iu_ai_engineer.core.job_file import init_job
from iu_ai_engineer.core.job_spec import load_job_spec
from iu_ai_engineer.core.sizing import (
    TrainSetup,
    estimate_memory,
    shape_from_config,
    train_seconds,
    variants,
)


def jsonl(rows: list[dict]) -> str:
    return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"


# ---- tarefas --------------------------------------------------------------------------------


def test_task_names_and_helpers():
    assert "dpo-qlora" in tasks.TASKS and "custom" in tasks.TASKS
    assert tasks.split("orpo-lora") == ("orpo", "lora")
    assert tasks.split("custom") == ("custom", None)
    assert tasks.is_qlora("kto-qlora") and not tasks.is_qlora("kto-lora")
    assert tasks.with_adapter("dpo-lora", "qlora") == "dpo-qlora"
    assert tasks.with_adapter("custom", "qlora") == "custom"
    assert tasks.technique("custom").name == "sft"  # aproximação para o script próprio
    assert tasks.dataset_format("dpo-lora") == "prompt, chosen, rejected"
    assert tasks.dataset_format("sft-lora") == "prompt, completion (ou messages)"


@pytest.mark.parametrize("task", ["dpo-lora", "orpo-qlora", "kto-lora", "cpt-qlora", "custom"])
def test_init_accepts_new_tasks(tmp_path: Path, task: str):
    init_job(tmp_path, {"name": "job-x", "project": "p", "task": task})
    assert load_job_spec(tmp_path / "job.yaml").task == task


def test_select_requirements_for_qlora_variants(tmp_path: Path):
    init_job(tmp_path, {"name": "job-x", "project": "p"})
    assert select_requirements(tmp_path, "dpo-qlora") == "requirements-qlora.txt"
    assert select_requirements(tmp_path, "dpo-lora") == "requirements.txt"
    assert "trl" in (tmp_path / "requirements.txt").read_text()


# ---- formato do dataset ---------------------------------------------------------------------


def test_row_problem_per_technique():
    assert row_problem({"prompt": "a", "chosen": "b", "rejected": "c"}, "dpo-lora") is None
    assert "prompt, chosen, rejected" in row_problem({"prompt": "a", "completion": "b"}, "dpo-lora")
    assert row_problem({"messages": [{"role": "user", "content": "x"}]}, "sft-lora") is None
    assert row_problem({"prompt": "a", "completion": "b", "label": True}, "kto-qlora") is None
    assert row_problem({"text": "abc"}, "cpt-lora") is None
    assert row_problem({"qualquer": 1}, "custom") is None


def test_parse_rows_reports_wrong_format():
    rows, problems = parse_rows(jsonl([{"prompt": "a", "completion": "b"}]), False, "dpo-lora")
    assert rows == [] and "formato de DPO" in problems[0]


def test_stats_count_longest_preference_answer():
    long = "palavra " * 100
    text = jsonl([{"prompt": "p", "chosen": "curta", "rejected": long}] * 3)
    stats = compute_stats(text, len(text), len(text), task="dpo-lora")
    assert stats.max_tokens > 200  # conta a resposta rejeitada (a mais longa)
    cpt = jsonl([{"text": "x" * 400}])
    assert compute_stats(cpt, len(cpt), len(cpt), task="cpt-lora").max_tokens == 100
    with pytest.raises(ValueError, match="prompt, chosen, rejected"):
        compute_stats(jsonl([{"text": "a"}]), 10, 10, task="dpo-lora")


# ---- memória e tempo ------------------------------------------------------------------------


def test_preference_doubles_activations_and_costs_more_time():
    shape = shape_from_config(LLAMA_8B)
    gpu = instances.get("ml.g5.xlarge")
    sft = TrainSetup(task="sft-qlora", batch=2, seq_len=512)
    dpo = TrainSetup(task="dpo-qlora", batch=2, seq_len=512)
    kto = TrainSetup(task="kto-qlora", batch=2, seq_len=512)
    m_sft, m_dpo = estimate_memory(shape, sft, True), estimate_memory(shape, dpo, True)
    assert m_dpo.weights == m_sft.weights  # sem cópia do modelo de referência
    assert m_dpo.activations == pytest.approx(2 * m_sft.activations)
    assert estimate_memory(shape, kto, True).activations == pytest.approx(m_sft.activations)
    t_sft = train_seconds(shape, sft, 1e6, gpu)
    assert train_seconds(shape, dpo, 1e6, gpu) == pytest.approx(3 * t_sft)
    assert train_seconds(shape, kto, 1e6, gpu) == pytest.approx(1.5 * t_sft)


def test_variants_suggest_qlora_of_the_same_technique():
    labels = [
        label for label, _ in variants(TrainSetup(task="dpo-lora", batch=4, seq_len=512), None)
    ]
    assert any(label.startswith("task: dpo-qlora") for label in labels)


# ---- template -------------------------------------------------------------------------------

PURE = {
    "technique_of",
    "is_qlora",
    "as_messages",
    "sft_messages",
    "preference_example",
    "kto_example",
    "sample_prompts",
    "lora_targets",
    "environment_problems",
    "_cuda_tag",
}


def template_ns() -> dict:
    import ast

    tree = ast.parse((TEMPLATE / "train.py").read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in PURE]
    keep.append(
        ast.parse('DEFAULT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]').body[0]
    )
    ns: dict = {}
    exec("from __future__ import annotations", ns)
    exec(compile(ast.Module(keep, []), "train.py", "exec"), ns)
    return ns


def test_template_technique_and_examples():
    ns = template_ns()
    assert ns["technique_of"]("dpo-qlora") == "dpo"
    assert ns["technique_of"]("custom") == "sft"
    pref = ns["preference_example"]({"prompt": "p", "chosen": "c", "rejected": "r"})
    assert pref["prompt"] == [{"role": "user", "content": "p"}]
    assert pref["chosen"] == [{"role": "assistant", "content": "c"}]
    assert ns["kto_example"]({"prompt": "p", "completion": "c", "label": "false"})["label"] is False
    msgs = [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "olá"}]
    assert ns["sft_messages"]({"messages": msgs}) == msgs
    assert ns["sample_prompts"]([{"messages": msgs}], "sft", 3) == [msgs[:1]]
    assert ns["sample_prompts"]([{"text": "x" * 500}], "cpt", 3) == ["x" * 200]


def test_template_qlora_check_names_the_same_technique():
    ns = template_ns()
    problems = ns["environment_problems"]("2.10.0", None, None, "dpo-qlora", None, None)
    assert problems[0][0] == "qlora-needs-gpu" and "dpo-lora" in problems[0][2]


def test_template_has_zone_markers():
    text = (TEMPLATE / "train.py").read_text()
    for marker in ("✏️ PODE ALTERAR", "⚠️ CUIDADO", "🚫 NÃO ALTERAR"):
        assert text.count(marker) >= 3, marker
    assert 'selected_adapters=["default"]' in text


# ---- checagem do script ---------------------------------------------------------------------


def test_template_script_passes_the_contract(tmp_path: Path):
    from iu_ai_engineer.core.script_check import check_script

    init_job(tmp_path, {"name": "job-x", "project": "p"})
    spec = load_job_spec(tmp_path / "job.yaml")
    result = check_script(tmp_path, spec)
    assert result["missing"] == [] and result["from_template"]
    spec = spec.model_copy(
        update={"checkpoints": spec.checkpoints.model_copy(update={"enabled": True})}
    )
    assert check_script(tmp_path, spec)["missing"] == []


def test_custom_script_missing_pieces_become_plan_warnings(tmp_path: Path, monkeypatch):
    from test_plan import FakeEnv

    from iu_ai_engineer.core.plan import build_plan

    monkeypatch.setenv("IU_AI_ENGINEER_EXECUTION_ROLE", "arn:aws:iam::1:role/sm")
    init_job(
        tmp_path,
        {"name": "job-x", "project": "p", "task": "custom", "train_data": "s3://b/d.jsonl"},
    )
    (tmp_path / "train.py").write_text("import torch\nprint('treino próprio')\n")
    spec = load_job_spec(tmp_path / "job.yaml")
    plan = build_plan(spec, FakeEnv(), cli_bucket="b", job_dir=tmp_path)
    assert plan.ready  # avisos, não bloqueios
    assert set(plan.script["missing"]) == {
        "model-dir",
        "tracking",
        "hyperparameters",
        "data-channels",
    }
    assert any("SM_MODEL_DIR" in w for w in plan.warnings)
    assert any("task: custom" in w for w in plan.warnings)
