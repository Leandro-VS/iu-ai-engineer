"""Funções puras do template de treino (sem torch): extraídas do train.py por AST."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from iu_ai_engineer.aws.submit import SubmitError, select_requirements
from iu_ai_engineer.core.job_file import init_job
from iu_ai_engineer.core.job_spec import load_job_spec

TEMPLATE = Path(__file__).parents[1] / "src/iu_ai_engineer/templates/lora-sft"
PURE = {
    "HP_DEFAULTS",
    "DEFAULT_LORA_TARGETS",
    "load_hyperparameters",
    "lora_targets",
    "qlora_settings",
    "_cuda_tag",
    "environment_problems",
}


def template_ns(monkeypatch, hps: dict | None = None) -> dict:
    monkeypatch.setenv("SM_HPS", json.dumps(hps or {}))
    tree = ast.parse((TEMPLATE / "train.py").read_text())
    keep = []
    for node in tree.body:
        names = set()
        if isinstance(node, ast.FunctionDef):
            names = {node.name}
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = {node.target.id}
        if names & PURE:
            keep.append(node)
    ns: dict = {}
    exec("from __future__ import annotations\nimport json, os", ns)
    exec(compile(ast.Module(keep, []), "train.py", "exec"), ns)
    return ns


def test_lora_targets_by_task(monkeypatch):
    ns = template_ns(monkeypatch)
    assert ns["lora_targets"]("sft-lora", "") == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert ns["lora_targets"]("sft-qlora", "") == "all-linear"
    assert ns["lora_targets"]("sft-lora", "all-linear") == "all-linear"
    assert ns["lora_targets"]("sft-qlora", "q_proj, v_proj") == ["q_proj", "v_proj"]


def test_qlora_settings_follow_bf16(monkeypatch):
    ns = template_ns(monkeypatch)
    assert ns["qlora_settings"](True)["compute_dtype"] == "bfloat16"
    t4 = ns["qlora_settings"](False)
    assert t4 == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "compute_dtype": "float16",
    }


def test_hyperparameters_parse_bools_and_strings(monkeypatch):
    ns = template_ns(
        monkeypatch,
        {"gradient_checkpointing": "false", "lora_r": "8", "lora_target_modules": "all-linear"},
    )
    hp = ns["load_hyperparameters"]()
    assert hp["gradient_checkpointing"] is False and hp["lora_r"] == 8
    assert hp["lora_target_modules"] == "all-linear"
    ns = template_ns(monkeypatch, {"gradient_checkpointing": "True"})
    assert ns["load_hyperparameters"]()["gradient_checkpointing"] is True


def test_select_requirements(tmp_path: Path):
    (tmp_path / "requirements.txt").write_text("peft\n")
    assert select_requirements(tmp_path, "sft-lora") == "requirements.txt"
    with pytest.raises(SubmitError, match="bitsandbytes"):
        select_requirements(tmp_path, "sft-qlora")
    (tmp_path / "requirements-qlora.txt").write_text("-r requirements.txt\nbitsandbytes\n")
    assert select_requirements(tmp_path, "sft-qlora") == "requirements-qlora.txt"


def test_init_creates_qlora_job(tmp_path: Path):
    files = init_job(tmp_path, {"name": "q", "task": "sft-qlora"})
    assert (tmp_path / "requirements-qlora.txt") in files
    assert "bitsandbytes" in (tmp_path / "requirements-qlora.txt").read_text()
    assert load_job_spec(tmp_path / "job.yaml").task == "sft-qlora"
    assert select_requirements(tmp_path, "sft-qlora") == "requirements-qlora.txt"


def test_environment_problems_explain_cause_and_fix(monkeypatch):
    check = template_ns(monkeypatch)["environment_problems"]
    ok = check("2.10.0+cu130", "13.0", (7, 5), "sft-qlora", "2.10.0", "cu130")
    assert ok == []

    replaced = check("2.11.0+cu128", "12.8", (8, 6), "sft-lora", "2.10.0", "cu130")
    codes = [code for code, _, _ in replaced]
    assert codes == ["torch-replaced", "cuda-mismatch"]
    _, message, fix = replaced[0]
    assert "o pip trocou o torch" in message and "requirements.txt" in fix

    old_gpu = check("2.10.0+cu130", "13.0", (7, 0), "sft-lora", "2.10.0", "cu130")
    assert [c for c, _, _ in old_gpu] == ["gpu-too-old"]
    assert "7.0" in old_gpu[0][1] and "g4dn" in old_gpu[0][2]

    cpu = check("2.10.0", None, None, "sft-qlora", "2.10.0", None)
    assert [c for c, _, _ in cpu] == ["qlora-needs-gpu"]
