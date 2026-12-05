from __future__ import annotations

import json

import pytest
from test_plan import FakeEnv, make_spec
from typer.testing import CliRunner

from iu_ai_engineer.catalogs import instances
from iu_ai_engineer.cli import main as cli
from iu_ai_engineer.core.dataset_stats import compute_stats
from iu_ai_engineer.core.plan import ModelStatus, build_plan, render_plan
from iu_ai_engineer.core.sizing import (
    GIB,
    TrainSetup,
    estimate_memory,
    evaluate,
    lora_targets,
    lora_trainable_params,
    shape_from_config,
)
from iu_ai_engineer.core.sizing_report import render_sizing, size_job

QWEN_05B = {
    "hidden_size": 896,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "intermediate_size": 4864,
    "vocab_size": 151936,
    "tie_word_embeddings": True,
}
LLAMA_8B = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 14336,
    "vocab_size": 128256,
    "tie_word_embeddings": False,
}


def test_parameter_counts_match_known_models():
    assert shape_from_config(QWEN_05B).params == pytest.approx(494e6, rel=0.01)
    assert shape_from_config(LLAMA_8B).params == pytest.approx(8.03e9, rel=0.01)


def test_lora_targets_and_trainable_params():
    shape = shape_from_config(LLAMA_8B)
    attention = lora_trainable_params(shape, 16, lora_targets("sft-lora"))
    all_linear = lora_trainable_params(shape, 16, lora_targets("sft-qlora"))
    assert attention == pytest.approx(13.6e6, rel=0.01)  # valor conhecido do PEFT p/ r=16
    assert all_linear > 3 * attention


def test_memory_8b_tradeoffs():
    shape = shape_from_config(LLAMA_8B)
    a10g = instances.get("ml.g5.xlarge")
    t4 = instances.get("ml.g4dn.xlarge")
    lora = TrainSetup(task="sft-lora", batch=4, seq_len=512)
    assert not evaluate("ml.g5.xlarge", a10g, shape, lora, None, None, None).fits
    ckpt = TrainSetup(task="sft-lora", batch=4, seq_len=512, gradient_checkpointing=True)
    assert evaluate("ml.g5.xlarge", a10g, shape, ckpt, None, None, None).fits
    qlora = TrainSetup(task="sft-qlora", batch=4, seq_len=512, gradient_checkpointing=True)
    assert evaluate("ml.g4dn.xlarge", t4, shape, qlora, None, None, None).fits
    # Sem bf16 (T4), o LoRA carrega em fp32: o dobro da memória dos pesos.
    weights_t4 = estimate_memory(shape, lora, bf16_gpu=False).weights
    assert weights_t4 == pytest.approx(2 * estimate_memory(shape, lora, bf16_gpu=True).weights)


def test_dataset_stats_exact_and_sampled():
    rows = [{"prompt": "Quanto é 2 + 2?", "completion": "4"}] * 9
    rows.append({"prompt": "x" * 400, "completion": "y" * 400})
    text = "\n".join(json.dumps(r) for r in rows) + "\n"
    exact = compute_stats(text, len(text.encode()), len(text.encode()))
    assert exact.examples == 10 and exact.exact_count and exact.method == "aproximado"
    assert exact.max_tokens > 200 > exact.p95_tokens - 1 or exact.max_tokens >= exact.p95_tokens
    sampled = compute_stats(text, len(text.encode()), 10 * len(text.encode()))
    assert not sampled.exact_count and 80 <= sampled.examples <= 110

    with pytest.raises(ValueError):
        compute_stats('{"texto": "sem campos"}\n', 30, 30)


def test_dataset_stats_with_real_tokenizer_and_chat_template():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"[UNK]": 0, "<|user|>": 1, "<|assistant|>": 2}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    template = "{% for m in messages %}<|{{ m.role }}|> {{ m.content }} {% endfor %}"
    text = json.dumps({"prompt": "um dois três", "completion": "quatro"}) + "\n"
    stats = compute_stats(text, len(text), len(text), tok.to_str(), {"chat_template": template})
    assert stats.method == "tokenizer"
    assert stats.max_tokens > 4


class SizingEnv(FakeEnv):
    def __init__(self, config=QWEN_05B, quotas=None, **kw):
        super().__init__(**kw)
        self.config = config
        self.quotas = quotas
        rows = [{"prompt": f"Quanto é {i} + {i}?", "completion": f"{2 * i}"} for i in range(600)]
        self.text = "\n".join(json.dumps(r) for r in rows) + "\n"
        self.prices.update({"ml.g4dn.xlarge": 0.736, "ml.g6.xlarge": 1.17, "ml.g6e.xlarge": 2.6})

    def model_files(self, spec, model):
        return self.config, None, None

    def dataset_sample(self, uri):
        size = len(self.text.encode())
        return self.text, size, size

    def training_quotas(self):
        return self.quotas


def model_status():
    return ModelStatus(source="hub", model_id="m/x", commit="c", cache="hit")


def test_size_job_recommends_and_explains():
    spec = make_spec(
        instance_type="ml.g4dn.xlarge",
        hyperparameters={"epochs": 1, "per_device_train_batch_size": 4},
    )
    report = size_job(
        spec, SizingEnv(quotas={"ml.g5.xlarge": 0}), model_status(), "us-east-1", "teste"
    )
    assert report["dataset"]["examples"] == 600
    names = [o["instance_type"] for o in report["options"]]
    assert "ml.g4dn.xlarge" in names and all("12xlarge" not in n for n in names)
    rec = report["recommendation"]
    assert rec["instance_type"] == "ml.g4dn.xlarge"  # a mais barata que cabe
    assert any("cabe nos" in r for r in rec["reasons"])
    g5 = next(o for o in report["options"] if o["instance_type"] == "ml.g5.xlarge")
    assert "sem quota de treino na conta" in g5["notes"]
    text = render_sizing(report)
    assert "Recomendação" in text and "Estimativas teóricas" in text


def test_size_job_reports_progress_per_step():
    spec = make_spec(instance_type="ml.g4dn.xlarge", hyperparameters={"epochs": 1})
    seen = []
    size_job(
        spec,
        SizingEnv(),
        model_status(),
        "us-east-1",
        "custo",
        progress=lambda label, done=None, total=None: seen.append((label, done, total)),
    )
    labels = [label for label, _, _ in seen]
    assert labels[0].startswith("Lendo o config") and "amostra do dataset" in labels[1]
    prices = [(d, t) for label, d, t in seen if label.startswith("Consultando preços")]
    assert prices and prices[0] == (0, prices[0][1]) and prices[-1][0] == prices[-1][1] - 1


def test_size_job_suggests_adjustments_when_current_does_not_fit():
    spec = make_spec(
        instance_type="ml.g4dn.xlarge",
        base_model="meta-llama/Llama-3.1-8B",
        hyperparameters={"per_device_train_batch_size": 4, "max_length": 512},
    )
    env = SizingEnv(config=LLAMA_8B)
    env.text = (
        "\n".join(json.dumps({"prompt": "p " * 300, "completion": "c " * 100}) for _ in range(50))
        + "\n"
    )
    report = size_job(spec, env, model_status(), "us-east-1", "custo")
    assert report["current"]["fits"] is False
    changes = {s["change"].split(":")[0]: s["fits"] for s in report["suggestions"]}
    assert "task" in changes and "gradient_checkpointing" in changes


def test_plan_shows_memory_and_warns_when_it_does_not_fit():
    small = build_plan(make_spec(instance_type="ml.g4dn.xlarge"), SizingEnv())
    assert small.sizing["fits"] is True
    assert "Memória GPU:" in render_plan(small) and "600 exemplos" in render_plan(small)

    big = build_plan(
        make_spec(instance_type="ml.g4dn.xlarge", base_model="meta-llama/Llama-3.1-8B"),
        SizingEnv(config=LLAMA_8B),
    )
    assert any("provável falta de memória" in w for w in big.warnings)
    assert big.sizing["fits"] is False
    assert big.sizing["memory"]["total"] > instances.get("ml.g4dn.xlarge")["vram_gib"]
    assert big.sizing["memory"]["weights"] * GIB > 0


def test_size_cli(monkeypatch, tmp_path):
    from iu_ai_engineer.core.job_file import init_job

    init_job(
        tmp_path,
        {"name": "j", "train_data": "s3://b/d/train.jsonl", "instance_type": "ml.g4dn.xlarge"},
    )
    env = SizingEnv()
    env.model_status = lambda spec, bucket: model_status()
    monkeypatch.setattr(cli, "_plan_env", lambda p, r: env)
    out = CliRunner().invoke(
        cli.app, ["--json", "size", str(tmp_path / "job.yaml"), "--objective", "tempo"]
    )
    data = json.loads(out.output)
    assert data["ok"] and data["sizing"]["recommendation"]
    bad = CliRunner().invoke(cli.app, ["size", str(tmp_path / "job.yaml"), "--objective", "x"])
    assert bad.exit_code == 1
