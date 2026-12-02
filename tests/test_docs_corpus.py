from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from typer.testing import CliRunner

from iu_ai_engineer.cli import main as cli
from iu_ai_engineer.knowledge import search as docs

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "build_corpus", ROOT / "knowledge/scripts/build_corpus.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_manifest_sources_are_pinned_and_tagged():
    import yaml

    manifest = yaml.safe_load((ROOT / "knowledge/sources/manifest.yaml").read_text())
    ids = [s["id"] for s in manifest["sources"]]
    assert len(ids) == len(set(ids))
    for source in manifest["sources"]:
        assert source["tags"], source["id"]
        if source["type"] == "github":
            assert source["ref"] not in ("main", "master", "HEAD"), source["id"]


def test_chunks_follow_headings_and_split_long_sections():
    text = "# Guia\n\nintro curta demais\n\n## Instalação\n\n" + ("palavra " * 400 + "\n\n") * 3
    parts = build.chunks(text, "Guia")
    assert all(section.startswith("Guia") for section, _ in parts)
    assert any("Instalação" in section for section, _ in parts)
    assert all(len(body) <= build.MAX_CHUNK + 3300 for _, body in parts)
    assert len(parts) >= 2


def test_format_converters():
    rst = "Model Training\n==============\n\nTexto.\n\nQuick Start\n-----------\n\nMais."
    assert build.rst_to_markdown(rst).splitlines()[0] == "# Model Training"
    assert "## Quick Start" in build.rst_to_markdown(rst)
    nb = json.dumps(
        {
            "cells": [
                {"cell_type": "markdown", "source": ["# Título"]},
                {"cell_type": "code", "source": ["print(1)"]},
            ]
        }
    )
    assert "```python\nprint(1)\n```" in build.notebook_to_text(nb)
    py = "# licença\nimport os\n\nclass Compute:\n    def train(self):\n        pass\n"
    md = build.python_to_markdown(py)
    assert md.startswith("## Compute") and "### Compute.train" in md and "licença" not in md
    html = (
        "<html><nav>menu</nav><div id='main-col-body'><h1>Checkpoints</h1>"
        "<p>Use checkpoints.</p></div></html>"
    )
    text = build.html_to_text(html)
    assert "# Checkpoints" in text and "menu" not in text
    assert build.clean_markdown("## Título[[ancora]]\nSM\\_CHANNEL") == "## Título\nSM_CHANNEL"


def test_search_finds_the_right_sources():
    top = docs.search("CheckpointConfig s3_uri local_path", limit=1)[0]
    assert "SageMaker Python SDK v3" in top["source"] and top["version"] == "v3.30.0"
    qlora = docs.search("prepare_model_for_kbit_training", tags=["peft"], limit=1)[0]
    assert "PEFT" in qlora["source"]
    env = docs.search("SM_CHANNEL_TRAIN", limit=1)[0]
    assert "SM_CHANNEL" in env["section"]
    assert docs.search("de para com", limit=3) == []


def test_docs_cli():
    runner = CliRunner()
    data = json.loads(
        runner.invoke(
            cli.app,
            [
                "--json",
                "docs",
                "search",
                "gradient checkpointing",
                "--tag",
                "memory",
                "--limit",
                "2",
            ],
        ).output
    )
    assert len(data["results"]) == 2 and all("memory" in r["tags"] for r in data["results"])
    chunk_id = data["results"][0]["id"]
    shown = json.loads(runner.invoke(cli.app, ["--json", "docs", "show", chunk_id]).output)
    assert shown["chunk"]["id"] == chunk_id
    sources = json.loads(runner.invoke(cli.app, ["--json", "docs", "sources"]).output)
    assert sources["chunks"] > 500
