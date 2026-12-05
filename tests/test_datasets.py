"""Dataset local: plano, hash, envio no submit e o comando `datasets upload`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_plan import FakeEnv, make_spec

from iu_ai_engineer.aws.submit import UploadRequired, data_uri, upload_datasets
from iu_ai_engineer.core import datasets
from iu_ai_engineer.core.plan import build_plan, render_plan

LINE = (
    '{"messages": [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "olá"}]}\n'
)


class FakeS3:
    def __init__(self, existing=()):
        self.objects = {k: b"" for k in existing}
        self.uploads = []

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _NotFound()
        return {"ContentLength": 1}

    def upload_file(self, path, bucket, key, ExtraArgs=None, Callback=None):
        data = Path(path).read_bytes()
        self.objects[key] = data
        self.uploads.append((key, ExtraArgs))
        if Callback:
            Callback(len(data))


class _NotFound(Exception):
    response = {"Error": {"Code": "404"}}


class NotUploadedEnv(FakeEnv):
    """O arquivo ainda não foi enviado: nenhum objeto em datasets/ existe no bucket."""

    def check_data(self, uri):
        return "arquivo não encontrado" if "/datasets/demo/" in uri else None


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.jsonl").write_text(LINE * 50)
    return tmp_path


def test_plan_with_local_dataset_shows_destination_and_hash(job_dir):
    spec = make_spec(train_data="data/train.jsonl")
    plan = build_plan(spec, NotUploadedEnv(), job_dir=job_dir)
    assert plan.ready, plan.violations
    [item] = plan.datasets
    sha = datasets.sha256_of(job_dir / "data" / "train.jsonl")
    assert item["s3_uri"] == f"s3://b/datasets/demo/{sha[:16]}/train.jsonl"
    assert item["uploaded"] is False
    assert "Dataset local: data/train.jsonl" in render_plan(plan)
    assert "enviado no submit" in render_plan(plan)
    # Já enviado antes (mesmo hash): o plano avisa e o submit não sobe de novo.
    assert build_plan(spec, FakeEnv(), job_dir=job_dir).datasets[0]["uploaded"] is True

    # O conteúdo entra no hash: mudar o arquivo pede um novo ok.
    (job_dir / "data" / "train.jsonl").write_text(LINE * 51)
    assert build_plan(spec, NotUploadedEnv(), job_dir=job_dir).hash != plan.hash


def test_missing_local_dataset_blocks_the_plan(tmp_path):
    plan = build_plan(make_spec(train_data="nao-existe.jsonl"), FakeEnv(), job_dir=tmp_path)
    assert not plan.ready
    assert any(v["rule"] == "dataset-not-found" for v in plan.violations)


def test_submit_uploads_once_and_uses_the_s3_uri(job_dir):
    plan = build_plan(make_spec(train_data="data/train.jsonl"), NotUploadedEnv(), job_dir=job_dir)
    s3 = FakeS3()
    env = SimpleNamespace(boto_session=SimpleNamespace(client=lambda name: s3))
    logs: list[str] = []
    upload_datasets(plan, env, logs.append)
    [(key, extra)] = s3.uploads
    assert key.startswith("datasets/demo/") and extra["Metadata"]["sha256"]
    assert data_uri(plan, "train_data", "data/train.jsonl") == plan.datasets[0]["s3_uri"]
    # De novo, com um plano antigo que ainda achava que faltava enviar: o S3 já tem o objeto.
    plan2 = build_plan(make_spec(train_data="data/train.jsonl"), NotUploadedEnv(), job_dir=job_dir)
    upload_datasets(plan2, env, logs.append)
    assert len(s3.uploads) == 1


def test_agent_does_not_upload_huge_files(job_dir, monkeypatch):
    plan = build_plan(make_spec(train_data="data/train.jsonl"), NotUploadedEnv(), job_dir=job_dir)
    monkeypatch.setattr("iu_ai_engineer.aws.submit.AGENT_UPLOAD_LIMIT_BYTES", 10)
    env = SimpleNamespace(boto_session=SimpleNamespace(client=lambda name: FakeS3()))
    with pytest.raises(UploadRequired, match="datasets upload"):
        upload_datasets(plan, env, print, interactive=False)


def test_datasets_upload_cli(job_dir, monkeypatch):
    from typer.testing import CliRunner

    from iu_ai_engineer.cli import main as cli
    from iu_ai_engineer.core.job_file import init_job

    init_job(job_dir, {"name": "j", "project": "demo", "train_data": "data/train.jsonl"})
    s3 = FakeS3()
    env = SimpleNamespace(boto_session=SimpleNamespace(client=lambda name: s3))
    monkeypatch.setattr(cli, "_plan_env", lambda profile, region: env)
    monkeypatch.setenv("IU_AI_ENGINEER_TRACKING_BUCKET", "b")
    args = ["--json", "datasets", "upload", str(job_dir / "data" / "train.jsonl"), "--job"]
    out = CliRunner().invoke(cli.app, [*args, str(job_dir / "job.yaml")])
    data = json.loads(out.output)
    assert data["ok"] and data["uploaded"] and data["s3_uri"].startswith("s3://b/datasets/demo/")
    again = json.loads(CliRunner().invoke(cli.app, [*args, str(job_dir / "job.yaml")]).output)
    assert again["uploaded"] is False and again["s3_uri"] == data["s3_uri"]
