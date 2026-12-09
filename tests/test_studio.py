"""Studio: ingestão do S3 no MLflow local, telas e comando, com AWS falsa."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from typer.testing import CliRunner

from iu_ai_engineer.cli import main as cli
from iu_ai_engineer.studio import run_page, runs_page, views
from iu_ai_engineer.studio import sync as sync_mod
from iu_ai_engineer.studio.store import RunStore
from iu_ai_engineer.studio.sync import StudioSync, metric_points, run_params

T0 = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def job(name: str, status: str = "InProgress", instance: str = "ml.g4dn.xlarge") -> dict:
    data = {
        "TrainingJobName": name,
        "TrainingJobStatus": status,
        "SecondaryStatus": "Training" if status == "InProgress" else status,
        "CreationTime": at(0),
        "ResourceConfig": {"InstanceType": instance, "InstanceCount": 1},
        "SecondaryStatusTransitions": [
            {"Status": "Starting", "StartTime": at(0), "EndTime": at(1)},
            {"Status": "Downloading", "StartTime": at(1), "EndTime": at(4)},
            {"Status": "Training", "StartTime": at(4)},
        ],
    }
    data["OutputDataConfig"] = {"S3OutputPath": "s3://b/output/"}
    if status == "Completed":
        data["ModelArtifacts"] = {"S3ModelArtifacts": f"s3://b/output/{name}/output/model.tar.gz"}
    if status != "InProgress":
        data["SecondaryStatusTransitions"][-1]["EndTime"] = at(9)
        data["TrainingEndTime"] = at(10)
        data["BillableTimeInSeconds"] = 540
    if status == "Failed":
        data["FailureReason"] = "AlgorithmError: IncompatibleEnvironment"
    return data


def plan(name: str, project: str = "atendimento", lr: float = 0.0002) -> dict:
    return {
        "job_name": name,
        "hash": "abc123",
        "submitted_at": "2026-12-02T12:00:00+00:00",
        "submitted_by": "arn:aws:sts::1:assumed-role/iu-ds/x",
        "image": {"value": "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.10.0"},
        "sizing": {"gpu": "T4", "memory": {"total": 3.9}, "fits": True, "train_seconds": 40},
        "tags": {"project": project},
        # Mesmo formato do plano real: o job.yaml resolvido fica em config.spec.
        "config": {
            "account": "123456789012",
            "image_uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.10.0",
            "spec": {
                "name": name,
                "project": project,
                "task": "sft-qlora",
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "instance_type": "ml.g4dn.xlarge",
                "limits": {"max_run_seconds": 3600},
                "hyperparameters": {"learning_rate": lr, "max_steps": 60},
            },
        },
    }


def line(step: int, loss: float) -> dict:
    return {
        "step": step,
        "epoch": step / 100,
        "ts": at(5 + step / 100).isoformat(),
        "metrics": {"loss": loss, "learning_rate": 1e-4, "grad_norm": 0.5},
    }


class FakeReader:
    """Mesma interface do RunReader; respeita o cursor dos chunks (StartAfter)."""

    def __init__(self, name: str, world: dict):
        self.name = name
        self.world = world
        self.metrics: list[dict] = []
        self._cursor: str | None = None

    def describe(self) -> dict:
        if self.world.get("missing"):
            raise RuntimeError("ValidationException: job não existe")
        return self.world["job"]

    def read_json(self, name: str) -> dict | None:
        return self.world.get("files", {}).get(name)

    def poll_metrics(self) -> list[dict]:
        new = []
        for key in sorted(self.world.get("chunks", {})):
            if self._cursor and key <= self._cursor:
                continue
            new += self.world["chunks"][key]
            self._cursor = key
        self.metrics += new
        return new

    def logs(self, tail: int) -> list[dict]:
        return [{"timestamp": 1_764_676_800_000, "message": "epoch 1 done\n"}]


class FakeS3:
    def __init__(self, names: list[str]):
        self.names = names

    def head_object(self, Bucket, Key):
        return {"ContentLength": 48 * 2**20}

    def download_file(self, *args, **kwargs):
        raise AssertionError("o studio nunca baixa o modelo do S3")

    def list_objects_v2(self, **kwargs):
        return {"CommonPrefixes": [{"Prefix": f"runs/{n}/"} for n in self.names]}


class FakeCloudWatch:
    def __init__(self, error: str | None = None):
        self.error = error

    def get_metric_data(self, **kwargs):
        if self.error:
            exc = RuntimeError(self.error)
            exc.response = {"Error": {"Code": self.error}}
            raise exc
        start = kwargs["StartTime"]
        times = [start + timedelta(minutes=m) for m in (5, 6)]
        return {
            "MetricDataResults": [
                {"Id": q["Id"], "Label": q["Label"], "Timestamps": times, "Values": [40.0, 55.0]}
                for q in kwargs["MetricDataQueries"]
            ]
        }


class FakeSession:
    region_name = "us-east-1"

    def __init__(self, names: list[str], cw_error: str | None = None):
        self.s3 = FakeS3(names)
        self.cw = FakeCloudWatch(cw_error)

    def client(self, name: str, **kwargs):
        return self.cw if name == "cloudwatch" else self.s3


@pytest.fixture
def store(tmp_path):
    return RunStore(tmp_path / "home")


def make_sync(store: RunStore, worlds: dict[str, dict], cw_error: str | None = None) -> StudioSync:
    return StudioSync(
        store,
        FakeSession(list(worlds), cw_error),
        "b",
        price_fn=lambda it: (0.736, "fake"),
        reader_factory=lambda name: FakeReader(name, worlds[name]),
    )


def test_metric_points_and_params():
    points = metric_points([line(10, 1.5), {"step": 11, "metrics": {"note": "x", "ok": True}}])
    assert {p.key for p in points} == {"loss", "learning_rate", "grad_norm", "epoch"}
    assert all(p.step == 10 for p in points)
    params = run_params(plan("j1"))
    assert params["hp.learning_rate"] == 0.0002
    assert params["config.limits.max_run_seconds"] == 3600
    assert "config.hyperparameters" not in params and "config.account" not in params
    assert run_params({"config": {"task": "sft-lora", "hyperparameters": {"epochs": 1}}}) == {
        "config.task": "sft-lora",
        "hp.epochs": 1,
    }


def test_sync_live_then_final_then_skipped(store):
    world = {
        "job": job("qwen15-qlora-1"),
        "files": {"plan.json": plan("qwen15-qlora-1"), "status.json": {"max_steps": 60}},
        "chunks": {"runs/qwen15-qlora-1/metrics/00000001.jsonl": [line(10, 1.5), line(20, 1.1)]},
    }
    sync = make_sync(store, {"qwen15-qlora-1": world})

    first = sync.sync_all()[0]
    assert (first.action, first.status, first.new_lines) == ("criado", "InProgress", 2)
    rec = store.record("qwen15-qlora-1")
    assert rec.project == "atendimento" and rec.status == "InProgress"
    assert rec.snapshot["step"] == 20 and rec.snapshot["max_steps"] == 60
    page = run_page.body(rec)
    assert "s3://b/output/qwen15-qlora-1/output/model.tar.gz (quando o job terminar)" in (
        run_page.job(rec)
    )
    live = run_page.phases(rec)  # linha do tempo ao vivo: a fase em curso fica aberta
    assert [p["key"] for p in live] == ["Starting", "Downloading", "Training"]
    assert live[-1]["open"] and not live[0]["open"] and "(em curso)" in page
    assert rec.hyperparameters["learning_rate"] == "0.0002"
    assert rec.tags["iu.task"] == "sft-qlora"
    assert 'data-iu-job="qwen15-qlora-1"' in runs_page.render(store.records())

    # Chega um chunk novo e o job termina.
    world["chunks"]["runs/qwen15-qlora-1/metrics/00000002.jsonl"] = [line(60, 0.2)]
    world["job"] = job("qwen15-qlora-1", "Completed")
    world["files"]["eval/summary.json"] = {
        "mean_train_loss": 0.52,
        "timings": {"train_seconds": 21},
        "gpu_memory": {"peak_reserved_gib": 3.9, "peak_allocated_gib": 3.7},
    }
    final = sync.sync_all()[0]
    assert (final.action, final.status, final.new_lines) == ("finalizado", "Completed", 1)
    rec = store.record("qwen15-qlora-1")
    assert rec.mlflow_status == "FINISHED"
    assert rec.metrics["iu.cost_usd"] == round(0.736 * 540 / 3600, 4)
    assert rec.metrics["iu.gpu_peak_reserved_gib"] == 3.9
    assert rec.metrics["iu.gpu_estimated_gib"] == 3.9
    assert rec.metrics["iu.train_seconds_estimated"] == 40
    assert [s for s, _ in store.history(rec.run_id, "loss")] == [10, 20, 60]
    page = run_page.body(rec)
    assert "Concluído" in run_page.title(rec) and "3,9 GiB" in page and "= estimativa" in page
    cfg = run_page.job(rec)  # o modelo treinado aparece junto com a configuração do job
    assert '<dd class="iu-mono">s3://b/output/qwen15-qlora-1/output/model.tar.gz</dd>' in cfg
    assert "48,0 MB" in cfg and "Logged model" in cfg and cfg.count("model.tar.gz") == 1
    files = {f.path for f in store.client.list_artifacts(rec.run_id, "model")}
    assert files == {"model/location.json"}
    models = store.client.search_logged_models([rec.experiment_id])
    assert [m.source_run_id for m in models] == [rec.run_id]
    assert run_page.phases(rec) and not any(p.get("open") for p in run_page.phases(rec))

    assert sync.sync_all()[0].action == "ignorado"


def test_restart_resumes_from_cursor_without_duplicates(store):
    world = {
        "job": job("j-resume"),
        "files": {"plan.json": plan("j-resume")},
        "chunks": {"runs/j-resume/metrics/00000001.jsonl": [line(10, 1.5)]},
    }
    make_sync(store, {"j-resume": world}).sync_all()
    world["chunks"]["runs/j-resume/metrics/00000002.jsonl"] = [line(20, 1.0)]
    # Studio reaberto: novo poller, novo leitor; o cursor vem do run no MLflow.
    result = make_sync(store, {"j-resume": world}).sync_all()[0]
    assert result.new_lines == 1
    rec = store.record("j-resume")
    assert [s for s, _ in store.history(rec.run_id, "loss")] == [10, 20]


def test_failed_job_keeps_classified_error(store):
    error = {"code": "gpu-too-old", "message": "V100 <sem> suporte", "fix": "Use g5 ou g6"}
    world = {
        "job": job("j-fail", "Failed", "ml.p3.2xlarge"),
        "files": {"plan.json": plan("j-fail"), "error.json": error},
        "chunks": {},
    }
    make_sync(store, {"j-fail": world}).sync_all()
    rec = store.record("j-fail")
    assert rec.mlflow_status == "FAILED" and rec.error["code"] == "gpu-too-old"
    page = run_page.body(rec)
    assert "gpu-too-old" in page and "Use g5 ou g6" in page and "o job j-fail falhou" in page
    assert "&lt;sem&gt;" in page and "<sem>" not in page  # texto vindo do S3 é escapado
    assert "nenhum (o job não terminou com sucesso)" in run_page.job(rec)


def test_run_without_job_or_plan_still_appears(store):
    world = {"missing": True, "files": {}, "chunks": {"runs/old/metrics/1.jsonl": [line(1, 2.0)]}}
    result = make_sync(store, {"old": world}).sync_all()[0]
    assert result.status == "Desconhecido" and result.error
    rec = store.record("old")
    assert rec.project == "sem-projeto" and rec.metrics["loss"] == 2.0


def test_runs_table_filters_and_job_section(store):
    worlds = {}
    for name, lr, loss in (("a", 0.0002, 0.5), ("b", 0.0001, 0.7)):
        worlds[name] = {
            "job": job(name, "Completed"),
            "files": {"plan.json": plan(name, lr=lr)},
            "chunks": {f"runs/{name}/metrics/1.jsonl": [line(10, loss + 0.5), line(20, loss)]},
        }
    make_sync(store, worlds).sync_all()
    cfg = run_page.job(store.record("a"))
    assert "<dt>Instância</dt><dd>ml.g4dn.xlarge</dd>" in cfg
    assert "<dt>Hash do plano</dt><dd>abc123</dd>" in cfg
    assert "learning_rate" not in cfg  # hiperparâmetros ficam no MLflow
    done = runs_page.filtered(store.records(), status="Concluído")
    assert {r.job_name for r in done} == {"a", "b"}
    assert not runs_page.filtered(store.records(), project="outro")
    page = runs_page.render(store.records())
    assert "<b>2</b> runs" in page and 'data-iu-job="a"' in page and "Concluído" in page
    assert "Nenhum run com esses filtros" in runs_page.render(store.records(), project="outro")


def test_app_builds_with_data(store):
    from iu_ai_engineer.studio.app import build_app

    world = {"job": job("j-ui"), "files": {"plan.json": plan("j-ui")}, "chunks": {}}
    sync = make_sync(store, {"j-ui": world})
    sync.sync_all()
    demo = build_app(store, sync, refresh_seconds=5)
    assert demo is not None
    assert "epoch 1 done" in views.logs_text(sync.logs("j-ui"))


def test_cli_sync_only_json(tmp_path, monkeypatch):
    monkeypatch.setenv("IU_AI_ENGINEER_HOME", str(tmp_path / "home"))
    worlds = {
        "j-cli": {
            "job": job("j-cli", "Completed"),
            "files": {"plan.json": plan("j-cli")},
            "chunks": {"runs/j-cli/metrics/1.jsonl": [line(5, 1.0)]},
        }
    }
    monkeypatch.setattr(cli, "_studio_session", lambda p, r: FakeSession(list(worlds)))
    monkeypatch.setattr(
        sync_mod, "RunReader", lambda session, name, bucket: FakeReader(name, worlds[name])
    )
    monkeypatch.setattr(StudioSync, "price", lambda self, it: (0.736, "fake"))
    result = CliRunner().invoke(cli.app, ["--json", "studio", "--sync-only", "--bucket", "b"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["counts"] == {"finalizado": 1}
    assert data["runs"][0]["job_name"] == "j-cli"


def test_cli_studio_requires_bucket(monkeypatch):
    monkeypatch.delenv("IU_AI_ENGINEER_TRACKING_BUCKET", raising=False)
    result = CliRunner().invoke(cli.app, ["--json", "studio", "--sync-only"])
    assert result.exit_code == 1
    assert json.loads(result.output)["error"] == "bucket_required"


def _callbacks(demo) -> dict:
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    return {f.fn.__name__: f.fn for f in fns if f.fn}


def test_ui_callbacks_drive_the_screens(store):
    from iu_ai_engineer.studio.app import build_app

    worlds = {}
    for name, lr in (("a", 0.0002), ("b", 0.0001)):
        worlds[name] = {
            "job": job(name, "Completed"),
            "files": {"plan.json": plan(name, lr=lr)},
            "chunks": {f"runs/{name}/metrics/1.jsonl": [line(10, 1.0), line(20, 0.6)]},
        }
    sync = make_sync(store, worlds)
    sync.sync_all()
    cb = _callbacks(build_app(store, sync, mlflow_path="/mlflow"))

    status_md, table, *_ = cb["refresh"]("Todos", "Todos", None)
    assert "s3://b/runs/" in status_md and 'data-iu-job="a"' in table and 'data-iu-job="b"' in table

    title, body, job_cfg, bottom, *btn = cb["show_run"]("a")
    assert ">a</h1>" in title and "Qwen/Qwen2.5-1.5B-Instruct" in title
    assert "Linha do tempo" in body and "Instância" in job_cfg and bottom["visible"]
    assert "run_compare" not in cb  # comparação e gráficos ficam na aba MLflow
    assert len(btn) == 2 and all(b["visible"] for b in btn)  # MLflow e Atualizar

    before = store.record("a").run_id
    title, *_ = cb["refresh_run"]("a")  # run finalizado: reconstruído do zero
    assert ">a</h1>" in title and store.record("a").run_id != before
    assert store.record("b").run_id  # o outro run não é tocado

    frame, tabs = cb["open_in_mlflow"]("a")
    assert "/mlflow/?v=" in frame["value"] and "#/experiments/" in frame["value"]
    assert store.record("a").run_id in frame["value"] and tabs.selected == "mlflow"
    again, _ = cb["open_in_mlflow"]("a")  # abrir de novo recarrega (gráficos com as métricas novas)
    assert again["value"] != frame["value"]

    run_update, picked_tab = cb["pick_run"]("a|1733200000000")  # clique numa linha da aba Runs
    assert run_update["value"] == "a" and picked_tab.selected == "run"

    assert "epoch 1 done" in cb["show_logs"]("a")
    assert "epoch 1 done" not in cb["clear_logs"]("b") and "b" in cb["clear_logs"]("b")


def test_runs_from_an_older_sync_version_are_rebuilt(store):
    world = {
        "job": job("j-old", "Completed"),
        "files": {"plan.json": plan("j-old")},
        "chunks": {"runs/j-old/metrics/1.jsonl": [line(10, 1.0)]},
    }
    make_sync(store, {"j-old": world}).sync_all()
    old = store.record("j-old")
    store.client.set_tag(old.run_id, "iu.sync_version", "1")  # como se viesse da versão anterior
    result = make_sync(store, {"j-old": world}).sync_all()[0]
    assert result.action == "finalizado"
    new = store.record("j-old")
    assert new.run_id != old.run_id and len(store.records()) == 1
    assert new.tags["iu.base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_experiments_open_as_model_training_in_mlflow(store):
    exp = store.client.get_experiment(store.experiment_id("proj"))
    assert exp.tags["mlflow.experimentKind"] == "custom_model_development"
    legacy = store.client.create_experiment("antigo")  # criado antes do tag existir
    RunStore(store.home)
    assert store.client.get_experiment(legacy).tags["mlflow.experimentKind"] == (
        "custom_model_development"
    )


def test_server_routes_mlflow_and_studio_on_one_port(store):
    from fastapi.testclient import TestClient

    from iu_ai_engineer.studio.app import build_app
    from iu_ai_engineer.studio.server import build_asgi

    world = {"job": job("j-srv", "Completed"), "files": {"plan.json": plan("j-srv")}, "chunks": {}}
    make_sync(store, {"j-srv": world}).sync_all()
    demo = build_app(store, None, mlflow_path="/mlflow")
    app = build_asgi(demo, store.uri, (store.home / "mlartifacts").as_uri())
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        light = client.get("/", follow_redirects=False)
        assert light.status_code == 307 and light.headers["location"] == "/?__theme=light"
        assert client.get("/?__theme=dark").status_code == 200
        assert client.get("/").status_code == 200
        found = client.post(
            "/mlflow/ajax-api/2.0/mlflow/experiments/search", json={"max_results": 10}
        ).json()
        assert "atendimento" in [e["name"] for e in found["experiments"]]
        page = client.get("/mlflow/")
        assert page.status_code == 200 and b"[data-assistant-ui]{display:none" in page.content
        assert client.get("/mlflow/ajax-api/3.0/mlflow/assistant/config").status_code == 404
        assert page.headers["cache-control"] == "no-store" and "etag" not in page.headers
        cached = client.get("/mlflow/", headers={"If-None-Match": page.headers.get("etag", "x")})
        assert cached.status_code == 200 and b"data-assistant-ui" in cached.content


def test_sync_all_reports_progress(store):
    worlds = {
        n: {"job": job(n, "Completed"), "files": {"plan.json": plan(n)}, "chunks": {}}
        for n in ("p-1", "p-2")
    }
    seen = []
    make_sync(store, worlds).sync_all(progress=lambda done, total, name: seen.append((done, name)))
    assert seen == [(0, "p-1"), (1, "p-2"), (2, "")]


def test_mlflow_names_follow_the_chart_order(store):
    from iu_ai_engineer.studio.store import canonical_name, mlflow_name

    keys = (
        "epoch",
        "loss",
        "grad_norm",
        "learning_rate",
        "iu.mean_train_loss",
        "total_flos",
        "minha_metrica",
        "sys.memory_pct",
        "iu.cost_usd",
    )
    ordered = [mlflow_name(k) for k in keys]
    assert ordered == sorted(ordered)  # a UI do MLflow ordena por nome
    assert ordered[:3] == ["1. treino/01. epoch", "1. treino/02. loss", "1. treino/03. grad_norm"]
    assert ordered[6] == "1. treino/99. minha_metrica"  # métrica nova: fim da seção de treino
    assert ordered[-1] == "3. custo e tempo/custo_usd"
    for key in keys:
        assert canonical_name(mlflow_name(key)) == key


def test_instance_metrics_from_cloudwatch(store):
    world = {
        "job": job("j-sys"),
        "files": {"plan.json": plan("j-sys")},
        "chunks": {"runs/j-sys/metrics/1.jsonl": [line(10, 1.0)]},
    }
    sync = make_sync(store, {"j-sys": world})
    sync.sync_all()
    rec = store.record("j-sys")
    assert store.history(rec.run_id, "sys.memory_pct") == [(5, 40.0), (6, 55.0)]
    assert "média por minuto" in run_page.body(rec)  # aviso discreto do atraso do CloudWatch
    raw = store.client.get_run(rec.run_id).data.metrics
    assert "2. memoria e uso/cpu_memoria_pct" in raw and "1. treino/02. loss" in raw
    sync.sync_all()  # o cursor evita pontos repetidos
    assert len(store.history(rec.run_id, "sys.memory_pct")) == 2


def test_instance_metrics_without_permission_do_not_break_sync(store):
    world = {
        "job": job("j-nocw", "Completed"),
        "files": {"plan.json": plan("j-nocw")},
        "chunks": {},
    }
    result = make_sync(store, {"j-nocw": world}, cw_error="AccessDeniedException").sync_all()[0]
    assert result.action == "finalizado"
    rec = store.record("j-nocw")
    page = run_page.body(rec)
    assert "sem permissão" in page and "cloudwatch:GetMetricData" in page and "↻ Atualizar" in page


def test_instance_metrics_retry_after_permission_is_granted(store):
    world = {"job": job("j-cw"), "files": {"plan.json": plan("j-cw")}, "chunks": {}}
    sync = make_sync(store, {"j-cw": world}, cw_error="AccessDeniedException")
    sync.sync_all()
    assert store.record("j-cw").tags.get("iu.system_metrics_error")
    sync.cloudwatch.error = None  # a permissão foi dada com o studio aberto
    sync.sync_all()  # ainda dentro dos 5 min: não tenta de novo
    assert store.record("j-cw").tags.get("iu.system_metrics_error")
    sync._cw_error_at -= sync_mod.CW_RETRY_SECONDS
    sync.sync_all()
    rec = store.record("j-cw")
    assert "iu.system_metrics_error" not in rec.tags and rec.metrics.get("sys.memory_pct")


def test_studio_links_and_check(monkeypatch):
    from iu_ai_engineer.studio import links

    assert links.run_url("job-1") == "http://127.0.0.1:7860/?run=job-1"
    assert links.run_url("job-1", tab="mlflow").endswith("?run=job-1&tab=mlflow")
    monkeypatch.setattr(links, "probe", lambda host, port, timeout=1.0: None)
    closed = links.studio_links("job-1", "b", "iu-ds")
    assert not closed["running"]
    assert closed["start_command"] == "iu-ai-engineer studio --bucket b --profile iu-ds"
    monkeypatch.setattr(
        links, "probe", lambda host, port, timeout=1.0: {"app": links.APP_ID, "bucket": "b"}
    )
    opened = links.studio_links("job-1")
    assert opened["running"] and opened["mlflow_url"].endswith("tab=mlflow")
    assert "start_command" not in opened

    from typer.testing import CliRunner

    from iu_ai_engineer.cli import main as cli

    out = CliRunner().invoke(cli.app, ["--json", "studio", "--check", "--job", "job-1"])
    data = json.loads(out.output)
    assert data["ok"] and data["studio"]["run_url"].endswith("?run=job-1")


def test_health_route_identifies_the_studio(store):
    from fastapi.testclient import TestClient

    from iu_ai_engineer.studio.app import build_app
    from iu_ai_engineer.studio.links import APP_ID, HEALTH_PATH
    from iu_ai_engineer.studio.server import build_asgi

    asgi = build_asgi(build_app(store), store.uri, "file:///tmp/a", info={"bucket": "b"})
    with TestClient(asgi, base_url="http://127.0.0.1:7860") as client:
        assert client.get(HEALTH_PATH).json() == {"app": APP_ID, "bucket": "b"}


def test_deep_link_opens_the_run(store):
    from types import SimpleNamespace

    from iu_ai_engineer.studio.app import build_app

    worlds = {"a": {"job": job("a", "Completed"), "files": {"plan.json": plan("a")}, "chunks": {}}}
    sync = make_sync(store, worlds)
    cb = _callbacks(build_app(store, sync, mlflow_path="/mlflow"))
    # O job ainda não foi sincronizado: o link sincroniza só ele e abre.
    run_update, tabs, _frame = cb["open_from_url"](SimpleNamespace(query_params={"run": "a"}))
    assert run_update["value"] == "a" and tabs.selected == "run"
    run_update, tabs, frame = cb["open_from_url"](
        SimpleNamespace(query_params={"run": "a", "tab": "mlflow"})
    )
    assert tabs.selected == "mlflow" and store.record("a").run_id in frame["value"]


def cache_plan(name: str, for_job: str) -> dict:
    return {
        "kind": "model_cache",
        "job_name": name,
        "for_job": for_job,
        "model": {
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "commit": "c0ffee",
            "s3_uri": "s3://b/m/",
        },
        "tags": {"project": "atendimento"},
        "instance_type": "ml.m5.xlarge",
    }


def test_cache_job_shows_alone_then_joins_the_training_run(store):
    cache_name, train_name = "iu-model-cache-1", "qwen-1"
    worlds = {
        cache_name: {
            "job": job(cache_name, "InProgress", instance="ml.m5.xlarge"),
            "files": {"plan.json": cache_plan(cache_name, "qwen")},
            "chunks": {},
        }
    }
    sync = make_sync(store, worlds)
    sync.sync_all()
    rec = store.record(cache_name)
    page = run_page.body(rec)  # antes do treino: o cache aparece sozinho no studio
    assert "cache do modelo" in run_page.title(rec) and "Baixando" in page
    assert "Download do modelo do Hub" in page and "O treino" in page
    assert 'data-iu-job="iu-model-cache-1"' in runs_page.render(store.records())

    # Cache concluído e treino enviado com o nome do job de cache no plano.
    worlds[cache_name]["job"] = job(cache_name, "Completed", instance="ml.m5.xlarge")
    train_plan = {**plan(train_name), "cache_job_name": cache_name}
    worlds[train_name] = {"job": job(train_name), "files": {"plan.json": train_plan}, "chunks": {}}
    make_sync(store, worlds).sync_all()  # o bucket agora lista os dois
    train = store.record(train_name)
    info = train.tag_json("iu.cache")
    assert info["status"] == "Completed" and info["seconds"] == 600
    assert info["cost_usd"] == round(540 * 0.736 / 3600, 4)
    page = run_page.body(train)
    assert "Cache do modelo" in page and "Antes do treino, o modelo foi baixado" in page
    assert "do cache do modelo" in page  # o custo do cache entra no custo do run
    listed = runs_page.render(store.records())
    assert 'data-iu-job="qwen-1"' in listed and 'data-iu-job="iu-model-cache-1"' not in listed
    assert not store.record(cache_name).tags.get("iu.model_id")  # cache não vira Logged model


def test_playground_tab_compares_only_adapters(store):
    from test_deploy import FakeDeployEnv, entry

    from iu_ai_engineer.studio import playground_page
    from iu_ai_engineer.studio.app import build_app

    env = FakeDeployEnv(entry=entry())
    logged = []
    demo = build_app(store, None, deploy_env=env, log_playground=lambda *a: logged.append(a) or "t")
    cb = _callbacks(demo)
    name = env.entry["endpoint"]

    dd, status, base_col, send_btn, prompt, delete_btn = cb["reload"](None)
    assert dd["value"] == name and "pronto" in status and "lado a lado" in status
    assert base_col["visible"] and send_btn["interactive"] and delete_btn["visible"]

    cleared, ft, base = cb["send"](name, "oi", "", 64, 0.0, [], [])
    assert cleared == ""
    assert ft[-1]["content"] == "resposta do adapter" and base[-1]["content"] == "resposta do base"
    assert len(logged) == 1 and len(logged[0][3]) == 2
    # segunda pergunta: cada modelo recebe o próprio histórico
    cb["send"](name, "e agora?", "", 64, 0.0, ft, base)
    ft_call = [c for c in env.invokes if c[1].endswith("-ft")][-1]
    assert [m["content"] for m in ft_call[2]["messages"]] == [
        "oi",
        "resposta do adapter",
        "e agora?",
    ]

    env.entry = entry(comparable=False)
    status, base_col, *_ = cb["show"](name)
    assert not base_col["visible"] and "Só o modelo treinado" in status
    _, ft, base = cb["send"](name, "oi", "", 64, 0.0, [], [])
    assert ft and base == []

    env.entry = None
    assert "Nenhum endpoint" in playground_page.status_html(None)
    dd, status, *_ = cb["reload"](name)
    assert dd["value"] is None and "deploy" in status


def test_playground_history_drops_errors():
    from iu_ai_engineer.studio.playground_page import _plain

    hist = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "⚠️ erro: timeout"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "ok"},
    ]
    assert _plain(hist) == [
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "ok"},
    ]
