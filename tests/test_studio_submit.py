from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_plan import FakeEnv

from iu_ai_engineer.core.job_file import init_job, read_values
from iu_ai_engineer.core.plan import build_plan, render_plan
from iu_ai_engineer.studio import submit_form as sf
from iu_ai_engineer.studio.store import RunStore

ROLE = "arn:aws:iam::123456789012:role/sm"


@pytest.fixture(autouse=True)
def role(monkeypatch):
    monkeypatch.setenv("IU_AI_ENGINEER_EXECUTION_ROLE", ROLE)
    monkeypatch.delenv("IU_AI_ENGINEER_TRACKING_BUCKET", raising=False)


@pytest.fixture
def workdir(tmp_path) -> Path:
    init_job(
        tmp_path / "jobs" / "qwen",
        {"name": "qwen-suporte", "project": "atendimento", "train_data": "s3://b/d/train.jsonl"},
    )
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "job.yaml").write_text("name: nao-e-meu")
    (tmp_path / "outro.yaml").write_text("name: x")
    return tmp_path


def job_path(workdir: Path) -> Path:
    return workdir / "jobs" / "qwen" / "job.yaml"


def form_of(path: Path) -> dict:
    return sf.to_form(sf.effective(path))


# ---- arquivos -------------------------------------------------------------------------------


def test_find_job_files_skips_hidden_and_venvs(workdir):
    assert sf.find_job_files(workdir) == [job_path(workdir).resolve()]
    assert sf.job_label(job_path(workdir), workdir) == "jobs/qwen/job.yaml · qwen-suporte"
    assert sf.find_by_name(workdir, "qwen-suporte") == job_path(workdir).resolve()
    assert sf.find_by_name(workdir, "outro") is None


def test_find_job_files_ignores_package_template(monkeypatch, workdir):
    fake_pkg = workdir / "src" / "iu_ai_engineer"
    (fake_pkg / "templates" / "lora-sft").mkdir(parents=True)
    (fake_pkg / "templates" / "lora-sft" / "job.yaml").write_text("name: template")
    monkeypatch.setattr(sf, "_package_dir", lambda: fake_pkg.resolve())
    assert sf.find_job_files(workdir) == [job_path(workdir).resolve()]


def test_resolve_job_path_stays_inside_workdir(workdir, tmp_path_factory):
    assert sf.resolve_job_path(workdir, "jobs/qwen/job.yaml") == job_path(workdir).resolve()
    with pytest.raises(sf.FormError, match="job.yaml"):
        sf.resolve_job_path(workdir, "outro.yaml")
    outside = tmp_path_factory.mktemp("fora") / "job.yaml"
    outside.write_text("name: x")
    with pytest.raises(sf.FormError, match="fora da pasta"):
        sf.resolve_job_path(workdir, str(outside))


# ---- formulário -----------------------------------------------------------------------------


def test_form_round_trip_without_changes_writes_nothing(workdir):
    path = job_path(workdir)
    before = path.read_text()
    form = form_of(path)
    assert form["limits.max_run_seconds"] == 1.0  # horas na tela
    assert ["learning_rate", "0.0002"] in form["hyperparameters"]
    assert sf.save(path, form) == []
    assert path.read_text() == before


def test_save_writes_only_changes_and_keeps_comments(workdir):
    path = job_path(workdir)
    form = form_of(path)
    form["instance_type"] = "ml.g6.xlarge"
    form["limits.max_run_seconds"] = 2.5
    form["limits.use_spot"] = True
    form["validation_data"] = "s3://b/d/val.jsonl"
    hps = [row for row in form["hyperparameters"] if row[0] != "lora_alpha"]
    hps = [["learning_rate", "0.0001"] if r[0] == "learning_rate" else r for r in hps]
    form["hyperparameters"] = hps + [["warmup_ratio", "0.03"], ["", ""]]
    changes = sf.save(path, form)
    keys = {k for k, _, _ in changes}
    assert keys == {
        "instance_type",
        "limits.max_run_seconds",
        "limits.use_spot",
        "validation_data",
        "hyperparameters.learning_rate",
        "hyperparameters.warmup_ratio",
        "hyperparameters.lora_alpha",
    }
    data = read_values(path)
    assert data["limits"]["max_run_seconds"] == 9000
    assert data["hyperparameters"]["learning_rate"] == 0.0001
    assert "lora_alpha" not in data["hyperparameters"]
    text = path.read_text()
    assert "# sft-lora (16 bits) ou sft-qlora" in text  # comentários preservados
    # Esvaziar um campo opcional remove a chave do arquivo.
    form = form_of(path)
    form["validation_data"] = ""
    assert sf.save(path, form) == [("validation_data", "s3://b/d/val.jsonl", None)]
    assert "validation_data" not in read_values(path)


def test_save_validates_before_writing(workdir):
    path = job_path(workdir)
    before = path.read_text()
    form = form_of(path)
    form["instance_type"] = "g5.xlarge"
    with pytest.raises(sf.FormError, match="instance_type"):
        sf.save(path, form)
    form = form_of(path)
    form["name"] = ""
    with pytest.raises(sf.FormError, match="Nome do job"):
        sf.save(path, form)
    form = form_of(path)
    form["hyperparameters"] = [["a.b", "1"]]
    with pytest.raises(sf.FormError, match="sem pontos"):
        sf.save(path, form)
    assert path.read_text() == before


def test_invalid_file_still_loads_with_error(workdir):
    path = job_path(workdir)
    path.write_text(path.read_text().replace("ml.g5.xlarge", "g5"))
    data = sf.effective(path)
    assert "instance_type" in data["_error"]
    form = sf.to_form(data)
    form["instance_type"] = "ml.g5.xlarge"
    sf.save(path, form)
    assert sf.effective(path)["_error"] is None


def test_hp_rows_accepts_dataframe():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame([["epochs", "2"], ["flag", "true"]], columns=["chave", "valor"])
    assert sf.hp_rows(df) == {"epochs": 2, "flag": True}


# ---- plano e submissão ----------------------------------------------------------------------


def test_plan_html_ready_and_blocked(workdir):
    path = job_path(workdir)
    spec = sf.JobSpec.model_validate(read_values(path))
    plan = build_plan(spec, FakeEnv(), cli_bucket="b", job_dir=path.parent)
    html = sf.plan_html(plan, render_plan(plan))
    assert "Plano pronto" in html and plan.hash in html and "US$ 1.41/h" in html
    blocked = build_plan(spec, FakeEnv(prices={}), cli_bucket=None, job_dir=path.parent)
    assert not blocked.ready
    assert "bloqueios" in sf.plan_html(blocked, render_plan(blocked))


def wait_done(sub, timeout=5.0):
    end = time.time() + timeout
    while sub.active and time.time() < end:
        time.sleep(0.02)


def test_start_submission_success_and_failure(workdir):
    path = job_path(workdir)
    spec = sf.JobSpec.model_validate(read_values(path))
    plan = build_plan(spec, FakeEnv(), cli_bucket="b", job_dir=path.parent)
    seen = {}

    def ok(spec, plan, job_dir, env, **kw):
        seen.update(kw)
        kw["log"]("Enviando o dataset...")
        return SimpleNamespace(job_name="qwen-suporte-001", cache_job_name=None)

    done = []
    sub = sf.start_submission(path, spec, plan, FakeEnv(), ok, on_done=done.append)
    wait_done(sub)
    assert sub.status == "enviado" and sub.job_name == "qwen-suporte-001"
    assert done == ["qwen-suporte-001"]
    assert seen["wait_cache"] is True and seen["interactive_upload"] is True
    assert "Treino enviado" in sf.submission_html(sub)

    def boom(*a, **k):
        raise RuntimeError("AccessDenied")

    sub = sf.start_submission(path, spec, plan, FakeEnv(), boom)
    wait_done(sub)
    assert sub.status == "erro" and "AccessDenied" in sf.submission_html(sub)


# ---- tela (callbacks) -----------------------------------------------------------------------


def _callbacks(demo) -> dict:
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    return {f.fn.__name__: f.fn for f in fns if f.fn}


def test_submit_tab_review_then_submit_with_same_hash(workdir, tmp_path):
    from iu_ai_engineer.studio.app import build_app

    submitted = []

    def fake_submit(spec, plan, job_dir, env, **kw):
        submitted.append(plan.hash)
        return SimpleNamespace(job_name=f"{spec.name}-001", cache_job_name=None)

    demo = build_app(
        RunStore(tmp_path / "home"),
        None,
        submit={
            "workdir": workdir,
            "plan_env": FakeEnv,
            "submit": fake_submit,
            "bucket": "b",
        },
    )
    cb = _callbacks(demo)
    path = str(job_path(workdir).resolve())

    loaded = cb["load"](path)
    keys = list(sf.KEYS)
    values = [u["value"] for u in loaded[1 : 1 + len(keys) + 1]]
    assert values[keys.index("name")] == "qwen-suporte"

    values[keys.index("instance_type")] = "ml.m5.xlarge"
    html, reviewed, confirm, submit_btn = cb["save_and_review"](path, *values)
    assert "ml.m5.xlarge" in Path(path).read_text()
    assert reviewed["hash"] and confirm["interactive"] and "Gravado no job.yaml" in html

    # Arquivo editado por fora depois da revisão: a submissão é recusada.
    Path(path).write_text(Path(path).read_text().replace("max_cost_usd: 10", "max_cost_usd: 12"))
    out = cb["do_submit"](True, reviewed)
    assert out[2] is None and submitted == []

    loaded = cb["load"](path)
    values = [u["value"] for u in loaded[1 : 1 + len(keys) + 1]]
    html, reviewed, *_ = cb["save_and_review"](path, *values)
    _, _, key, timer = cb["do_submit"](True, reviewed)
    assert key and timer["active"]
    for _ in range(100):
        sub_html, timer, open_btn = cb["poll"](key)
        if not timer["active"]:
            break
        time.sleep(0.02)
    assert "Treino enviado: qwen-suporte-001" in sub_html and open_btn["visible"]
    assert submitted == [reviewed["hash"]]

    # Sem confirmação, nada sai.
    assert cb["do_submit"](False, reviewed)[2] is None


def test_submit_tab_requires_choice_and_reports_errors(workdir, tmp_path):
    from iu_ai_engineer.studio.app import build_app

    demo = build_app(
        RunStore(tmp_path / "home"),
        None,
        submit={"workdir": workdir, "plan_env": FakeEnv, "submit": None, "bucket": "b"},
    )
    cb = _callbacks(demo)
    assert "Escolha um job.yaml" in cb["load"](None)[0]
    path = str(job_path(workdir).resolve())
    values = [u["value"] for u in cb["load"](path)[1 : 1 + len(sf.KEYS) + 1]]
    values[list(sf.KEYS).index("instance_type")] = "g5"
    html, reviewed, confirm, _ = cb["save_and_review"](path, *values)
    assert "inválido" in html and reviewed is None and not confirm["interactive"]


def test_size_callback_suggests_instance(workdir, tmp_path, monkeypatch):
    from iu_ai_engineer.core import sizing_report
    from iu_ai_engineer.studio.app import build_app

    monkeypatch.setattr(
        sizing_report,
        "size_job",
        lambda *a, **k: {"recommendation": {"instance_type": "ml.g6.xlarge", "reasons": []}},
    )
    monkeypatch.setattr(sizing_report, "render_sizing", lambda report: "Recomendação: ml.g6.xlarge")
    demo = build_app(
        RunStore(tmp_path / "home"),
        None,
        submit={"workdir": workdir, "plan_env": FakeEnv, "submit": None, "bucket": "b"},
    )
    cb = _callbacks(demo)
    html, button, rec = cb["size"](str(job_path(workdir).resolve()), "custo")
    assert "ml.g6.xlarge" in html and button["visible"] and rec == "ml.g6.xlarge"


def test_links_submit_url_and_studio_check(workdir, monkeypatch):
    import json

    from typer.testing import CliRunner

    from iu_ai_engineer.cli.main import app
    from iu_ai_engineer.studio import links

    url = links.submit_url("/x/jobs/qwen/job.yaml")
    assert url.startswith("http://127.0.0.1:7860/?tab=submit&job=")
    monkeypatch.setattr(links, "probe", lambda *a, **k: {"app": links.APP_ID, "bucket": "b"})
    result = CliRunner().invoke(
        app, ["--json", "studio", "--check", "--job-file", str(job_path(workdir))]
    )
    data = json.loads(result.output)
    assert data["studio"]["submit_url"].endswith("job.yaml")
