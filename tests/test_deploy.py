from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest
from typer.testing import CliRunner

from iu_ai_engineer.aws import reaper, reaper_lambda
from iu_ai_engineer.aws.endpoint import describe_endpoint_entry, run_from_aws
from iu_ai_engineer.cli import main as cli
from iu_ai_engineer.core import playground
from iu_ai_engineer.core.deploy_plan import (
    DeployRun,
    build_deploy_plan,
    choose_instance,
    lora_rank,
    render_deploy_plan,
    resource_names,
)
from iu_ai_engineer.core.plan import Identity, Price

runner = CliRunner()
JOB = "qwen-lora-2026-12-05-10-00-00-000"
GIB = 1024**3


def make_run(**overrides) -> DeployRun:
    data = {
        "job_name": JOB,
        "status": "Completed",
        "project": "demo",
        "task": "sft-lora",
        "region": "us-east-1",
        "bucket": "b",
        "execution_role": "arn:aws:iam::123456789012:role/sm",
        "base_model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "base_model_commit": "a" * 40,
        "base_model_s3": "s3://b/models/huggingface/Qwen/Qwen2.5-0.5B-Instruct/" + "a" * 40 + "/",
        "base_model_bytes": 1 * GIB,
        "adapter_uri": f"s3://b/sagemaker/{JOB}/output/model.tar.gz",
        "lora_r": 16,
    }
    data.update(overrides)
    return DeployRun(**data)


class FakeDeployEnv:
    def __init__(self, run: DeployRun | None = None, **kw):
        self.run = run if run is not None else make_run()
        self.missing: set[str] = kw.get("missing", set())
        self.reaper = kw.get("reaper", {"installed": True, "outdated": False})
        self.status: str | None = kw.get("status")
        self.steps: list[dict] = kw.get("steps", [{"status": "deployed", "stage": "ready"}])
        self.step_calls = 0
        self.teardown_steps = kw.get(
            "teardown_steps", [{"status": "deleted", "pending": [], "removed": ["endpoint/x"]}]
        )
        self.invokes: list[tuple] = []
        self.touched: list[str] = []
        self.entry = kw.get("entry")

    def identity(self):
        return Identity(ok=True, account="123456789012", arn="arn:x", region="us-east-1")

    def deploy_run(self, job_name):
        return self.run if job_name == JOB else None

    def exists(self, uri):
        return uri not in self.missing

    def size_of(self, uri):
        return 2 * GIB

    def hosting_price(self, instance_type, region):
        return Price(usd_per_hour=1.0, source="fake")

    def reaper_status(self):
        return self.reaper

    def endpoint_status(self, name):
        return self.status

    def deploy_step(self, plan):
        step = self.steps[min(self.step_calls, len(self.steps) - 1)]
        self.step_calls += 1
        return {
            "endpoint": plan.names["endpoint"],
            "stage_label": "Etapa",
            "stage_elapsed_seconds": 30,
            **step,
        }

    def endpoint_entry(self, name):
        return self.entry

    def invoke(self, endpoint, component, body):
        self.invokes.append((endpoint, component, body))
        text = "resposta do adapter" if component.endswith("-ft") else "resposta do base"
        return {
            "raw": json.dumps({"choices": [{"message": {"content": text}}], "usage": {"x": 1}}),
            "latency_ms": 12,
        }

    def touch(self, endpoint):
        self.touched.append(endpoint)

    def teardown_step(self, endpoint):
        return {"endpoint": endpoint, **self.teardown_steps.pop(0)}

    def list_endpoints(self):
        return [self.entry] if self.entry else []


def entry(comparable=True, status="InService"):
    name = resource_names(JOB)["endpoint"]
    return {
        "endpoint": name,
        "status": status,
        "job_name": JOB,
        "project": "demo",
        "instance_type": "ml.g6.xlarge",
        "comparable": comparable,
        "components": {
            "base": f"{name}-base",
            "finetuned": f"{name}-ft" if comparable else f"{name}-base",
        },
        "ttl": {"expires_in_seconds": 3000, "reason": "inatividade"},
        "cost_so_far_usd": 0.5,
    }


# ---- plano ---------------------------------------------------------------------------------


def test_resource_names_fit_sagemaker_limits():
    long_job = "x" * 63
    names = resource_names(long_job)
    assert all(len(v) <= 63 for v in names.values())
    assert names["model"] == names["endpoint"] == names["endpoint_config"]
    assert names["base_component"].endswith("-base")
    assert names["adapter_component"].endswith("-ft")
    assert resource_names("x" * 62 + "y")["endpoint"] != names["endpoint"]


def test_instance_choice_by_model_size():
    assert choose_instance(1 * GIB)[0] == "ml.g6.xlarge"
    assert choose_instance(30 * GIB)[0] == "ml.g6e.xlarge"
    big, tp, _ = choose_instance(60 * GIB)
    assert big == "ml.g6.12xlarge" and tp == 4
    assert choose_instance(10_000 * GIB)[0] is None


def test_lora_rank_rounds_up():
    assert lora_rank(None) == 16
    assert lora_rank(8) == 16
    assert lora_rank(48) == 64


def test_plan_ready_for_adapter_with_comparison():
    plan = build_deploy_plan(JOB, FakeDeployEnv())
    assert plan.ready, plan.violations
    assert plan.kind == "adapter" and plan.comparable
    assert plan.instance_type == "ml.g6.xlarge"
    assert plan.env["HF_MODEL_ID"].startswith("s3://b/models/huggingface/")
    assert plan.env["OPTION_ENABLE_LORA"] == "true"
    assert plan.env["OPTION_MAX_LORA_RANK"] == "16"
    assert plan.image["uri"].endswith(f"djl-inference:{plan.image['tag']}")
    assert plan.worst_case_usd == 8.0
    assert plan.tags["iu:ttl-idle-seconds"] == "3600"
    text = render_deploy_plan(plan)
    assert "lado a lado" in text and plan.hash in text


def test_plan_hash_is_stable_and_ignores_endpoint_state():
    a = build_deploy_plan(JOB, FakeDeployEnv())
    b = build_deploy_plan(JOB, FakeDeployEnv(status="Creating"))
    assert a.hash == b.hash
    c = build_deploy_plan(JOB, FakeDeployEnv(), instance_type="ml.g5.xlarge")
    assert c.hash != a.hash


def test_plan_blocks_without_reaper():
    plan = build_deploy_plan(JOB, FakeDeployEnv(reaper={"installed": False}))
    assert not plan.ready
    codes = [v["code"] for v in plan.violations]
    assert codes == ["reaper_missing"]
    assert "reaper install" in plan.violations[0]["fix"]


@pytest.mark.parametrize(
    ("run", "code"),
    [
        (make_run(status="InProgress"), "job_not_completed"),
        (make_run(adapter_uri=None), "no_model_artifacts"),
        (make_run(execution_role=None), "execution_role"),
    ],
)
def test_plan_violations(run, code):
    plan = build_deploy_plan(JOB, FakeDeployEnv(run))
    assert code in [v["code"] for v in plan.violations]


def test_plan_base_model_deleted_from_cache():
    run = make_run()
    plan = build_deploy_plan(JOB, FakeDeployEnv(run, missing={run.base_model_s3}))
    violation = next(v for v in plan.violations if v["code"] == "base_model_missing")
    assert "models cache Qwen/Qwen2.5-0.5B-Instruct" in violation["fix"]


def test_plan_unknown_job():
    plan = build_deploy_plan("outro-job", FakeDeployEnv())
    assert [v["code"] for v in plan.violations][0] == "job_not_found"


def test_plan_qlora_note_and_hub_fallback():
    run = make_run(task="sft-qlora", base_model_s3=None, base_model_bytes=None)
    plan = build_deploy_plan(JOB, FakeDeployEnv(run))
    assert plan.ready
    assert plan.env["HF_MODEL_ID"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert any("QLoRA" in w for w in plan.warnings)
    assert any("Hugging Face Hub" in w for w in plan.warnings)


def test_plan_full_finetuning_is_not_comparable():
    plan = build_deploy_plan(JOB, FakeDeployEnv(make_run(task="full-ft")))
    assert plan.kind == "full" and not plan.comparable
    assert "OPTION_ENABLE_LORA" not in plan.env
    assert "task_sem_deploy" in [v["code"] for v in plan.violations]


def test_plan_instance_override_too_small():
    run = make_run(base_model_bytes=40 * GIB)
    plan = build_deploy_plan(JOB, FakeDeployEnv(run), instance_type="ml.g5.xlarge")
    assert "instance_too_small" in [v["code"] for v in plan.violations]


def test_run_from_aws_reads_plan_json():
    job = {
        "TrainingJobName": JOB,
        "TrainingJobStatus": "Completed",
        "RoleArn": "arn:aws:iam::1:role/sm",
        "Environment": {"IU_AI_ENGINEER_TRACKING_BUCKET": "b", "IU_TASK": "sft-qlora"},
        "ModelArtifacts": {"S3ModelArtifacts": "s3://b/out/model.tar.gz"},
    }
    record = {
        "config": {
            "region": "us-east-1",
            "spec": {"task": "sft-qlora", "project": "p", "hyperparameters": {"lora_r": 32}},
        },
        "model": {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "commit": "c" * 40,
            "cache": "hit",
            "s3_uri": "s3://b/models/x/",
            "total_bytes": 123,
        },
        "tags": {"project": "p"},
    }
    run = run_from_aws(job, record)
    assert run.task == "sft-qlora" and run.lora_r == 32 and run.project == "p"
    assert run.base_model_s3 == "s3://b/models/x/" and run.base_model_bytes == 123
    assert run.adapter_uri == "s3://b/out/model.tar.gz"
    assert run_from_aws({**job, "Environment": {}}, None).task is None


# ---- CLI -----------------------------------------------------------------------------------


@pytest.fixture
def env(monkeypatch):
    fake = FakeDeployEnv()
    monkeypatch.setattr(cli, "_deploy_env", lambda profile, region: fake)
    logged: list = []
    monkeypatch.setattr(
        cli,
        "_log_playground",
        lambda job, project, req, res: logged.append((job, req, res)) or "t1",
    )
    from iu_ai_engineer.studio import links

    monkeypatch.setattr(links, "probe", lambda *a, **k: None)
    fake.logged = logged
    return fake


def test_deploy_without_yes_only_shows_plan(env):
    result = runner.invoke(cli.app, ["--json", "deploy", JOB])
    data = json.loads(result.output)
    assert result.exit_code == 0 and data["deployed"] is False
    assert env.step_calls == 0


def test_deploy_requires_plan_hash(env):
    result = runner.invoke(cli.app, ["--json", "deploy", JOB, "--yes"])
    assert result.exit_code == 1
    assert json.loads(result.output)["error"] == "plan_hash_mismatch"
    assert env.step_calls == 0


def test_deploy_pending_then_deployed(env):
    env.steps = [{"status": "deploy_pending", "stage": "endpoint", "started_now": True}]
    plan = json.loads(runner.invoke(cli.app, ["--json", "deploy", JOB]).output)["plan"]
    args = ["--json", "deploy", JOB, "--yes", "--plan-hash", plan["hash"]]
    first = json.loads(runner.invoke(cli.app, args).output)
    assert first["status"] == "deploy_pending" and first["deployed"] is False
    assert "Repita" in first["next"]
    assert first["studio"]["playground_url"].endswith(f"endpoint={plan['names']['endpoint']}")
    env.steps = [{"status": "deployed", "stage": "ready"}]
    env.step_calls = 0
    second = json.loads(runner.invoke(cli.app, args).output)
    assert second["deployed"] is True and second["comparable"] is True


def test_deploy_blocked_without_reaper(env):
    env.reaper = {"installed": False}
    result = runner.invoke(cli.app, ["--json", "deploy", JOB])
    data = json.loads(result.output)
    assert result.exit_code == 1 and data["error"] == "plan_blocked"


def test_deploy_failed_suggests_teardown(env):
    env.steps = [{"status": "failed", "stage": "base", "failure_reason": "OOM"}]
    plan = json.loads(runner.invoke(cli.app, ["--json", "deploy", JOB]).output)["plan"]
    result = runner.invoke(cli.app, ["--json", "deploy", JOB, "--yes", "--plan-hash", plan["hash"]])
    data = json.loads(result.output)
    assert result.exit_code == 1 and data["error"] == "deploy_failed"
    assert data["failure_reason"] == "OOM"


def test_invoke_compare_calls_both_and_logs_trace(env):
    env.entry = entry()
    result = runner.invoke(cli.app, ["--json", "invoke", env.entry["endpoint"], "oi", "--compare"])
    data = json.loads(result.output)
    assert result.exit_code == 0, result.output
    texts = {r["variant"]: r["text"] for r in data["results"]}
    assert texts == {"modelo treinado": "resposta do adapter", "modelo base": "resposta do base"}
    assert env.touched == [env.entry["endpoint"]]
    assert data["mlflow_trace_id"] == "t1"
    job, request, _ = env.logged[0]
    assert job == JOB and request["messages"][-1] == {"role": "user", "content": "oi"}


def test_invoke_compare_unavailable_for_full_model(env):
    env.entry = entry(comparable=False)
    result = runner.invoke(cli.app, ["--json", "invoke", env.entry["endpoint"], "oi", "--compare"])
    assert json.loads(result.output)["error"] == "compare_unavailable"


def test_invoke_endpoint_not_ready_or_missing(env):
    env.entry = entry(status="Creating")
    result = runner.invoke(cli.app, ["--json", "invoke", "iu-x", "oi"])
    assert json.loads(result.output)["error"] == "endpoint_not_ready"
    env.entry = None
    result = runner.invoke(cli.app, ["--json", "invoke", "iu-x", "oi"])
    assert json.loads(result.output)["error"] == "endpoint_not_found"


def test_teardown_needs_yes_and_repeats_until_deleted(env):
    env.entry = entry()
    name = env.entry["endpoint"]
    shown = json.loads(runner.invoke(cli.app, ["--json", "teardown", name]).output)
    assert shown["deleted"] is False and len(env.teardown_steps) == 1
    env.teardown_steps = [
        {"status": "teardown_pending", "pending": ["endpoint/x"], "removed": ["endpoint/x"]},
        {"status": "deleted", "pending": [], "removed": ["model/x"]},
    ]
    first = json.loads(runner.invoke(cli.app, ["--json", "teardown", name, "--yes"]).output)
    assert first["status"] == "teardown_pending"
    second = json.loads(runner.invoke(cli.app, ["--json", "teardown", name, "--yes"]).output)
    assert second["deleted"] is True


def test_endpoints_list(env):
    env.entry = entry()
    data = json.loads(runner.invoke(cli.app, ["--json", "endpoints", "list"]).output)
    assert data["endpoints"][0]["endpoint"] == env.entry["endpoint"]


# ---- playground ----------------------------------------------------------------------------


def test_parse_response_formats():
    chat = json.dumps({"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]})
    assert playground.parse_response(chat)["text"] == "a"
    assert playground.parse_response('{"generated_text": "b"}')["text"] == "b"
    assert playground.parse_response('[{"generated_text": "c"}]')["text"] == "c"
    assert playground.parse_response("texto puro")["text"] == "texto puro"


def test_variants_only_compare_for_adapters():
    assert len(playground.variants_for(entry(), compare=True)) == 2
    assert len(playground.variants_for(entry(comparable=False), compare=True)) == 1
    assert playground.variants_for(entry(), base_only=True)[0][0] == playground.BASE


def test_messages_with_system_and_history():
    msgs = playground.messages("q", "sys", [{"role": "user", "content": "a"}])
    assert [m["role"] for m in msgs] == ["system", "user", "user"]


# ---- reaper --------------------------------------------------------------------------------


NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def test_ttl_idle_and_max():
    created = NOW - timedelta(hours=2)
    tags = {"iu:ttl-idle-seconds": "3600", "iu:ttl-max-seconds": "28800"}
    assert ttl_expired(tags, created) is True  # 2 h sem uso
    tags[reaper_lambda.TAG_LAST] = (NOW - timedelta(minutes=10)).isoformat()
    status = reaper_lambda.ttl_status(tags, created, NOW)
    assert not status["expired"] and status["reason"] == "inatividade"
    assert status["expires_in_seconds"] == 50 * 60
    old = NOW - timedelta(hours=9)
    status = reaper_lambda.ttl_status(tags, old, NOW)
    assert status["expired"] and status["reason"] == "tempo de vida"


def ttl_expired(tags, created):
    return reaper_lambda.ttl_status(tags, created, NOW)["expired"]


class FakeSM:
    def __init__(self, endpoints, components=None, tags=None):
        self.endpoints = endpoints
        self.components = components or {}
        self.tag_map = tags or {}
        self.deleted: list[str] = []

    def list_endpoints(self, **kw):
        return {"Endpoints": list(self.endpoints.values())}

    def list_endpoint_configs(self, **kw):
        return {"EndpointConfigs": []}

    def list_tags(self, ResourceArn):
        return {"Tags": [{"Key": k, "Value": v} for k, v in self.tag_map[ResourceArn].items()]}

    def list_inference_components(self, EndpointNameEquals, **kw):
        return {"InferenceComponents": self.components.get(EndpointNameEquals, [])}

    def delete_inference_component(self, InferenceComponentName):
        self.deleted.append(f"ic/{InferenceComponentName}")

    def describe_endpoint(self, EndpointName):
        if EndpointName not in self.endpoints:
            raise Exception("ValidationException: Could not find endpoint")
        return self.endpoints[EndpointName]

    def delete_endpoint(self, EndpointName):
        self.deleted.append(f"endpoint/{EndpointName}")

    def delete_endpoint_config(self, EndpointConfigName):
        self.deleted.append(f"config/{EndpointConfigName}")

    def delete_model(self, ModelName):
        self.deleted.append(f"model/{ModelName}")


class FakeCW:
    def get_metric_statistics(self, **kw):
        return {"Datapoints": []}


def _ep(name, status="InService", created=None):
    return {
        "EndpointName": name,
        "EndpointArn": f"arn:{name}",
        "EndpointStatus": status,
        "CreationTime": created or NOW - timedelta(hours=2),
    }


def test_reap_deletes_components_first_and_keeps_fresh_ones():
    sm = FakeSM(
        {
            "iu-velho": _ep("iu-velho"),
            "iu-novo": _ep("iu-novo", created=NOW),
            "outro": _ep("outro"),
        },
        components={
            "iu-velho": [
                {
                    "InferenceComponentName": "iu-velho-base",
                    "InferenceComponentStatus": "InService",
                },
                {"InferenceComponentName": "iu-velho-ft", "InferenceComponentStatus": "InService"},
            ]
        },
        tags={
            "arn:iu-velho": {"iu-ai-engineer": "0.1"},
            "arn:iu-novo": {"iu-ai-engineer": "0.1"},
            "arn:outro": {},
        },
    )
    result = reaper_lambda.reap(sm, FakeCW(), NOW)
    assert sm.deleted == ["ic/iu-velho-ft", "ic/iu-velho-base"]
    assert result["actions"][0]["pending"]  # endpoint fica para a próxima execução
    assert [k["endpoint"] for k in result["kept"]] == ["iu-novo"]


def test_reap_failed_endpoint_and_dry_run():
    sm = FakeSM(
        {"iu-falhou": _ep("iu-falhou", status="Failed", created=NOW)},
        tags={"arn:iu-falhou": {"iu-ai-engineer": "0.1"}},
    )
    dry = reaper_lambda.reap(sm, FakeCW(), NOW, dry_run=True)
    assert dry["actions"][0]["reason"] == "endpoint em Failed" and sm.deleted == []
    reaper_lambda.reap(sm, FakeCW(), NOW)
    assert sm.deleted == ["endpoint/iu-falhou"]


def test_delete_resources_after_endpoint_is_gone():
    sm = FakeSM({})
    step = reaper_lambda.delete_endpoint_resources(sm, "iu-x")
    assert step["pending"] == [] and sm.deleted == ["config/iu-x", "model/iu-x"]


def test_reaper_zip_has_only_the_lambda_module():
    data = reaper.lambda_zip()
    names = zipfile.ZipFile(BytesIO(data)).namelist()
    assert names == ["reaper_lambda.py"]
    assert reaper.code_sha256(data) == reaper.code_sha256(reaper.lambda_zip())  # determinístico


def test_reaper_policy_only_deletes_iu_resources():
    policy = reaper.role_policy("123456789012", "us-east-1")
    delete = next(s for s in policy["Statement"] if "sagemaker:DeleteEndpoint" in s["Action"])
    assert all(":endpoint" in r or "/iu-*" in r for r in delete["Resource"])
    assert all(r.endswith("/iu-*") for r in delete["Resource"])


def test_endpoint_entry_cost_and_ttl():
    now = NOW
    ep = _ep("iu-x", created=now - timedelta(hours=1))
    tags = {
        "iu-ai-engineer": "0.1",
        "iu:kind": "adapter",
        "iu:usd-per-hour": "1.5",
        "iu:job": JOB,
        reaper_lambda.TAG_CREATED: (now - timedelta(hours=1)).isoformat(),
        reaper_lambda.TAG_LAST: (now - timedelta(minutes=5)).isoformat(),
    }
    e = describe_endpoint_entry(ep, tags, now)
    assert e["cost_so_far_usd"] == 1.5 and e["comparable"]
    assert e["components"]["finetuned"] == "iu-x-ft"
    assert e["ttl"]["expires_in_seconds"] == 55 * 60


# ---- traces no MLflow ----------------------------------------------------------------------


def test_log_playground_links_trace_to_run(tmp_path):
    from iu_ai_engineer.studio.store import RunStore

    store = RunStore(tmp_path)
    run_id = store.create_run(JOB, "demo", None)
    request = {"endpoint": "iu-x", "messages": [{"role": "user", "content": "oi"}]}
    results = [
        {"variant": "modelo treinado", "component": "iu-x-ft", "text": "a", "latency_ms": 5},
        {"variant": "modelo base", "component": "iu-x-base", "text": "b", "latency_ms": 7},
    ]
    trace_id = store.log_playground(JOB, "demo", request, results)
    trace = store.client.get_trace(trace_id)
    assert trace.info.tags["iu.job_name"] == JOB
    assert {s.name for s in trace.data.spans} == {"playground", "modelo treinado", "modelo base"}
    exp = store.experiment_id("demo")
    linked = store.client.search_traces(locations=[exp], run_id=run_id)
    assert [t.info.trace_id for t in linked] == [trace_id]
    # Run reconstruído pelo sync: os traces voltam a ser ligados ao run novo.
    store.delete_run(run_id)
    new_id = store.create_run(JOB, "demo", None)
    assert store.relink_traces(JOB, new_id, exp) == 1
    assert [
        t.info.trace_id for t in store.client.search_traces(locations=[exp], run_id=new_id)
    ] == [trace_id]
