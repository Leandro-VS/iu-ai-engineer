from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta

from typer.testing import CliRunner

from iu_ai_engineer.aws.monitor import (
    RunReader,
    billable_so_far,
    report,
    report_lines,
    snapshot,
)
from iu_ai_engineer.cli import main as cli

T0 = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def running_job() -> dict:
    return {
        "TrainingJobName": "qwen-lora-1",
        "TrainingJobStatus": "InProgress",
        "SecondaryStatus": "Training",
        "CreationTime": at(0),
        "ResourceConfig": {"InstanceType": "ml.g4dn.xlarge", "InstanceCount": 1},
        "Environment": {"IU_AI_ENGINEER_TRACKING_BUCKET": "b"},
        "SecondaryStatusTransitions": [
            {"Status": "Starting", "StartTime": at(0), "EndTime": at(1)},
            {"Status": "Pending", "StartTime": at(1), "EndTime": at(5)},
            {"Status": "Downloading", "StartTime": at(5), "EndTime": at(9)},
            {"Status": "Training", "StartTime": at(9)},
        ],
    }


def finished_job() -> dict:
    job = running_job()
    job.update(
        TrainingJobStatus="Completed",
        SecondaryStatus="Completed",
        TrainingEndTime=at(12),
        BillableTimeInSeconds=400,
    )
    job["SecondaryStatusTransitions"][-1]["EndTime"] = at(11)
    job["SecondaryStatusTransitions"].append(
        {"Status": "Uploading", "StartTime": at(11), "EndTime": at(12)}
    )
    return job


LINES = [
    {"step": 5, "epoch": 0.1, "metrics": {"loss": 2.0, "learning_rate": 1e-4}},
    {"step": 10, "epoch": 0.2, "metrics": {"loss": 1.0, "grad_norm": 0.5}},
    {"step": 10, "epoch": 0.2, "metrics": {"train_loss": 1.5, "train_runtime": 20}},
]


def test_billable_so_far_skips_waiting_phases():
    # Downloading (4 min) + Training até agora (2 min); Starting e Pending não contam.
    assert billable_so_far(running_job(), at(11)) == 6 * 60
    assert billable_so_far(finished_job(), at(30)) == 400


def test_snapshot_while_training():
    snap = snapshot(running_job(), {"max_steps": 150, "phase": "training"}, LINES, 0.736, at(11))
    assert snap["phase_label"] == "Treinando"
    assert snap["step"] == 10 and snap["max_steps"] == 150
    assert snap["metrics"] == {"loss": 1.0, "grad_norm": 0.5}  # ignora o log final do Trainer
    assert snap["cost_usd"] == round(0.736 * 360 / 3600, 4)
    assert not snap["terminal"] and not snap["cost_is_final"]


def test_report_lines_skip_zero_segments():
    data = report(finished_job(), None, 0.736, "price-list-api")
    text = "\n".join(report_lines(data))
    assert "Faturado pela AWS" in text
    assert "US$ 0.0818" in text
    assert "Provisionamento" in text  # 1 min
    data["segments"].append({"key": "x", "label": "Fase vazia", "seconds": 0})
    assert "Fase vazia" not in "\n".join(report_lines(data))


class FakeS3:
    def __init__(self, objects: dict[str, str]):
        self.objects = objects

    def list_objects_v2(self, Bucket, Prefix, StartAfter=None):  # noqa: N803
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        keys = [k for k in keys if StartAfter is None or k > StartAfter]
        return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}

    def get_object(self, Bucket, Key):  # noqa: N803
        if Key not in self.objects:
            err = Exception("missing")
            err.response = {"Error": {"Code": "NoSuchKey"}}
            raise err
        return {"Body": io.BytesIO(self.objects[Key].encode())}


class FakeSession:
    def __init__(self, s3, sm=None):
        self.clients = {"s3": s3, "sagemaker": sm, "logs": None}
        self.region_name = "us-east-1"

    def client(self, name):
        return self.clients[name]


def test_reader_reads_only_new_chunks():
    s3 = FakeS3({"runs/j/metrics/00000001.jsonl": json.dumps(LINES[0]) + "\n"})
    reader = RunReader(FakeSession(s3), "j", bucket="b")
    assert len(reader.poll_metrics()) == 1
    s3.objects["runs/j/metrics/00000002.jsonl"] = json.dumps(LINES[1]) + "\n"
    assert [line["step"] for line in reader.poll_metrics()] == [10]
    assert len(reader.metrics) == 2
    assert reader.read_json("status.json") is None


class FakeReader:
    def __init__(self, job, objects):
        self.job = job
        self.objects = objects
        self.metrics: list[dict] = []
        self.bucket = "b"

    def describe(self):
        return self.job

    def poll_metrics(self):
        self.metrics = list(LINES)
        return self.metrics

    def read_json(self, name):
        return self.objects.get(name)

    def logs(self, tail):
        return [{"timestamp": 1_764_374_400_000, "message": "epoch 1 done\n"}]


def test_status_cli_completed_job_shows_report(monkeypatch):
    reader = FakeReader(finished_job(), {"eval/summary.json": {"mean_train_loss": 0.42}})
    monkeypatch.setattr(cli, "_run_reader", lambda *a: (reader, None))
    monkeypatch.setattr(cli, "_price", lambda session, it: (0.736, "fake"))
    result = CliRunner().invoke(cli.app, ["--json", "status", "qwen-lora-1"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["job"]["status"] == "Completed"
    assert data["report"]["cost"]["usd"] == round(0.736 * 400 / 3600, 4)

    human = CliRunner().invoke(cli.app, ["status", "qwen-lora-1"]).output
    assert "Concluído" in human and "Loss média do treino: 0.4200" in human


def test_metrics_and_logs_cli(monkeypatch):
    reader = FakeReader(running_job(), {"status.json": {"phase": "training"}})
    monkeypatch.setattr(cli, "_run_reader", lambda *a: (reader, None))
    out = CliRunner().invoke(cli.app, ["metrics", "qwen-lora-1", "--tail", "2"]).output
    assert "3 linhas de métricas" in out and "passo    10" in out
    out = CliRunner().invoke(cli.app, ["logs", "qwen-lora-1"]).output
    assert "epoch 1 done" in out


def test_report_shows_available_warm_pool():
    job = finished_job()
    job["WarmPoolStatus"] = {"Status": "Available", "ResourceRetainedBillableTimeInSeconds": 600}
    data = report(job, None, 0.736, "fake")
    assert data["warm_pool"]["retained_usd"] == round(0.736 * 600 / 3600, 4)
    text = "\n".join(report_lines(data))
    assert "cobrando enquanto espera" in text
    assert "warm-pool stop qwen-lora-1" in text


def test_warm_pool_cli(monkeypatch):
    from test_plan import FakeEnv

    from iu_ai_engineer.core.plan import WarmPoolPool

    pool = WarmPoolPool(
        job_name="j1",
        instance_type="ml.g4dn.xlarge",
        instance_count=1,
        volume_size_gb=50,
        role_arn="r",
    )
    monkeypatch.setattr(cli, "_plan_env", lambda p, r: FakeEnv(pools=[pool]))
    out = CliRunner().invoke(cli.app, ["warm-pool", "list"]).output
    assert "j1  ml.g4dn.xlarge" in out
    stopped = []
    monkeypatch.setattr(cli, "_stop_warm_pool", lambda job, p, r: stopped.append(job))
    out = CliRunner().invoke(cli.app, ["warm-pool", "stop", "j1"]).output
    assert stopped == ["j1"] and "encerrado" in out


def test_status_shows_classified_error(monkeypatch):
    job = finished_job()
    job.update(
        TrainingJobStatus="Failed",
        SecondaryStatus="Failed",
        FailureReason="AlgorithmError: IncompatibleEnvironment",
    )
    error = {"code": "gpu-too-old", "message": "GPU antiga.", "fix": "Use g5."}
    reader = FakeReader(job, {"error.json": error})
    monkeypatch.setattr(cli, "_run_reader", lambda *a: (reader, None))
    monkeypatch.setattr(cli, "_price", lambda session, it: (0.736, "fake"))
    result = CliRunner().invoke(cli.app, ["status", "qwen-lora-1"])
    assert result.exit_code == 1
    assert "Causa (gpu-too-old): GPU antiga." in result.output
    assert "Como corrigir: Use g5." in result.output


def test_status_compares_real_gpu_memory_with_estimate(monkeypatch):
    summary = {
        "mean_train_loss": 0.4,
        "gpu_memory": {"peak_allocated_gib": 3.1, "peak_reserved_gib": 3.6},
    }
    plan = {"sizing": {"memory": {"total": 4.2}}}
    reader = FakeReader(finished_job(), {"eval/summary.json": summary, "plan.json": plan})
    monkeypatch.setattr(cli, "_run_reader", lambda *a: (reader, None))
    monkeypatch.setattr(cli, "_price", lambda session, it: (0.736, "fake"))
    out = CliRunner().invoke(cli.app, ["status", "qwen-lora-1"]).output
    assert "Memória GPU (pico): 3.6 GiB reservada, 3.1 GiB alocada" in out
    assert "estimativa do plano: 4.2 GiB" in out
