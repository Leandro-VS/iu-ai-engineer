import json

from iu_ai_engineer.tracking import S3RunWriter


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body, ContentType):  # noqa: N803 - assinatura do boto3
        self.objects[f"{Bucket}/{Key}"] = Body


def test_chunks_status_and_done():
    s3 = FakeS3()
    writer = S3RunWriter("b", "job-1", flush_every_steps=2, flush_every_seconds=3600, s3_client=s3)

    writer.log_params({"lr": 0.0002})
    writer.log_metrics(1, {"loss": 2.0, "note": "ignorado"}, epoch=0.1)
    writer.log_metrics(2, {"loss": 1.5}, epoch=0.2)  # atinge flush_every_steps
    writer.log_metrics(3, {"loss": 1.2}, epoch=0.3)
    writer.finish()

    keys = sorted(s3.objects)
    assert keys == [
        "b/runs/job-1/_DONE",
        "b/runs/job-1/metrics/00000001.jsonl",
        "b/runs/job-1/metrics/00000002.jsonl",
        "b/runs/job-1/params.json",
        "b/runs/job-1/status.json",
    ]
    first_chunk = s3.objects["b/runs/job-1/metrics/00000001.jsonl"].decode().splitlines()
    assert [json.loads(line)["step"] for line in first_chunk] == [1, 2]
    assert json.loads(first_chunk[0])["metrics"] == {"loss": 2.0}

    status = json.loads(s3.objects["b/runs/job-1/status.json"])
    assert status["phase"] == "finished" and status["step"] == 3 and status["chunks"] == 2
    assert json.loads(s3.objects["b/runs/job-1/_DONE"])["status"] == "Completed"


def test_log_json_and_invalid_names():
    s3 = FakeS3()
    writer = S3RunWriter("b", "job-1", s3_client=s3)
    writer.log_json("eval/summary.json", {"final_loss": 0.5})
    assert json.loads(s3.objects["b/runs/job-1/eval/summary.json"]) == {"final_loss": 0.5}
    for bad in ("/abs.json", "../fora.json", "eval/../../x.json"):
        try:
            writer.log_json(bad, {})
        except ValueError:
            continue
        raise AssertionError(f"deveria rejeitar {bad}")


def test_from_env(monkeypatch):
    monkeypatch.setenv("IU_AI_ENGINEER_TRACKING_BUCKET", "bucket-x")
    monkeypatch.setenv("TRAINING_JOB_NAME", "job-x")
    writer = S3RunWriter.from_env(s3_client=FakeS3())
    assert writer.base_key == "runs/job-x"


def test_total_steps_goes_to_status():
    import json as _json

    class S3:
        def __init__(self):
            self.put = {}

        def put_object(self, Bucket, Key, Body, ContentType):  # noqa: N803
            self.put[Key] = _json.loads(Body)

    from iu_ai_engineer.tracking.writer import S3RunWriter

    s3 = S3()
    writer = S3RunWriter("b", "j", s3_client=s3)
    writer.set_total_steps(150)
    writer.heartbeat("training")
    assert s3.put["runs/j/status.json"]["max_steps"] == 150
    writer.set_total_steps(-1)
    writer.heartbeat()
    assert s3.put["runs/j/status.json"]["max_steps"] is None
