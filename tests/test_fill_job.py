import json

from iu_ai_engineer.models import fill_job

SHA = "b" * 40


class FakeS3:
    def __init__(self):
        self.uploads: dict[str, str] = {}
        self.objects: dict[str, bytes] = {}

    def upload_file(self, filename, bucket, key, Config=None):  # noqa: N803
        self.uploads[f"{bucket}/{key}"] = filename

    def put_object(self, Bucket, Key, Body, ContentType):  # noqa: N803
        self.objects[f"{Bucket}/{Key}"] = Body


def test_fill_job_uploads_files_then_complete(tmp_path, monkeypatch):
    snapshot = tmp_path / "snap"
    (snapshot / ".cache").mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"x" * 10)
    (snapshot / ".cache" / "lixo").write_text("ignorar")

    fake_s3 = FakeS3()
    monkeypatch.setattr(fill_job, "snapshot_download", lambda **_: str(snapshot))
    monkeypatch.setattr(fill_job.boto3, "client", lambda name: fake_s3)
    prefix = f"models/huggingface/org/modelo/{SHA}"
    monkeypatch.setenv("IU_MODEL_ID", "org/modelo")
    monkeypatch.setenv("IU_MODEL_COMMIT", SHA)
    monkeypatch.setenv("IU_CACHE_BUCKET", "b")
    monkeypatch.setenv("IU_CACHE_PREFIX", prefix)
    monkeypatch.setenv("IU_ALLOW_PATTERNS", json.dumps(["*.json", "*.safetensors"]))

    fill_job.main()

    assert sorted(fake_s3.uploads) == [f"b/{prefix}/config.json", f"b/{prefix}/model.safetensors"]
    manifest = json.loads(fake_s3.objects[f"b/{prefix}/_COMPLETE"])
    assert manifest["commit"] == SHA and manifest["total_bytes"] == 12
    assert [f["name"] for f in manifest["files"]] == ["config.json", "model.safetensors"]
