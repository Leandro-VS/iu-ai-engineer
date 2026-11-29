import json

import pytest

from iu_ai_engineer.models import cache

SHA = "a" * 40


class NoSuchKey(Exception):
    response = {"Error": {"Code": "NoSuchKey"}}


class FakeBody:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data


class FakeS3:
    def __init__(self, objects=None):
        self.objects = objects or {}

    def get_object(self, Bucket, Key):  # noqa: N803 - assinatura do boto3
        try:
            return {"Body": FakeBody(self.objects[f"{Bucket}/{Key}"])}
        except KeyError:
            raise NoSuchKey() from None


def test_cache_prefix_uses_commit():
    prefix = cache.cache_prefix("Qwen/Qwen2.5-0.5B-Instruct", SHA)
    assert prefix == f"models/huggingface/Qwen/Qwen2.5-0.5B-Instruct/{SHA}"
    assert cache.s3_uri("b", prefix) == f"s3://b/{prefix}/"


@pytest.mark.parametrize("model_id", ["sem-org", "org/", "../x/y", "org/nome/extra"])
def test_invalid_model_ids(model_id):
    with pytest.raises(ValueError):
        cache.validate_model_id(model_id)


def test_invalid_commit():
    with pytest.raises(ValueError):
        cache.cache_prefix("org/modelo", "main")


def test_resolve_commit_skips_network_for_sha():
    assert cache.resolve_commit("org/modelo", SHA) == SHA


def test_allow_patterns_fallback_to_bin():
    assert "*.bin" not in cache.select_allow_patterns(["model.safetensors", "config.json"])
    assert "*.bin" in cache.select_allow_patterns(["pytorch_model.bin", "config.json"])


def test_read_manifest_hit_and_miss():
    prefix = cache.cache_prefix("org/modelo", SHA)
    manifest = {"model_id": "org/modelo", "commit": SHA}
    s3 = FakeS3({f"b/{prefix}/_COMPLETE": json.dumps(manifest).encode()})
    assert cache.read_manifest(s3, "b", prefix) == manifest
    assert cache.read_manifest(FakeS3(), "b", prefix) is None
