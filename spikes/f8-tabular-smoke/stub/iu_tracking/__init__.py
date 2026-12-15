"""Stub do iu_tracking para o teste de fumaça: usa o writer real com um S3 falso em disco.

Os arquivos que iriam para o S3 ficam em $IU_RUN_DIR/runs/run/ (status.json, metrics/, _DONE...).
"""

import importlib.util
import os
from pathlib import Path

_WRITER = Path(__file__).resolve().parents[4] / "src" / "iu_ai_engineer" / "tracking" / "writer.py"
_spec = importlib.util.spec_from_file_location("iu_writer", _WRITER)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class FakeS3:
    def put_object(self, Bucket, Key, Body, ContentType=None):  # noqa: N803 (API do boto3)
        path = Path(os.environ["IU_RUN_DIR"]) / Key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body)


class S3RunWriter(_module.S3RunWriter):
    @classmethod
    def from_env(cls, **kwargs):
        return cls("smoke", "run", s3_client=FakeS3(), **kwargs)
