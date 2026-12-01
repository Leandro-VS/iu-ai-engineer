"""Grava métricas do treino no S3 seguindo o contrato de tracking (docs/design.md).

Layout por run:
    s3://<bucket>/runs/<run>/params.json
    s3://<bucket>/runs/<run>/status.json          (único arquivo sobrescrito)
    s3://<bucket>/runs/<run>/metrics/00000001.jsonl (chunks imutáveis)
    s3://<bucket>/runs/<run>/_DONE

Só stdlib + boto3. TODO(validar F0): confirmar que o boto3 vem nas DLCs de treino escolhidas.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any

RUNS_PREFIX = "runs"


def _now_iso() -> str:
    # timezone.utc em vez de datetime.UTC: o Python das DLCs pode ser anterior ao 3.11.
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017


class S3RunWriter:
    def __init__(
        self,
        bucket: str,
        run_name: str,
        *,
        prefix: str = RUNS_PREFIX,
        flush_every_steps: int = 50,
        flush_every_seconds: float = 30.0,
        s3_client: Any | None = None,
    ) -> None:
        if s3_client is None:
            import boto3

            s3_client = boto3.client("s3")
        self._s3 = s3_client
        self.bucket = bucket
        self.run_name = run_name
        self.base_key = f"{prefix}/{run_name}"
        self.flush_every_steps = flush_every_steps
        self.flush_every_seconds = flush_every_seconds
        self._buffer: list[dict[str, Any]] = []
        self._chunk_seq = 0
        self._last_flush = time.monotonic()
        self._last_step: int | None = None
        self._last_epoch: float | None = None
        self._total_steps: int | None = None

    @classmethod
    def from_env(cls, **kwargs: Any) -> S3RunWriter:
        """Cria o writer a partir do ambiente do training job.

        O core passa o bucket em IU_AI_ENGINEER_TRACKING_BUCKET. O nome do run é o
        nome do training job (TRAINING_JOB_NAME, definido pelo SageMaker).
        """
        bucket = os.environ["IU_AI_ENGINEER_TRACKING_BUCKET"]
        run_name = os.environ.get("IU_AI_ENGINEER_RUN_NAME") or os.environ["TRAINING_JOB_NAME"]
        return cls(bucket, run_name, **kwargs)

    # --- API pública -------------------------------------------------------

    def log_params(self, params: dict[str, Any]) -> None:
        self._put_json("params.json", params)

    def log_json(self, name: str, payload: dict[str, Any]) -> None:
        """Grava um JSON avulso no run (ex.: environment.json, eval/summary.json)."""
        if name.startswith("/") or ".." in name.split("/"):
            raise ValueError(f"Nome inválido para artefato do run: {name}")
        self._put_json(name, payload)

    def log_metrics(
        self, step: int, metrics: dict[str, float], *, epoch: float | None = None
    ) -> None:
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}
        if not clean:
            return
        self._buffer.append({"step": step, "epoch": epoch, "ts": _now_iso(), "metrics": clean})
        self._last_step, self._last_epoch = step, epoch
        if (
            len(self._buffer) >= self.flush_every_steps
            or time.monotonic() - self._last_flush >= self.flush_every_seconds
        ):
            self.flush()

    def set_total_steps(self, total: int | None) -> None:
        """Total de passos do treino, para a barra de progresso do `status --watch`."""
        self._total_steps = int(total) if total and total > 0 else None

    def flush(self, phase: str = "training") -> None:
        if self._buffer:
            self._chunk_seq += 1
            body = "\n".join(json.dumps(line) for line in self._buffer) + "\n"
            self._s3.put_object(
                Bucket=self.bucket,
                Key=f"{self.base_key}/metrics/{self._chunk_seq:08d}.jsonl",
                Body=body.encode("utf-8"),
                ContentType="application/x-ndjson",
            )
            self._buffer.clear()
        self.heartbeat(phase)
        self._last_flush = time.monotonic()

    def heartbeat(self, phase: str = "training") -> None:
        self._put_json(
            "status.json",
            {
                "phase": phase,
                "step": self._last_step,
                "epoch": self._last_epoch,
                "max_steps": self._total_steps,
                "chunks": self._chunk_seq,
                "heartbeat": _now_iso(),
            },
        )

    def finish(self, status: str = "Completed") -> None:
        self.flush(phase="finished")
        self._put_json("_DONE", {"status": status, "finished_at": _now_iso()})

    # --- interno -----------------------------------------------------------

    def _put_json(self, name: str, payload: dict[str, Any]) -> None:
        self._s3.put_object(
            Bucket=self.bucket,
            Key=f"{self.base_key}/{name}",
            Body=json.dumps(payload, default=str).encode("utf-8"),
            ContentType="application/json",
        )
