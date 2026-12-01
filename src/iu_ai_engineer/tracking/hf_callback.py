"""Callback do Hugging Face Trainer que envia métricas para o S3RunWriter.

Uso dentro do train.py:

    from iu_tracking import S3RunWriter
    from iu_tracking.hf_callback import S3TrackingCallback

    writer = S3RunWriter.from_env()
    trainer = Trainer(..., callbacks=[S3TrackingCallback(writer)])
"""

from __future__ import annotations

from typing import Any

from .writer import S3RunWriter

try:  # transformers existe nas DLCs Hugging Face, mas não é dependência do pacote.
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover - fora do container de treino
    TrainerCallback = object  # type: ignore[assignment,misc]


class S3TrackingCallback(TrainerCallback):  # type: ignore[misc,valid-type]
    """Envia params e métricas ao writer.

    Com finish_on_train_end=False, o script chama writer.finish() por conta própria,
    por exemplo depois de gravar eval/summary.json.
    """

    def __init__(self, writer: S3RunWriter, *, finish_on_train_end: bool = True) -> None:
        self.writer = writer
        self.finish_on_train_end = finish_on_train_end

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if getattr(state, "is_world_process_zero", True):
            self.writer.log_params(args.to_sanitized_dict())
            self.writer.set_total_steps(getattr(state, "max_steps", None))
            self.writer.heartbeat("training")

    def on_log(
        self, args: Any, state: Any, control: Any, logs: dict | None = None, **kwargs: Any
    ) -> None:
        if logs and getattr(state, "is_world_process_zero", True):
            self.writer.log_metrics(state.global_step, logs, epoch=state.epoch)

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if not getattr(state, "is_world_process_zero", True):
            return
        if self.finish_on_train_end:
            self.writer.finish("Completed")
        else:
            self.writer.flush(phase="post-training")
