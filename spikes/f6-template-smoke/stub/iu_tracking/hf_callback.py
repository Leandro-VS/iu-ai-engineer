from transformers import TrainerCallback


class S3TrackingCallback(TrainerCallback):
    def __init__(self, writer, finish_on_train_end=True):
        self.writer = writer

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.writer.log_metrics(state.global_step, logs)
