"""Stub do iu_tracking para o teste de fumaça: imprime em vez de gravar no S3."""

import json


class S3RunWriter:
    @classmethod
    def from_env(cls, **kwargs):
        return cls()

    def heartbeat(self, status):
        print("[hb]", status)

    def log_json(self, name, data):
        print("[json]", name, json.dumps(data, default=str)[:160])

    def log_metrics(self, step, metrics):
        shown = {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}
        print("[metrics]", step, shown)

    def finish(self, status):
        print("[finish]", status)
