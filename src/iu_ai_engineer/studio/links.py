"""Endereços do studio e checagem se ele está aberto, sem importar Gradio nem MLflow.

Usado pelo CLI (`studio --check`, `status --json`) para o agente passar ao usuário um link direto
para o run, em vez de explicar onde clicar.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlencode

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
HEALTH_PATH = "/iu/health"
APP_ID = "iu-ai-engineer-studio"


def base_url(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> str:
    shown = DEFAULT_HOST if host in ("0.0.0.0", "::", "") else host
    return f"http://{shown}:{port}/"


def run_url(
    job_name: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, tab: str | None = None
) -> str:
    """Link que abre o studio direto no run (`tab="mlflow"`: já nos gráficos do MLflow)."""
    query = {"run": job_name, **({"tab": tab} if tab else {})}
    return f"{base_url(host, port)}?{urlencode(query)}"


def submit_url(job_file: str, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> str:
    """Link que abre o studio na aba Submeter com o job.yaml escolhido (F5)."""
    return f"{base_url(host, port)}?{urlencode({'tab': 'submit', 'job': job_file})}"


def probe(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 1.0) -> dict | None:
    """Dados do studio aberto nesse endereço, ou None se não houver um (ou se for outro app)."""
    try:
        with urllib.request.urlopen(
            base_url(host, port).rstrip("/") + HEALTH_PATH, timeout=timeout
        ) as r:
            data = json.loads(r.read().decode())
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("app") == APP_ID else None


def start_command(bucket: str | None, profile: str | None) -> str:
    parts = ["iu-ai-engineer", "studio"]
    if bucket:
        parts += ["--bucket", bucket]
    if profile:
        parts += ["--profile", profile]
    return " ".join(parts)


def studio_links(
    job_name: str | None,
    bucket: str | None = None,
    profile: str | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout: float = 1.0,
    job_file: str | None = None,
) -> dict[str, Any]:
    """O que o agente precisa para mandar o usuário ao studio: se está aberto, links e o comando.

    `job_file`: caminho do job.yaml; acrescenta o link da aba Submeter (F5).
    """
    running = probe(host, port, timeout)
    out: dict[str, Any] = {"running": running is not None, "url": base_url(host, port)}
    if job_name:
        out["run_url"] = run_url(job_name, host, port)
        out["mlflow_url"] = run_url(job_name, host, port, tab="mlflow")
    if job_file:
        out["submit_url"] = submit_url(job_file, host, port)
    if running is None:
        out["start_command"] = start_command(bucket, profile)
    else:
        out["bucket"] = running.get("bucket")
    return out
