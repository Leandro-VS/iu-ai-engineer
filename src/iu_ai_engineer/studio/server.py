"""Servidor do studio: a UI em Gradio e a UI do MLflow no mesmo endereço e na mesma porta.

    http://127.0.0.1:7860/          UI do studio (Gradio)
    http://127.0.0.1:7860/mlflow/   UI do MLflow, aberta dentro da aba "MLflow" do studio

O MLflow roda no mesmo processo, lendo o mesmo SQLite, com o prefixo `/mlflow` (a opção de
prefixo do próprio servidor do MLflow). Por ser a mesma origem, a aba do studio mostra a UI do
MLflow num iframe sem relaxar as proteções dele (X-Frame-Options SAMEORIGIN).
"""

from __future__ import annotations

import os
import threading
import webbrowser
from typing import Any

MLFLOW_PREFIX = "/mlflow"
# O assistente de IA do MLflow (chat que roda comandos na máquina via um agente de código) fica
# desligado no studio: a API dele responde 404 e a UI esconde os botões (ver app.HEAD).
ASSISTANT_API = f"{MLFLOW_PREFIX}/ajax-api/3.0/mlflow/assistant"
MLFLOW_PAGES = (MLFLOW_PREFIX, f"{MLFLOW_PREFIX}/", f"{MLFLOW_PREFIX}/index.html")
# Esconde o botão e o painel do assistente (todos marcados com data-assistant-ui na UI do MLflow).
HIDE_ASSISTANT = b"<style>[data-assistant-ui]{display:none!important}</style>"


def mlflow_asgi(tracking_uri: str, artifact_root: str) -> Any:
    """App ASGI do servidor do MLflow, com as rotas já sob `/mlflow`.

    As variáveis precisam estar definidas antes do import de `mlflow.server`: as rotas recebem o
    prefixo no momento do import.
    """
    os.environ["_MLFLOW_STATIC_PREFIX"] = MLFLOW_PREFIX
    os.environ["_MLFLOW_SERVER_FILE_STORE"] = tracking_uri
    os.environ["_MLFLOW_SERVER_ARTIFACT_ROOT"] = artifact_root
    os.environ.setdefault("_MLFLOW_SERVER_SERVE_ARTIFACTS", "false")
    from mlflow.server.fastapi_app import create_fastapi_app

    return create_fastapi_app()


class PrefixRouter:
    """Manda `/mlflow/...` para o MLflow (com o caminho inteiro) e o resto para o studio."""

    def __init__(self, default: Any, prefix: str, app: Any) -> None:
        self.default = default
        self.prefix = prefix
        self.app = app

    def _matches(self, path: str) -> bool:
        return path == self.prefix or path.startswith(self.prefix + "/")

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope["type"] == "http" and (
            path == ASSISTANT_API or path.startswith(ASSISTANT_API + "/")
        ):
            await _not_found(send)
            return
        if scope["type"] == "http" and path in MLFLOW_PAGES:
            await _inject_html(self.app, scope, receive, send, HIDE_ASSISTANT)
            return
        if scope["type"] in ("http", "websocket") and self._matches(path):
            await self.app(scope, receive, send)
            return
        await self.default(scope, receive, send)


class LightTheme:
    """Abre o studio no tema claro por padrão.

    O Gradio segue o tema do sistema, a menos que a URL traga `?__theme=light|dark`; sem o
    parâmetro, `/` redireciona para `/?__theme=light`. Para o escuro: `/?__theme=dark`.
    """

    def __init__(self, app: Any, theme: str = "light") -> None:
        self.app = app
        self.theme = theme

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        query = scope.get("query_string", b"").decode()
        if scope["type"] == "http" and scope.get("path") == "/" and "__theme=" not in query:
            location = f"/?__theme={self.theme}" + (f"&{query}" if query else "")
            await send(
                {
                    "type": "http.response.start",
                    "status": 307,
                    "headers": [(b"location", location.encode())],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return
        await self.app(scope, receive, send)


async def _inject_html(app: Any, scope: dict, receive: Any, send: Any, snippet: bytes) -> None:
    """Chama o MLflow e insere `snippet` antes de `</head>` na página HTML que ele devolve."""
    # Sem gzip (para poder editar o HTML) e sem pedido condicional: um 304 faria o navegador usar
    # uma cópia antiga da página, sem o snippet.
    dropped = {b"accept-encoding", b"if-none-match", b"if-modified-since"}
    headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() not in dropped]
    scope = {**scope, "headers": headers}
    start: dict = {}
    chunks: list[bytes] = []

    async def capture(message: dict) -> None:
        if message["type"] == "http.response.start":
            start.update(message)
            return
        chunks.append(message.get("body", b""))
        if message.get("more_body"):
            return
        body = b"".join(chunks)
        out = list(start.get("headers", []))
        if any(k.lower() == b"content-type" and b"text/html" in v for k, v in out):
            body = body.replace(b"</head>", snippet + b"</head>", 1)
            stale = {b"content-length", b"etag", b"last-modified", b"cache-control"}
            out = [(k, v) for k, v in out if k.lower() not in stale]
            out.append((b"content-length", str(len(body)).encode()))
            out.append((b"cache-control", b"no-store"))
        await send({**start, "headers": out})
        await send({"type": "http.response.body", "body": body})

    await app(scope, receive, capture)


async def _not_found(send: Any) -> None:
    body = b'{"error": "o assistente do MLflow fica desligado no iu-ai-engineer studio"}'
    await send(
        {
            "type": "http.response.start",
            "status": 404,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


def build_asgi(
    demo: Any,
    tracking_uri: str,
    artifact_root: str,
    with_mlflow: bool = True,
    info: dict[str, Any] | None = None,
) -> Any:
    import gradio as gr
    from fastapi import FastAPI

    from iu_ai_engineer.studio.links import APP_ID, HEALTH_PATH

    api = FastAPI(docs_url=None, redoc_url=None)

    @api.get(HEALTH_PATH)
    def health() -> dict[str, Any]:
        """Para o `studio --check`: diz que é o studio e qual bucket ele acompanha."""
        return {"app": APP_ID, **(info or {})}

    root = LightTheme(gr.mount_gradio_app(api, demo, path=""))
    if not with_mlflow:
        return root
    return PrefixRouter(root, MLFLOW_PREFIX, mlflow_asgi(tracking_uri, artifact_root))


def serve(app: Any, host: str, port: int, open_browser: bool) -> None:
    import uvicorn

    if open_browser:
        url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
