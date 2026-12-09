"""Mensagens e respostas do playground (formato de chat do container LMI).

O LMI aceita o schema de chat no estilo OpenAI (`messages`) e aplica o chat template do
tokenizer, que vai junto do adapter no `model.tar.gz`. A resposta pode vir nesse mesmo estilo
(`choices[0].message.content`) ou no formato antigo do LMI (`generated_text`); os dois são lidos.
"""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.7


def messages(
    prompt: str, system: str | None = None, history: list[dict[str, str]] | None = None
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if system:
        out.append({"role": "system", "content": system})
    out += history or []
    out.append({"role": "user", "content": prompt})
    return out


def payload(
    msgs: list[dict[str, str]],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if top_p is not None:
        body["top_p"] = top_p
    return body


def parse_response(raw: str) -> dict[str, Any]:
    """Texto gerado e uso de tokens, aceitando os formatos de resposta do LMI."""
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        return {"text": raw, "usage": None}
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        choices = data.get("choices")
        if choices:
            first = choices[0]
            text = (first.get("message") or {}).get("content")
            if text is None:
                text = first.get("text", "")
            return {
                "text": text,
                "usage": data.get("usage"),
                "finish_reason": first.get("finish_reason"),
            }
        if "generated_text" in data:
            return {"text": data["generated_text"], "usage": data.get("details")}
    return {"text": raw, "usage": None}


FINETUNED = "modelo treinado"
BASE = "modelo base"


def variants_for(
    entry: dict[str, Any], compare: bool = False, base_only: bool = False
) -> list[tuple[str, str]]:
    """(variante, inference component) a chamar. O base só existe para adapters."""
    components = entry["components"]
    if base_only:
        return [(BASE, components["base"])]
    out = [(FINETUNED, components["finetuned"])]
    if compare and entry.get("comparable"):
        out.append((BASE, components["base"]))
    return out


def run(
    env: Any,
    entry: dict[str, Any],
    msgs: list[dict[str, str]],
    variants: list[tuple[str, str]],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Chama as variantes em paralelo (mesmo prompt) e marca a última invocação do endpoint."""
    from concurrent.futures import ThreadPoolExecutor

    endpoint = entry["endpoint"]
    body = payload(msgs, max_tokens=max_tokens, temperature=temperature)

    def call(item: tuple[str, str]) -> dict[str, Any]:
        variant, component = item
        try:
            raw = env.invoke(endpoint, component, body)
        except Exception as exc:
            return {"variant": variant, "component": component, "error": str(exc)}
        return {
            "variant": variant,
            "component": component,
            "latency_ms": raw.get("latency_ms"),
            **parse_response(raw["raw"]),
        }

    with ThreadPoolExecutor(max_workers=max(1, len(variants))) as pool:
        results = list(pool.map(call, variants))
    env.touch(endpoint)
    request = {
        "endpoint": endpoint,
        "messages": msgs,
        "parameters": {"max_tokens": max_tokens, "temperature": temperature},
    }
    return request, results
