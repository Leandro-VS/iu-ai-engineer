"""Estatísticas do dataset de treino a partir de uma amostra: exemplos e tokens por exemplo.

Conta tokens com o tokenizer do próprio modelo (tokenizer.json + chat template do
tokenizer_config.json, renderizado como o transformers faz). Sem o tokenizer, usa a aproximação
de 4 caracteres por token e avisa.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

CHARS_PER_TOKEN = 4
TEMPLATE_OVERHEAD_TOKENS = 16  # tokens especiais e de papel quando não dá para renderizar


@dataclass
class DatasetStats:
    examples: int  # estimado pelo tamanho total quando só uma parte foi lida
    sampled: int
    exact_count: bool
    avg_tokens: float
    p95_tokens: int
    max_tokens: int
    method: str  # "tokenizer" ou "aproximado"
    problems: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_rows(text: str, truncated: bool) -> tuple[list[dict], list[str]]:
    lines = text.splitlines()
    if truncated and lines and not text.endswith("\n"):
        lines = lines[:-1]  # a leitura parou no meio da última linha
    rows, problems = [], []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"linha {number} não é JSON válido")
            continue
        if not isinstance(row, dict) or "prompt" not in row or "completion" not in row:
            problems.append(f"linha {number} sem os campos prompt e completion")
            continue
        rows.append(row)
    return rows, problems[:5]


def _render_chat(template: str, row: dict, special: dict[str, str]) -> str:
    from jinja2 import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    messages = [
        {"role": "user", "content": str(row["prompt"])},
        {"role": "assistant", "content": str(row["completion"])},
    ]
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=False, **special
    )


def token_counter(tokenizer_json: str | None, tokenizer_config: dict | None):
    """Função row → nº de tokens, e o método usado."""
    if tokenizer_json:
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_str(tokenizer_json)
            config = tokenizer_config or {}
            template = config.get("chat_template")
            if isinstance(template, list):  # alguns modelos guardam vários templates
                template = next(
                    (t.get("template") for t in template if t.get("name") == "default"), None
                )
            special = {
                k: (v.get("content") if isinstance(v, dict) else v)
                for k, v in config.items()
                if k.endswith("_token") and v
            }

            def count(row: dict) -> int:
                if template:
                    try:
                        text = _render_chat(template, row, special)
                        return len(tok.encode(text, add_special_tokens=False).ids)
                    except Exception:
                        pass
                text = f"{row['prompt']}\n{row['completion']}"
                return len(tok.encode(text).ids) + TEMPLATE_OVERHEAD_TOKENS

            return count, "tokenizer"
        except Exception:
            pass

    def approx(row: dict) -> int:
        chars = len(str(row["prompt"])) + len(str(row["completion"]))
        return math.ceil(chars / CHARS_PER_TOKEN) + TEMPLATE_OVERHEAD_TOKENS

    return approx, "aproximado"


def compute_stats(
    text: str,
    bytes_read: int,
    total_bytes: int,
    tokenizer_json: str | None = None,
    tokenizer_config: dict | None = None,
) -> DatasetStats:
    truncated = bytes_read < total_bytes
    rows, problems = parse_rows(text, truncated)
    if not rows:
        raise ValueError("Nenhum exemplo válido (JSONL com prompt e completion) na amostra.")
    count, method = token_counter(tokenizer_json, tokenizer_config)
    lengths = sorted(count(r) for r in rows)
    sampled_bytes = sum(len(line.encode()) + 1 for line in text.splitlines()[: len(rows)]) or 1
    examples = len(rows) if not truncated else int(len(rows) * total_bytes / sampled_bytes)
    return DatasetStats(
        examples=examples,
        sampled=len(rows),
        exact_count=not truncated,
        avg_tokens=round(sum(lengths) / len(lengths), 1),
        p95_tokens=lengths[min(len(lengths) - 1, math.ceil(0.95 * len(lengths)) - 1)],
        max_tokens=lengths[-1],
        method=method,
        problems=problems,
    )
