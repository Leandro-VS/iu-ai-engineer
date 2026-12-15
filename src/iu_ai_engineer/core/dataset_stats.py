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

from iu_ai_engineer.core import tasks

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


def row_problem(row: Any, task: str) -> str | None:
    """Por que a linha não serve para a técnica da tarefa (None = serve)."""
    if not isinstance(row, dict):
        return "não é um objeto JSON"
    if tasks.is_custom(task):
        return None
    tech = tasks.technique(task)
    if all(f in row for f in tech.fields):
        return None
    if tech.alt_fields and all(f in row for f in tech.alt_fields):
        return None
    return f"sem os campos {tasks.dataset_format(task)} (formato de {tech.name.upper()})"


def _as_messages(prompt: Any, answer: Any) -> list[dict]:
    """Pergunta + resposta → mensagens. Aceita texto ou listas de mensagens (formato de chat)."""
    msgs = list(prompt) if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
    if isinstance(answer, list):
        msgs += answer
    elif answer is not None:
        msgs.append({"role": "assistant", "content": str(answer)})
    return msgs


def sequences(row: dict, task: str) -> list[list[dict] | str]:
    """O que o treino processa por exemplo: listas de mensagens (chat) ou texto puro (CPT)."""
    if tasks.is_custom(task):
        return [json.dumps(row, ensure_ascii=False)]
    tech = tasks.technique(task)
    if tech.name == "cpt":
        return [str(row["text"])]
    if tech.name == "sft":
        if "messages" in row and not ("prompt" in row and "completion" in row):
            return [list(row["messages"])]
        return [_as_messages(row["prompt"], row["completion"])]
    if tech.name in ("dpo", "orpo"):
        return [
            _as_messages(row["prompt"], row["chosen"]),
            _as_messages(row["prompt"], row["rejected"]),
        ]
    return [_as_messages(row["prompt"], row["completion"])]  # kto


def parse_rows(text: str, truncated: bool, task: str = "sft-lora") -> tuple[list[dict], list[str]]:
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
        problem = row_problem(row, task)
        if problem:
            problems.append(f"linha {number} {problem}")
            continue
        rows.append(row)
    return rows, problems[:5]


def _render_chat(template: str, messages: list[dict], special: dict[str, str]) -> str:
    from jinja2 import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=False, **special
    )


def _plain(seq: list[dict] | str) -> str:
    if isinstance(seq, str):
        return seq
    return "\n".join(str(m.get("content", "")) for m in seq if isinstance(m, dict))


def token_counter(
    tokenizer_json: str | None, tokenizer_config: dict | None, task: str = "sft-lora"
):
    """Função row → nº de tokens da sequência mais longa do exemplo, e o método usado."""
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

            def count_one(seq: list[dict] | str) -> int:
                if isinstance(seq, str):
                    return len(tok.encode(seq).ids)
                if template:
                    try:
                        text = _render_chat(template, seq, special)
                        return len(tok.encode(text, add_special_tokens=False).ids)
                    except Exception:
                        pass
                return len(tok.encode(_plain(seq)).ids) + TEMPLATE_OVERHEAD_TOKENS

            def count(row: dict) -> int:
                return max(count_one(seq) for seq in sequences(row, task))

            return count, "tokenizer"
        except Exception:
            pass

    def approx_one(seq: list[dict] | str) -> int:
        overhead = 0 if isinstance(seq, str) else TEMPLATE_OVERHEAD_TOKENS
        return math.ceil(len(_plain(seq)) / CHARS_PER_TOKEN) + overhead

    def approx(row: dict) -> int:
        return max(approx_one(seq) for seq in sequences(row, task))

    return approx, "aproximado"


def compute_stats(
    text: str,
    bytes_read: int,
    total_bytes: int,
    tokenizer_json: str | None = None,
    tokenizer_config: dict | None = None,
    task: str = "sft-lora",
) -> DatasetStats:
    truncated = bytes_read < total_bytes
    rows, problems = parse_rows(text, truncated, task)
    if not rows:
        raise ValueError(
            f"Nenhum exemplo válido na amostra (JSONL com {tasks.dataset_format(task)})."
        )
    count, method = token_counter(tokenizer_json, tokenizer_config, task)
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
