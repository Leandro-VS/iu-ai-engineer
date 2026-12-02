"""Busca no corpus de documentação (BM25, sem dependências e sem rede).

O corpus é gerado por knowledge/scripts/build_corpus.py e vai dentro do pacote. As skills usam
o `docs search` para consultar a documentação na versão certa (SDK v3, transformers 4.57, PEFT
0.22...) em vez de confiar no que o modelo lembra.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

K1, B = 1.5, 0.75
SECTION_WEIGHT = 2  # termos do título da seção contam em dobro
SNIPPET_CHARS = 500
_STOPWORDS_TEXT = (
    "a o as os de da do das dos e em no na nos nas um uma para por com sem que como qual quais "
    "the of and to in for on with is are be by an or as at it this that from how what which "
    "use using can"
)
STOPWORDS = frozenset(_STOPWORDS_TEXT.split(" "))


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower().replace("\\_", "_"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = []
    for token in re.findall(r"[a-z0-9_]+", text):
        token = token.strip("_")
        # Nomes com _ (SM_CHANNEL_TRAIN, gradient_checkpointing) valem inteiros e por partes.
        parts = [token, *token.split("_")] if "_" in token else [token]
        tokens += [t for t in parts if len(t) > 1 and t not in STOPWORDS]
    return tokens


@dataclass
class Index:
    docs: list[dict[str, Any]]
    terms: list[Counter]
    lengths: list[int]
    df: Counter
    avg_len: float


@lru_cache(maxsize=1)
def load_index() -> Index:
    base = resources.files("iu_ai_engineer") / "knowledge"
    docs = [
        json.loads(line)
        for line in (base / "corpus.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    terms = []
    for doc in docs:
        counts = Counter(tokenize(doc["text"]))
        for token in tokenize(doc["section"]):
            counts[token] += SECTION_WEIGHT
        terms.append(counts)
    lengths = [sum(c.values()) for c in terms]
    df: Counter = Counter()
    for counts in terms:
        df.update(counts.keys())
    return Index(docs, terms, lengths, df, sum(lengths) / max(1, len(lengths)))


@lru_cache(maxsize=1)
def corpus_manifest() -> dict[str, Any]:
    path = resources.files("iu_ai_engineer") / "knowledge" / "corpus_manifest.json"
    return json.loads(path.read_text("utf-8"))


def snippet(text: str, query_terms: set[str]) -> str:
    """O trecho de ~500 caracteres com mais termos da busca."""
    if len(text) <= SNIPPET_CHARS:
        return text
    best, best_score = 0, -1
    for start in range(0, len(text) - SNIPPET_CHARS + 1, 100):
        window = set(tokenize(text[start : start + SNIPPET_CHARS]))
        score = len(window & query_terms)
        if score > best_score:
            best, best_score = start, score
    prefix = "…" if best else ""
    suffix = "…" if best + SNIPPET_CHARS < len(text) else ""
    return prefix + text[best : best + SNIPPET_CHARS].strip() + suffix


def search(query: str, tags: list[str] | None = None, limit: int = 5) -> list[dict[str, Any]]:
    index = load_index()
    query_terms = tokenize(query)
    if not query_terms:
        return []
    n = len(index.docs)
    scores = []
    for i, (doc, counts) in enumerate(zip(index.docs, index.terms, strict=True)):
        if tags and not set(tags) & set(doc["tags"]):
            continue
        score = 0.0
        for term in query_terms:
            tf = counts.get(term)
            if not tf:
                continue
            idf = math.log(1 + (n - index.df[term] + 0.5) / (index.df[term] + 0.5))
            norm = tf + K1 * (1 - B + B * index.lengths[i] / index.avg_len)
            score += idf * tf * (K1 + 1) / norm
        if score > 0:
            scores.append((score, i))
    scores.sort(reverse=True)
    results = []
    for score, i in scores[:limit]:
        doc = index.docs[i]
        results.append(
            {
                "score": round(score, 2),
                "source": doc["source_title"],
                "section": doc["section"],
                "url": doc["url"],
                "version": doc["version"],
                "tags": doc["tags"],
                "snippet": snippet(doc["text"], set(query_terms)),
                "id": doc["id"],
            }
        )
    return results


def get(chunk_id: str) -> dict[str, Any] | None:
    return next((d for d in load_index().docs if d["id"] == chunk_id), None)
