"""Gera o corpus do `docs search` a partir de knowledge/sources/manifest.yaml.

Saída (vai junto no pacote):
    src/iu_ai_engineer/knowledge/corpus.jsonl          trechos (um por linha)
    src/iu_ai_engineer/knowledge/corpus_manifest.json  fontes, versões, data e erros

Uso (na raiz do repo, com acesso à internet):
    uv run python knowledge/scripts/build_corpus.py                 # todas as fontes
    uv run python knowledge/scripts/build_corpus.py --only <id>...  # só essas, mantendo as demais

Fontes `github` vêm de raw.githubusercontent.com na tag fixada. Fontes `web` são páginas HTML
convertidas em texto; se a rede não alcançar o site, a fonte fica registrada com erro e o resto
do corpus é gerado normalmente.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "knowledge/sources/manifest.yaml"
OUT_DIR = REPO / "src/iu_ai_engineer/knowledge"
MAX_CHUNK = 1800
USER_AGENT = "iu-ai-engineer-corpus/1.0"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


# --- Conversão para texto -----------------------------------------------------------------


class _MainText(HTMLParser):
    """Extrai o texto do conteúdo principal de uma página de documentação."""

    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg"}
    BLOCK = {"p", "div", "li", "tr", "pre", "table", "section", "br"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0
        self.main_depth = 0
        self.found_main = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP:
            self.skip_depth += 1
        is_main = tag == "main" or attrs.get("id") in ("main-col-body", "main-content")
        if is_main or self.main_depth:
            self.main_depth += 1
            self.found_main = True
        if self.main_depth and tag in ("h1", "h2", "h3", "h4"):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif self.main_depth and tag in self.BLOCK:
            self.parts.append("\n")
        if self.main_depth and tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        if self.main_depth:
            self.main_depth -= 1
            if tag in ("h1", "h2", "h3", "h4"):
                self.parts.append("\n")

    def handle_data(self, data):
        if self.main_depth and not self.skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _MainText()
    parser.feed(html)
    text = "".join(parser.parts) if parser.found_main else ""
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def notebook_to_text(raw: str) -> str:
    cells = json.loads(raw).get("cells", [])
    parts = []
    for cell in cells:
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        parts.append(source if cell.get("cell_type") == "markdown" else f"```python\n{source}\n```")
    return "\n\n".join(parts)


def rst_to_markdown(text: str) -> str:
    """Converte os títulos sublinhados do reStructuredText em títulos markdown."""
    lines, out, level_of = text.splitlines(), [], {}
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if (
            line.strip()
            and re.fullmatch(r"([=\-~^\"'`#*+])\1{2,}", nxt.strip())
            and len(nxt.strip()) >= len(line.strip())
        ):
            char = nxt.strip()[0]
            level = level_of.setdefault(char, min(len(level_of) + 1, 4))
            out.append("#" * level + " " + line.strip())
            i += 2
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def clean_markdown(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # licenças e comentários
    text = re.sub(r"</?(Tip|hfoptions|hfoption|Youtube|frameworkcontent|pt|tf)[^>]*>", "", text)
    text = re.sub(r"\[\[[^\]]+\]\]", "", text)  # âncoras do doc-builder: ## Título[[ancora]]
    return text.replace("\\_", "_")  # SM\_CHANNEL → SM_CHANNEL


def python_to_markdown(raw: str) -> str:
    """Um título por classe e por método (ex.: ModelTrainer.train), com o código em bloco."""
    out: list[str] = []
    current_class = ""
    block: list[str] = []

    def flush() -> None:
        if any(line.strip() for line in block):
            out.append("```python\n" + "\n".join(block).strip("\n") + "\n```")
        block.clear()

    for line in raw.splitlines():
        top = re.match(r"^(class|def|async def) (\w+)", line)
        method = re.match(r"^    (?:async )?def (\w+)", line)
        if top:
            flush()
            current_class = top.group(2) if top.group(1) == "class" else ""
            out.append(f"## {top.group(2)}")
        elif method and current_class and not method.group(1).startswith("_"):
            flush()
            out.append(f"### {current_class}.{method.group(1)}")
        if out:  # pula a licença e os imports antes da primeira definição
            block.append(line)
    flush()
    return "\n\n".join(out)


def to_markdown(path: str, raw: str) -> str:
    if path.endswith(".ipynb"):
        return notebook_to_text(raw)
    if path.endswith(".rst"):
        return rst_to_markdown(raw)
    if path.endswith((".md", ".mdx")):
        return clean_markdown(raw)
    if path.endswith(".py"):
        return python_to_markdown(raw)
    return f"```\n{raw}\n```"


# --- Trechos ------------------------------------------------------------------------------

HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")


def chunks(text: str, doc_title: str) -> list[tuple[str, str]]:
    """(seção, texto) por título; seções longas são divididas por parágrafos."""
    sections: list[tuple[list[str], list[str]]] = [([doc_title], [])]
    stack: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            level = len(match.group(1))
            stack = stack[: level - 1] + [match.group(2).strip()]
            sections.append(([doc_title, *stack], []))
        else:
            sections[-1][1].append(line)
    out = []
    for path, body in sections:
        content = "\n".join(body).strip()
        if len(content) < 40:
            continue
        section = " › ".join(dict.fromkeys(p for p in path if p))
        buffer = ""
        for paragraph in re.split(r"\n{2,}", content):
            if buffer and len(buffer) + len(paragraph) > MAX_CHUNK:
                out.append((section, buffer.strip()))
                buffer = ""
            buffer += paragraph + "\n\n"
        if buffer.strip():
            out.append((section, buffer.strip()))
    return out


def doc_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            return match.group(2).strip()
    return fallback


# --- Fontes -------------------------------------------------------------------------------


def documents(source: dict):
    """(url para humanos, nome, texto em markdown) de cada arquivo ou página da fonte."""
    if source["type"] == "github":
        for path in source["paths"]:
            quoted = urllib.parse.quote(path)
            raw_url = f"https://raw.githubusercontent.com/{source['repo']}/{source['ref']}/{quoted}"
            blob_url = f"https://github.com/{source['repo']}/blob/{source['ref']}/{quoted}"
            yield (
                blob_url,
                path.strip().split("/")[-1],
                lambda u=raw_url, p=path: to_markdown(p, fetch(u)),
            )
    elif source["type"] == "web":
        for url in source["urls"]:
            yield url, url.rsplit("/", 1)[-1], lambda u=url: html_to_text(fetch(u))
    else:
        raise ValueError(f"tipo de fonte desconhecido: {source['type']}")


def _existing(only: set[str]) -> tuple[list[dict], list[dict]]:
    """Trechos e relatório das fontes que NÃO serão regeradas (modo --only)."""
    corpus, manifest = OUT_DIR / "corpus.jsonl", OUT_DIR / "corpus_manifest.json"
    if not corpus.exists() or not manifest.exists():
        return [], []
    records = [
        r
        for r in (json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines())
        if r["source_id"] not in only
    ]
    sources = json.loads(manifest.read_text(encoding="utf-8"))["sources"]
    report = [s for s in sources if s["id"] not in only]
    return records, report


def build(only: set[str] | None = None) -> int:
    manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unknown = (only or set()) - {s["id"] for s in manifest["sources"]}
    if unknown:
        print(f"Fontes desconhecidas: {sorted(unknown)}")
        return 2
    records, report = _existing(only) if only else ([], [])
    errors = 0
    kept = {s["id"]: s for s in report}
    report = []
    next_id = max((int(r["id"].rsplit(":", 1)[1]) for r in records), default=-1) + 1
    for source in manifest["sources"]:
        if only and source["id"] not in only:
            # Mantém a fonte como estava (trechos e relatório), na ordem do manifesto.
            if source["id"] in kept:
                report.append(kept[source["id"]])
            continue
        entry = {
            "id": source["id"],
            "title": source["title"],
            "type": source["type"],
            "ref": source.get("ref"),
            "tags": source["tags"],
            "documents": 0,
            "chunks": 0,
            "errors": [],
        }
        for url, name, load in documents(source):
            try:
                text = load()
                if not text.strip():
                    raise ValueError("sem conteúdo extraído")
            except (urllib.error.URLError, ValueError, json.JSONDecodeError, OSError) as exc:
                entry["errors"].append(f"{name}: {exc}")
                errors += 1
                continue
            title = doc_title(text, name)
            for section, body in chunks(text, title):
                records.append(
                    {
                        "id": f"{source['id']}:{next_id}",
                        "source_id": source["id"],
                        "source_title": source["title"],
                        "section": section,
                        "url": url,
                        "version": source.get("ref") or "web",
                        "tags": source["tags"],
                        "text": body,
                    }
                )
                entry["chunks"] += 1
                next_id += 1
            entry["documents"] += 1
        status = "ok" if not entry["errors"] else f"{len(entry['errors'])} erro(s)"
        print(
            f"{source['id']:<30} {entry['documents']:>3} docs {entry['chunks']:>5} trechos  "
            f"{status}"
        )
        report.append(entry)

    with (OUT_DIR / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (OUT_DIR / "corpus_manifest.json").write_text(
        json.dumps(
            {
                "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "chunks": len(records),
                "sources": report,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n{len(records)} trechos → {OUT_DIR / 'corpus.jsonl'}")
    if errors:
        print(
            f"{errors} documento(s) com erro: veja corpus_manifest.json (fontes web precisam de "
            "acesso à internet)."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--only":
        sys.exit(build(set(args[1:])))
    sys.exit(build())
