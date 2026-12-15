"""Criação e edição do job.yaml preservando comentários (`init` e `set`).

Toda edição passa por aqui, venha do CLI, do agente ou (na F5) do studio: aplica as mudanças,
valida o resultado contra o schema e só então grava o arquivo.
"""

from __future__ import annotations

import io
import json
import shutil
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from iu_ai_engineer.core.job_spec import JobSpec

TEMPLATE = "lora-sft"
# Arquivos copiados de cada template: tudo o que está na pasta dele (job.yaml, train.py,
# requirements*.txt). LLM: lora-sft. ML clássico (F8): tabular.
# Campos que o `init` preenche: identificam o job e não contam como "mudança do template".
INIT_FIELDS = ("name", "project", "task", "base_model", "train_data", "instance_type")


class JobFileError(Exception):
    pass


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def template_dir(name: str = TEMPLATE) -> Path:
    return Path(str(resources.files("iu_ai_engineer") / "templates" / name))


def template_files(name: str = TEMPLATE) -> tuple[str, ...]:
    folder = template_dir(name)
    return tuple(
        sorted(
            p.name
            for p in folder.iterdir()
            if p.is_file() and (p.suffix in (".yaml", ".py", ".txt")) and not p.name.startswith(".")
        )
    )


def template_values(name: str = TEMPLATE) -> dict[str, Any]:
    return yaml.safe_load((template_dir(name) / "job.yaml").read_text(encoding="utf-8"))


def parse_value(raw: str) -> Any:
    """Converte o texto do `chave=valor`: números, true/false e null viram tipos; resto é texto."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        value = yaml.safe_load(raw) if raw.strip() else ""
        return value if isinstance(value, bool | int | float) or value is None else raw


def parse_assignments(items: list[str]) -> list[tuple[str, Any]]:
    out = []
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise JobFileError(f"Use chave=valor (recebido: {item!r})")
        out.append((key.strip(), parse_value(raw)))
    return out


def _get(data: Any, path: list[str]) -> Any:
    for part in path:
        if not isinstance(data, dict) or part not in data:
            return None
        data = data[part]
    return data


def _put(data: Any, path: list[str], value: Any, new_map: type = dict) -> None:
    for part in path[:-1]:
        if part not in data or not isinstance(data[part], dict):
            data[part] = new_map()
        data = data[part]
    data[path[-1]] = value


def _validate(data: dict) -> JobSpec:
    try:
        return JobSpec.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        raise JobFileError(f"O job.yaml ficaria inválido: {problems}") from exc


def set_values(path: Path, assignments: list[tuple[str, Any]], *, dry_run: bool = False) -> list:
    """Aplica `chave=valor` no job.yaml. Valida antes de gravar; devolve (chave, antes, depois)."""
    y = _yaml()
    doc = y.load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise JobFileError(f"{path} não é um mapeamento YAML.")
    plain = json.loads(json.dumps(doc, default=str))
    changes = []
    for key, value in assignments:
        parts = key.split(".")
        before = _get(plain, parts)
        _put(plain, parts, value)
        if before != value:
            changes.append((key, before, value))
    _validate(plain)
    if changes and not dry_run:
        for key, _, value in changes:
            _put(doc, key.split("."), value, CommentedMap)
        buf = io.StringIO()
        y.dump(doc, buf)
        path.write_text(buf.getvalue(), encoding="utf-8")
    return changes


def init_job(
    target: Path, values: dict[str, Any], *, force: bool = False, template: str = TEMPLATE
) -> list[Path]:
    """Copia o template para `target` e preenche os campos do job.yaml. Devolve os arquivos."""
    src = template_dir(template)
    target.mkdir(parents=True, exist_ok=True)
    files = template_files(template)
    existing = [target / f for f in files if (target / f).exists()]
    if existing and not force:
        names = ", ".join(p.name for p in existing)
        raise JobFileError(f"Já existe(m) em {target}: {names}. Use --force para sobrescrever.")

    y = _yaml()
    doc = y.load((src / "job.yaml").read_text(encoding="utf-8"))
    plain = json.loads(json.dumps(doc, default=str))
    for key, value in values.items():
        if value is not None:
            _put(plain, key.split("."), value)
            _put(doc, key.split("."), value, CommentedMap)
    _validate(plain)

    written = []
    for name in files:
        if name == "job.yaml":
            buf = io.StringIO()
            y.dump(doc, buf)
            (target / name).write_text(buf.getvalue(), encoding="utf-8")
        else:
            shutil.copy2(src / name, target / name)
        written.append(target / name)
    return written
