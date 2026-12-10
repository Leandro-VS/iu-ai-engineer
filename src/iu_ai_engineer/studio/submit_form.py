"""Lógica da aba Submeter do studio (F5), sem Gradio: testável sozinha.

Fluxo (o mesmo do CLI e do agente, só que pela interface):
1. Escolher um `job.yaml` existente (procurado na pasta de trabalho do studio).
2. Editar os campos no formulário. "Salvar e revisar" grava **só o que mudou** no arquivo, pelo
   mesmo caminho do `iu-ai-engineer set` (valida pelo schema e preserva os comentários), e monta o
   plano a partir do arquivo gravado.
3. Submeter exige a confirmação do plano revisado: o plano é montado de novo na hora e, se o hash
   mudou (o arquivo foi editado por fora, o ambiente mudou), a submissão é recusada.
4. A submissão roda em segundo plano (envio de datasets locais, job de cache em cache miss) e a
   aba acompanha pelo log.

O studio nunca cria um job do zero: isso é o `init` (ou o agente).
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from iu_ai_engineer.core import job_file
from iu_ai_engineer.core.job_spec import JobSpec

JOB_FILENAMES = ("job.yaml", "job.yml")
SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "venv", "env", "dist", "build"}
MAX_DEPTH = 4
MAX_FILES = 200
TASKS = ("sft-lora", "sft-qlora")

# Campos do formulário: (chave no job.yaml, rótulo, tipo). Tipos: text, optional (texto que vira
# null quando vazio), choice, bool, int, float, hours (segundos no arquivo, horas na tela).
FIELDS: tuple[tuple[str, str, str], ...] = (
    ("name", "Nome do job", "text"),
    ("project", "Projeto", "text"),
    ("task", "Tarefa", "choice"),
    ("base_model", "Modelo base (Hub org/nome ou s3://)", "text"),
    ("base_model_revision", "Revisão do modelo (branch, tag ou commit)", "text"),
    ("train_data", "Dataset de treino (s3:// ou arquivo local)", "text"),
    ("validation_data", "Dataset de validação (opcional)", "optional"),
    ("instance_type", "Instância", "choice"),
    ("limits.max_run_seconds", "Duração máxima (horas)", "hours"),
    ("limits.max_cost_usd", "Teto de custo (US$)", "float"),
    ("limits.use_spot", "Usar spot (mais barato, pode ser interrompido)", "bool"),
    ("checkpoints.enabled", "Checkpoints no S3", "bool"),
    ("checkpoints.save_steps", "Salvar checkpoint a cada N passos", "int"),
    ("warm_pool.keep_alive_minutes", "Warm pool (minutos; 0 = desligado)", "int"),
    ("use_model_cache", "Usar o cache central de modelos", "bool"),
    ("execution_role", "Execution role (opcional)", "optional"),
    ("tracking_bucket", "Bucket de tracking (opcional)", "optional"),
    ("image_uri", "Imagem (opcional; vazio = resolvida pelo framework)", "optional"),
    ("framework.version", "Versão do PyTorch da DLC", "text"),
)
KEYS = tuple(key for key, _, _ in FIELDS)
KINDS = {key: kind for key, _, kind in FIELDS}


class FormError(Exception):
    pass


# ---- arquivos -------------------------------------------------------------------------------


def _package_dir() -> Path:
    import iu_ai_engineer

    return Path(iu_ai_engineer.__file__).resolve().parent


def find_job_files(root: Path, max_depth: int = MAX_DEPTH) -> list[Path]:
    """`job.yaml` dentro da pasta de trabalho (sem pastas ocultas, venvs e afins).

    O template do próprio pacote (`templates/lora-sft/job.yaml`) fica de fora: aberto o studio
    na raiz do repo do iu-ai-engineer, ele não pode ser editado por engano.
    """
    root = root.resolve()
    package = _package_dir()
    found: list[Path] = []
    for current, dirs, files in os.walk(root):
        if Path(current).resolve().is_relative_to(package):
            dirs[:] = []
            continue
        depth = len(Path(current).relative_to(root).parts)
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS and depth < max_depth
        )
        for name in JOB_FILENAMES:
            if name in files:
                found.append(Path(current) / name)
        if len(found) >= MAX_FILES:
            break
    return sorted(found)


def job_label(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        rel = path
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        name = data.get("name") if isinstance(data, dict) else None
    except Exception:
        name = None
    return f"{rel} · {name}" if name else str(rel)


def find_by_name(root: Path, name: str) -> Path | None:
    """O `job.yaml` cujo `name` é este (para "novo run a partir deste")."""
    for path in find_job_files(root):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        if isinstance(data, dict) and data.get("name") == name:
            return path
    return None


def resolve_job_path(root: Path, value: str) -> Path:
    """Caminho escolhido na tela → arquivo dentro da pasta de trabalho (recusa o resto)."""
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if path.name not in JOB_FILENAMES:
        raise FormError(f"Escolha um arquivo job.yaml (recebido: {path.name}).")
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise FormError(f"{path} está fora da pasta do studio ({root}).") from exc
    if not path.exists():
        raise FormError(f"{path} não existe.")
    return path


# ---- formulário ↔ job.yaml ------------------------------------------------------------------


def _get(data: dict[str, Any], key: str) -> Any:
    for part in key.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(part)  # type: ignore[assignment]
    return data


def effective(path: Path) -> dict[str, Any]:
    """Valores efetivos do job (com os defaults do schema). Se o arquivo estiver inválido,
    usa o que está escrito e marca o erro em `_error`."""
    raw = job_file.read_values(path)
    try:
        data = JobSpec.model_validate(raw).model_dump(mode="json")
        data["_error"] = None
    except ValidationError as exc:
        data = raw
        data["_error"] = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
    return data


def to_form(data: dict[str, Any]) -> dict[str, Any]:
    """Valores do job → valores dos campos da tela."""
    out: dict[str, Any] = {}
    for key, kind in KINDS.items():
        value = _get(data, key)
        if kind == "hours":
            out[key] = round(value / 3600, 2) if isinstance(value, int | float) else None
        elif kind in ("optional", "text"):
            out[key] = "" if value is None else str(value)
        else:
            out[key] = value
    hps = data.get("hyperparameters") or {}
    out["hyperparameters"] = [[k, _hp_text(v)] for k, v in hps.items()]
    return out


def _hp_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _normalize(kind: str, value: Any) -> Any:
    if kind == "optional":
        text = (value or "").strip() if isinstance(value, str) else value
        return text or None
    if kind == "text":
        return (value or "").strip() or None
    if kind == "hours":
        if value in (None, ""):
            return None
        return int(round(float(value) * 3600))
    if kind == "int":
        return None if value in (None, "") else int(value)
    if kind == "float":
        return None if value in (None, "") else float(value)
    if kind == "bool":
        return bool(value)
    return value


def hp_rows(rows: Any) -> dict[str, Any]:
    """Tabela de hiperparâmetros da tela (lista de [chave, valor] ou DataFrame) → dict."""
    if rows is None:
        return {}
    if hasattr(rows, "values") and hasattr(rows, "columns"):  # pandas.DataFrame
        rows = rows.values.tolist()
    out: dict[str, Any] = {}
    for row in rows:
        if not row or len(row) < 2:
            continue
        key = str(row[0] if row[0] is not None else "").strip()
        raw = "" if row[1] is None else str(row[1]).strip()
        if not key:
            continue
        if "." in key or " " in key:
            raise FormError(f"Hiperparâmetro inválido: {key!r} (sem pontos nem espaços).")
        if key in out:
            raise FormError(f"Hiperparâmetro repetido: {key}.")
        out[key] = job_file.parse_value(raw)
    return out


def diff_form(
    current: dict[str, Any], form: dict[str, Any]
) -> tuple[list[tuple[str, Any]], list[str]]:
    """(atribuições, remoções) para levar o arquivo ao que está na tela. Só o que mudou."""
    assignments: list[tuple[str, Any]] = []
    removals: list[str] = []
    for key, kind in KINDS.items():
        if key not in form:
            continue
        new = _normalize(kind, form[key])
        old = _get(current, key)
        if kind == "float" and old is not None:
            old = float(old)
        if new == old:
            continue
        if new is None:
            if kind == "optional":
                removals.append(key)
            else:
                label = dict((k, lbl) for k, lbl, _ in FIELDS)[key]
                raise FormError(f"Preencha o campo “{label}”.")
        else:
            assignments.append((key, new))
    if "hyperparameters" in form:
        new_hps = hp_rows(form["hyperparameters"])
        old_hps = current.get("hyperparameters") or {}
        for k, v in new_hps.items():
            if old_hps.get(k) != v:
                assignments.append((f"hyperparameters.{k}", v))
        removals += [f"hyperparameters.{k}" for k in old_hps if k not in new_hps]
    return assignments, removals


def save(path: Path, form: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """Grava no job.yaml só o que mudou (valida antes; preserva comentários)."""
    current = effective(path)
    assignments, removals = diff_form(current, form)
    if not assignments and not removals:
        return []
    try:
        return job_file.set_values(path, assignments, remove=removals)
    except job_file.JobFileError as exc:
        raise FormError(str(exc)) from exc


def changes_html(changes: list[tuple[str, Any, Any]]) -> str:
    if not changes:
        return '<p class="iu-muted">Nada mudou no job.yaml; o plano é do arquivo como está.</p>'
    rows = "".join(
        f"<tr><td><code>{escape(k)}</code></td><td>{escape(_show(b))}</td>"
        f"<td>{escape(_show(a))}</td></tr>"
        for k, b, a in changes
    )
    return (
        '<p class="iu-muted">Gravado no job.yaml (comentários preservados):</p>'
        '<table class="iu-kv"><thead><tr><th>Campo</th><th>Antes</th><th>Depois</th></tr>'
        f"</thead><tbody>{rows}</tbody></table>"
    )


def _show(value: Any) -> str:
    return "(removido)" if value is None else str(value)


# ---- plano ----------------------------------------------------------------------------------


def _usd(value: float | None) -> str:
    return "n/d" if value is None else f"US$ {value:.2f}"


def plan_html(plan: Any, rendered: str) -> str:
    """Resumo do plano para a tela (o texto completo do CLI vai junto, recolhido)."""
    spec = plan.config["spec"]
    limits = spec.get("limits") or {}
    cost = plan.cost
    if plan.ready:
        banner = (
            '<div class="iu-banner iu-ok"><b>Plano pronto para submeter.</b> Confira o custo e '
            "os avisos e confirme abaixo.</div>"
        )
    else:
        banner = (
            '<div class="iu-banner iu-bad"><b>O plano tem bloqueios.</b> Corrija os itens abaixo '
            "(no formulário ou no job.yaml) e revise de novo.</div>"
        )
    numbers = [
        ("Instância", escape(str(spec.get("instance_type")))),
        ("Preço", f"{_usd(cost.usd_per_hour)}/h" if cost.usd_per_hour else "n/d"),
        ("Pior caso", _usd(cost.worst_case_usd)),
        ("Teto de custo", _usd(cost.max_cost_usd)),
        ("Duração máx.", f"{(limits.get('max_run_seconds') or 0) / 3600:.1f} h"),
        ("Spot", "sim" if limits.get("use_spot") else "não"),
    ]
    cells = "".join(
        f'<div><span class="iu-muted">{k}</span><br><b>{v}</b></div>' for k, v in numbers
    )
    parts = [banner, f'<div class="iu-numbers" style="{GRID}">{cells}</div>']
    if plan.violations:
        items = "".join(
            f"<li><b>{escape(v.get('message', ''))}</b>"
            + (f"<br><span class='iu-muted'>→ {escape(v['fix'])}</span>" if v.get("fix") else "")
            + "</li>"
            for v in plan.violations
        )
        parts.append(f'<h3 class="iu-h3">Bloqueios</h3><ul class="iu-list">{items}</ul>')
    if plan.warnings:
        items = "".join(f"<li>{escape(w)}</li>" for w in plan.warnings)
        parts.append(f'<h3 class="iu-h3">Avisos</h3><ul class="iu-list">{items}</ul>')
    if plan.diff_vs_last_run:
        rows = "".join(
            f"<tr><td><code>{escape(c.key)}</code></td><td>{escape(str(c.before))}</td>"
            f"<td>{escape(str(c.after))}</td></tr>"
            for c in plan.diff_vs_last_run
        )
        parts.append(
            f'<h3 class="iu-h3">Mudou desde o último run ({escape(str(plan.last_run))})</h3>'
            '<table class="iu-kv"><thead><tr><th>Campo</th><th>Antes</th><th>Agora</th></tr>'
            f"</thead><tbody>{rows}</tbody></table>"
        )
    parts.append(
        f'<details class="iu-details"><summary>Plano completo (hash {escape(plan.hash)})</summary>'
        f"<pre>{escape(rendered)}</pre></details>"
    )
    return "".join(parts)


GRID = "grid-template-columns: repeat(auto-fit, minmax(130px, 1fr))"


# ---- submissão em segundo plano -------------------------------------------------------------


@dataclass
class Submission:
    """Uma submissão feita pelo studio. A aba lê `status`, `lines` e `job_name`."""

    path: str
    plan_hash: str
    status: str = "enviando"  # enviando | enviado | erro
    lines: list[str] = field(default_factory=list)
    job_name: str | None = None
    cache_job_name: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def log(self, message: str) -> None:
        stamp = datetime.now(UTC).astimezone().strftime("%H:%M:%S")
        self.lines.append(f"{stamp}  {message}")

    @property
    def active(self) -> bool:
        return self.status == "enviando"


def start_submission(
    path: Path,
    spec: JobSpec,
    plan: Any,
    env: Any,
    submit: Callable[..., Any],
    on_done: Callable[[str], None] | None = None,
) -> Submission:
    """Submete em uma thread. Em cache miss espera o job de cache (como no terminal): o studio
    precisa ficar aberto até o treino ser enviado."""
    sub = Submission(path=str(path), plan_hash=plan.hash)
    sub.log(f"Submetendo {spec.name} (plano {plan.hash})")

    def run() -> None:
        try:
            result = submit(
                spec,
                plan,
                path.parent,
                env,
                log=sub.log,
                wait_cache=True,
                interactive_upload=True,
            )
        except Exception as exc:
            sub.error = str(exc)
            sub.status = "erro"
            sub.log(f"Falhou: {exc}")
        else:
            sub.job_name = result.job_name
            sub.cache_job_name = getattr(result, "cache_job_name", None)
            sub.status = "enviado"
            sub.log(f"Treino enviado: {result.job_name}")
            if on_done is not None:
                with contextlib.suppress(Exception):
                    on_done(result.job_name)
        finally:
            sub.finished_at = time.time()

    threading.Thread(target=run, daemon=True, name=f"iu-submit-{spec.name}").start()
    return sub


def submission_html(sub: Submission | None) -> str:
    if sub is None:
        return ""
    if sub.status == "enviando":
        head = (
            '<div class="iu-banner iu-wait"><b>Enviando…</b> Mantenha o studio aberto até o '
            "treino ser enviado (em cache miss, o modelo é baixado para o cache antes).</div>"
        )
    elif sub.status == "enviado":
        head = (
            f'<div class="iu-banner iu-ok"><b>Treino enviado: {escape(sub.job_name or "")}</b>. '
            "Ele aparece na aba Runs; o botão abaixo abre o run.</div>"
        )
    else:
        head = (
            f'<div class="iu-banner iu-bad"><b>A submissão falhou.</b> '
            f"{escape(sub.error or '')}</div>"
        )
    log = escape("\n".join(sub.lines[-40:]))
    return f'{head}<pre class="iu-log">{log}</pre>'
