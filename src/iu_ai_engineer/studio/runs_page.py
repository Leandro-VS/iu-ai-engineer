"""HTML da aba Runs do studio, no mesmo visual da aba Run. Funções puras, testáveis sem Gradio.

Clicar numa linha abre o run: cada linha leva `data-iu-job` e o script da página (app.HEAD) passa
o nome para o Gradio.
"""

from __future__ import annotations

from datetime import datetime

from iu_ai_engineer.aws.job_timing import format_seconds
from iu_ai_engineer.studio.run_page import STATUS_COLORS, _e, _num, _usd, phase_label
from iu_ai_engineer.studio.store import RunRecord
from iu_ai_engineer.studio.views import ALL, cost_usd, duration_seconds, status_label


def visible(records: list[RunRecord]) -> list[RunRecord]:
    """Esconde o job de cache que já virou parte de um treino (ele aparece no run do treino)."""
    absorbed = {r.tags.get("iu.cache_job_name") for r in records} - {None, ""}
    return [r for r in records if r.job_name not in absorbed]


def filtered(records: list[RunRecord], project: str = ALL, status: str = ALL) -> list[RunRecord]:
    out = []
    for r in visible(records):
        if project not in (ALL, None, "") and r.project != project:
            continue
        if status not in (ALL, None, "") and status_label(r.status) != status:
            continue
        out.append(r)
    return out


def summary(records: list[RunRecord]) -> str:
    if not records:
        return ""
    running = sum(r.status == "InProgress" for r in records)
    failed = sum(r.status == "Failed" for r in records)
    costs = [c for c in (cost_usd(r) for r in records) if c is not None]
    parts = [f"<b>{len(records)}</b> run{'s' if len(records) != 1 else ''}"]
    if running:
        parts.append(f"<b>{running}</b> em andamento")
    if failed:
        parts.append(f"<b>{failed}</b> com falha")
    if costs:
        parts.append(f"<b>{_e(_usd(sum(costs)))}</b> no total")
    return f'<p class="iu-runs-summary">{" · ".join(parts)}</p>'


def _progress(r: RunRecord) -> str:
    step, total = r.snapshot.get("step"), r.snapshot.get("max_steps")
    if step is None:
        return '<span class="iu-dim">—</span>'
    if not total:
        return _e(step)
    pct = 100 if r.status == "Completed" else min(100, 100 * step / total)
    return (
        f'<span class="iu-mini"><span style="width:{pct:.0f}%"></span></span>'
        f"<span>{_e(step)}/{_e(total)}</span>"
    )


def _started(r: RunRecord) -> str:
    if not r.start_ms:
        return ""
    return datetime.fromtimestamp(r.start_ms / 1000).strftime("%d/%m %H:%M")


def _row(r: RunRecord) -> str:
    bg, fg = STATUS_COLORS.get(r.status, ("#F4F4F5", "#3F3F46"))
    phase = phase_label(r) if r.status == "InProgress" else ""
    loss = r.metrics.get("loss")
    elapsed = duration_seconds(r)
    job = _e(r.job_name)
    model = _e(r.tags.get("iu.base_model", ""))
    if r.tags.get("iu.kind") == "model_cache":
        target = r.tags.get("iu.for_job")
        model = "cache do modelo · " + model + (f" → {_e(target)}" if target else "")
    return (
        f'<tr data-iu-job="{job}">'
        f'<td><a href="#" data-iu-job="{job}" class="iu-job-link">{job}</a>'
        f'<span class="iu-sub">{_e(r.project)}{" · " + model if model else ""}</span></td>'
        f'<td><span class="iu-badge" style="background:{bg};color:{fg}">'
        f"{_e(status_label(r.status))}</span>"
        + (f'<span class="iu-sub">{_e(phase)}</span>' if phase else "")
        + "</td>"
        f'<td class="iu-prog">{_progress(r)}</td>'
        f'<td class="iu-mono">{_e(_num(loss)) if isinstance(loss, int | float) else "—"}</td>'
        f"<td>{_e(r.tags.get('iu.instance_type', ''))}</td>"
        f"<td>{_e(_started(r))}</td>"
        f"<td>{_e(format_seconds(elapsed)) if elapsed else ''}</td>"
        f'<td class="iu-right">{_e(_usd(cost_usd(r)))}</td>'
        "</tr>"
    )


def render(records: list[RunRecord], project: str = ALL, status: str = ALL) -> str:
    # Mais recentes primeiro; a ordem fica estável entre as atualizações.
    rows = sorted(
        filtered(records, project, status), key=lambda r: (-(r.start_ms or 0), r.job_name)
    )
    if not records:
        return (
            '<p class="iu-empty">Nenhum run ainda. Os jobs enviados com '
            "<code>iu-ai-engineer submit</code> aparecem aqui sozinhos.</p>"
        )
    if not rows:
        return f'{summary(visible(records))}<p class="iu-empty">Nenhum run com esses filtros.</p>'
    head = "".join(
        f'<th class="{cls}">{label}</th>'
        for label, cls in (
            ("Job", ""),
            ("Estado", ""),
            ("Progresso", ""),
            ("Loss", ""),
            ("Instância", ""),
            ("Início", ""),
            ("Duração", ""),
            ("Custo", "iu-right"),
        )
    )
    body = "".join(_row(r) for r in rows)
    return (
        f"{summary(rows)}"
        '<div class="iu-table-card"><table class="iu-runs">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        '<p class="iu-hint">Clique num run para abrir o detalhe.</p>'
    )
