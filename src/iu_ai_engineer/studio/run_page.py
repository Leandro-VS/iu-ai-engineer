"""HTML da aba Run do studio (design "Relatório", com a linha do tempo do "Console").

Funções puras sobre um `RunRecord`, testáveis sem Gradio. Todo valor que vem do S3, do plano ou do
SageMaker passa por `escape` antes de entrar no HTML.
"""

from __future__ import annotations

from html import escape
from typing import Any

from iu_ai_engineer.aws.job_timing import format_seconds
from iu_ai_engineer.studio.store import RunRecord
from iu_ai_engineer.studio.views import (
    JOB_FIELDS,
    JOB_TAGS,
    cache_cost,
    cost_usd,
    duration_seconds,
    status_label,
)

# Cores do selo de estado: (fundo, texto), contraste AA.
STATUS_COLORS = {
    "InProgress": ("#E0E7FF", "#3730A3"),
    "Completed": ("#DCFCE7", "#166534"),
    "Failed": ("#FEE2E2", "#991B1B"),
    "Stopped": ("#F4F4F5", "#3F3F46"),
    "Stopping": ("#FEF3C7", "#92400E"),
}
TRAIN_KEYS = {"train", "Training"}  # a fase de treino fica em destaque na linha do tempo
CACHE_COLOR = "#0F766E"  # job de cache do modelo, antes do treino


def is_cache(rec: RunRecord) -> bool:
    """Run de um job de cache do modelo (baixa do Hub para o cache central), não de um treino."""
    return rec.tags.get("iu.kind") == "model_cache"


def is_tabular(rec: RunRecord) -> bool:
    """ML clássico (F8): rodadas (árvores) em vez de passos, sem GPU."""
    from iu_ai_engineer.core import tasks

    return tasks.is_tabular(rec.tags.get("iu.task") or "")


def step_word(rec: RunRecord, plural: bool = False) -> str:
    word = "rodada" if is_tabular(rec) else "passo"
    return word + ("s" if plural else "")


def phase_label(rec: RunRecord) -> str:
    """Fase para mostrar; no job de cache, a execução no container é o download do modelo."""
    label = rec.snapshot.get("phase_label") or status_label(rec.status)
    if is_cache(rec) and rec.tags.get("iu.phase") == "Training":
        return "Baixando o modelo do Hub"
    return label


def cache_of(rec: RunRecord) -> dict:
    """Job de cache que precedeu este treino (tempo e custo), se houve um."""
    return rec.tag_json("iu.cache") or {}


PHASE_GREYS = ("#D4D4D8", "#A1A1AA", "#E4E4E7", "#C4C4CC")
# O endereço do modelo entra na lista do training job pelo `model_rows` (com o texto certo para
# cada estado), não como as tags cruas.
MODEL_TAGS = {"iu.model_artifacts", "iu.output_path"}


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _num(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}g}" if isinstance(value, int | float) else "—"


def _usd(value: float | None) -> str:
    return f"US$ {value:.2f}".replace(".", ",") if value is not None else "—"


def _gib(value: float | None) -> str:
    return f"{value:.1f} GiB".replace(".", ",") if value is not None else "—"


def _pct_diff(real: float | None, estimated: float | None) -> str:
    if real is None or not estimated:
        return ""
    diff = 100 * (real - estimated) / estimated
    return "= estimativa" if abs(diff) < 0.5 else f"{diff:+.0f}% vs. estimativa"


# --- título -------------------------------------------------------------------------------------


def title(rec: RunRecord | None) -> str:
    if rec is None:
        return ""
    bg, fg = STATUS_COLORS.get(rec.status, ("#F4F4F5", "#3F3F46"))
    if is_cache(rec):
        parts = (rec.project, "cache do modelo", rec.tags.get("iu.base_model"))
    else:
        parts = (rec.project, rec.tags.get("iu.task"), rec.tags.get("iu.base_model"))
    eyebrow = " · ".join(_e(v) for v in parts if v)
    return (
        f'<div class="iu-eyebrow">{eyebrow}</div>'
        f'<div class="iu-h1row"><h1 class="iu-h1">{_e(rec.job_name)}</h1>'
        f'<span class="iu-badge" style="background:{bg};color:{fg}">'
        f"{_e(status_label(rec.status))}</span></div>"
    )


# --- corpo -------------------------------------------------------------------------------------


def body(rec: RunRecord | None) -> str:
    if rec is None:
        return '<p class="iu-empty">Escolha um run na lista (aba Runs) ou no seletor acima.</p>'
    parts = [summary(rec), error(rec), timeline(rec), numbers(rec)]
    return "".join(p for p in parts if p)


def _cache_summary(rec: RunRecord) -> str:
    b = lambda text: f"<b>{_e(text)}</b>"  # noqa: E731
    model = rec.tags.get("iu.base_model") or "o modelo"
    target = rec.tags.get("iu.for_job")
    elapsed = duration_seconds(rec)
    cost = cost_usd(rec)
    if rec.status == "InProgress":
        text = f"Baixando {b(model)} do Hugging Face para o cache central"
        text += f" · rodando há {b(format_seconds(elapsed))}." if elapsed else "."
        if target:
            text += f" O treino {b(target)} é enviado quando o cache terminar."
    elif rec.status == "Completed":
        text = f"{b(model)} está no cache central"
        text += f" (levou {b(format_seconds(elapsed))})." if elapsed else "."
        if target:
            text += f" Próximo passo: o treino {b(target)}."
    else:
        text = f"O job de cache de {b(model)} terminou como {_e(status_label(rec.status))}."
    if cost is not None:
        text += f" Custou {b(_usd(cost))}" + (" até agora." if rec.status == "InProgress" else ".")
    return f'<p class="iu-summary">{text}</p>'


def _cache_sentence(rec: RunRecord) -> str:
    """Frase para o treino que precisou baixar o modelo antes."""
    info = cache_of(rec)
    if not info:
        return ""
    details = [
        d
        for d in (
            _e(info.get("job")),
            _e(format_seconds(info["seconds"])) if info.get("seconds") else "",
            _e(_usd(info["cost_usd"])) if info.get("cost_usd") is not None else "",
        )
        if d
    ]
    return " Antes do treino, o modelo foi baixado para o cache central" + (
        f" ({', '.join(details)})." if details else "."
    )


def summary(rec: RunRecord) -> str:
    if is_cache(rec):
        return _cache_summary(rec)
    snap = rec.snapshot
    step, total = snap.get("step"), snap.get("max_steps")
    loss = (snap.get("metrics") or {}).get("loss", rec.metrics.get("loss"))
    elapsed = duration_seconds(rec)
    cost = cost_usd(rec)
    b = lambda text: f"<b>{_e(text)}</b>"  # noqa: E731
    if rec.status == "InProgress":
        phase = snap.get("phase_label") or "Em andamento"
        text = (
            f"{_e(phase)} · job rodando há {b(format_seconds(elapsed))}" if elapsed else _e(phase)
        )
        if step is not None:
            text += (
                f", na {step_word(rec)} {b(step)}" if is_tabular(rec) else f", no passo {b(step)}"
            )
            text += f" de {b(total)}" if total else ""
        if isinstance(loss, int | float):
            text += f", com loss {b(_num(loss))}"
        text += "."
        if cost is not None:
            text += f" Custou {b(_usd(cost))} até agora."
    elif rec.status == "Completed":
        text = f"Concluído em {b(format_seconds(elapsed))}" if elapsed else "Concluído"
        if step is not None:
            text += f", {b(step)} {step_word(rec, plural=True)}"
        if isinstance(loss, int | float):
            text += f", loss final {b(_num(loss))}"
        text += "."
        if cost is not None:
            text += f" Custou {b(_usd(cost))}."
    else:
        label = status_label(rec.status)
        text = (
            f"{_e(label)} depois de {b(format_seconds(elapsed))}." if elapsed else f"{_e(label)}."
        )
        if cost is not None:
            text += f" Custou {b(_usd(cost))}."
    text += _cache_sentence(rec)
    return f'<p class="iu-summary">{text}</p>'


def phases(rec: RunRecord) -> list[dict]:
    """Fases para a linha do tempo: as do relatório final (com o detalhe do treino) ou, com o
    job rodando, as transições do SageMaker até agora (a última, aberta, cresce a cada sync)."""
    final = rec.report.get("segments") or []
    if final:
        items = [
            {"key": s.get("key"), "label": s.get("label"), "seconds": s.get("seconds") or 0}
            for s in final
            if (s.get("seconds") or 0) >= 1
        ]
    else:
        items = [p for p in (rec.tag_json("iu.phases") or []) if isinstance(p, dict)]
    if is_cache(rec):
        # No job de cache, a "execução no container" é o download do modelo.
        for p in items:
            if p.get("key") in TRAIN_KEYS:
                p["label"] = "Download do modelo do Hub"
    info = cache_of(rec)
    if info.get("seconds"):
        # Treino que esperou o cache: o job de cache vira a primeira fase.
        items.insert(0, {"key": "cache", "label": "Cache do modelo", "seconds": info["seconds"]})
    return items


def timeline(rec: RunRecord) -> str:
    snap = rec.snapshot
    step, total = snap.get("step"), snap.get("max_steps")
    metrics = snap.get("metrics") or {}
    if rec.status == "Completed":
        pct = 100.0
    elif step is not None and total:
        pct = min(100.0, 100.0 * step / total)
    else:
        pct = 0.0
    word = step_word(rec).capitalize()
    head = (
        f"<b>{word} {_e(step)} de {_e(total)}</b>"
        if step is not None and total
        else (
            f"<b>{word} {_e(step)}</b>"
            if step is not None
            else f"<b>Sem {step_word(rec, plural=True)} ainda</b>"
        )
    )
    shown = [f"{_e(k)} {_e(_num(v))}" for k, v in metrics.items() if isinstance(v, int | float)]
    if shown:
        head += " · " + " · ".join(shown)
    right = _e(phase_label(rec))
    if is_cache(rec):
        head = "<b>Job de cache do modelo</b> · sem passos de treino"

    items = phases(rec)
    total_s = sum(p.get("seconds") or 0 for p in items) or 1
    bars, legend = [], []
    for i, p in enumerate(items):
        seconds = p.get("seconds") or 0
        train = p.get("key") in TRAIN_KEYS
        if p.get("key") == "cache":
            color = CACHE_COLOR
        else:
            color = "#4338CA" if train else PHASE_GREYS[i % len(PHASE_GREYS)]
        open_ = p.get("open")
        bars.append(
            f'<div class="iu-seg{" iu-open" if open_ else ""}" '
            f'style="flex:{max(seconds, total_s * 0.01):.1f};background:{color}" '
            f'title="{_e(p.get("label"))}: {_e(format_seconds(seconds))}"></div>'
        )
        label = f"{_e(p.get('label'))} {_e(format_seconds(seconds))}"
        if open_:
            label += " (em curso)"
        legend.append(
            f'<span class="{"iu-leg-train" if train else ""}">'
            f'<i style="background:{color}"></i>{label}</span>'
        )
    if not items:
        bars.append('<div class="iu-seg" style="flex:1;background:#F4F4F5"></div>')
        legend.append("<span>As fases aparecem quando o SageMaker começar o job.</span>")

    elapsed = duration_seconds(rec)
    billable = rec.report.get("billable_seconds") or snap.get("billable_seconds")
    foot = ""
    if elapsed:
        foot = f"Total {_e(format_seconds(elapsed))}"
        if billable:
            foot += f" · {_e(format_seconds(billable))} faturados"
        if cache_of(rec).get("seconds"):
            foot += f" · mais {_e(format_seconds(cache_of(rec)['seconds']))} do cache do modelo"
    return (
        '<section class="iu-card iu-timeline"><h2 class="iu-h2">Linha do tempo</h2>'
        f'<div class="iu-tl-head"><span>{head}</span><span>{right}</span></div>'
        + (
            ""
            if is_cache(rec)  # job de cache não tem passos de treino
            else f'<div class="iu-progress"><div style="width:{pct:.0f}%"></div></div>'
        )
        + f'<div class="iu-segs">{"".join(bars)}</div>'
        f'<div class="iu-legend">{"".join(legend)}</div>'
        + (f'<div class="iu-foot">{foot}</div>' if foot else "")
        + "</section>"
    )


def numbers(rec: RunRecord) -> str:
    m = rec.metrics
    real = m.get("iu.gpu_peak_reserved_gib")
    estimated = m.get("iu.gpu_estimated_gib") or (rec.sizing.get("memory") or {}).get("total")
    if real is not None:
        mem_main, mem_sub = _gib(real), _pct_diff(real, estimated) or "pico real"
    elif estimated is not None:
        pending = "real ao fim do treino" if rec.status == "InProgress" else "real não medido"
        mem_main, mem_sub = _gib(estimated), f"estimada · {pending}"
    else:
        mem_main, mem_sub = "—", ""

    gpu, cpu, ram = m.get("sys.gpu_pct"), m.get("sys.cpu_pct"), m.get("sys.memory_pct")
    cw_error = rec.tags.get("iu.system_metrics_error")
    if cw_error and "GetMetricData" in cw_error:
        use_main = "sem permissão"
        use_sub = (
            "falta cloudwatch:GetMetricData na política iu-ai-engineer-data-scientist "
            "(guia de setup)"
        )
        if rec.status != "InProgress":
            use_sub += "; depois de liberar, use ↻ Atualizar neste run"
    elif cw_error:
        use_main, use_sub = "indisponível", cw_error
    elif gpu is not None or cpu is not None:
        use_main = f"GPU {gpu:.0f}%" if gpu is not None else f"CPU {cpu:.0f}%"
        extra = [f"CPU {cpu:.0f}%" if gpu is not None and cpu is not None else "", ""]
        if ram is not None:
            extra[1] = f"memória {ram:.0f}%"
        use_sub = " · ".join(x for x in extra if x)
    else:
        use_main, use_sub = "—", ""

    cost = cost_usd(rec)
    rate = (rec.report.get("cost") or {}).get("usd_per_hour")
    final = "iu.cost_usd" in m or rec.snapshot.get("cost_is_final")
    cost_sub = (f"US$ {rate:.3f}/h".replace(".", ",") if rate else "") or (
        "" if final else "até agora"
    )
    extra = cache_cost(rec)
    if extra:
        cost_sub = f"inclui {_usd(extra)} do cache do modelo" + (
            f" · {cost_sub}" if cost_sub else ""
        )

    train_real = m.get("iu.train_seconds")
    train_est = m.get("iu.train_seconds_estimated") or rec.sizing.get("train_seconds")
    if train_real is not None:
        train_main = format_seconds(train_real)
        train_sub = f"estimado {format_seconds(train_est)}" if train_est else ""
    else:
        train_main = "em andamento" if rec.status == "InProgress" else "não rodou"
        train_sub = f"estimado {format_seconds(train_est)}" if train_est else ""

    # O CloudWatch publica o uso da instância em médias de 1 min, com 1 a 2 min de atraso.
    cw_note = "" if cw_error else "CloudWatch: média por minuto, chega com 1 a 2 min de atraso"
    cells = [
        ("Memória GPU", mem_main, mem_sub, ""),
        ("Uso da instância", use_main, use_sub, cw_note),
        ("Custo", _usd(cost), cost_sub, ""),
        ("Tempo de treino", train_main, train_sub, ""),
    ]
    style = ""
    if is_cache(rec):  # job em CPU que só baixa o modelo: sem GPU nem treino
        cells = [cells[1], cells[2]]
        style = ' style="grid-template-columns: repeat(2, minmax(0, 1fr))"'
    elif is_tabular(rec):  # ML clássico em CPU: sem memória de GPU
        cells = cells[1:]
        style = ' style="grid-template-columns: repeat(3, minmax(0, 1fr))"'
    html = "".join(
        f'<div class="iu-num"><span class="iu-num-label">{_e(a)}</span>'
        f'<span class="iu-num-value">{_e(b)}</span><span class="iu-num-sub">{_e(c)}</span>'
        + (f'<span class="iu-num-note">{_e(d)}</span>' if d else "")
        + "</div>"
        for a, b, c, d in cells
    )
    return f'<section class="iu-numbers"{style}>{html}</section>'


def model_rows(rec: RunRecord) -> list[tuple[str, str]]:
    """Onde está (ou vai ficar) o modelo treinado, como linhas da seção Training job."""
    artifacts = rec.tags.get("iu.model_artifacts")
    if rec.status == "Completed" and artifacts:
        rows = [("Modelo treinado", artifacts)]
        size = rec.tags.get("iu.model_bytes")
        note = [f"{int(size) / 2**20:.1f} MB".replace(".", ",")] if size else []
        if rec.tags.get("iu.model_id"):
            note.append("Logged model no MLflow; os pesos ficam no S3")
        if note:
            rows.append(("", " · ".join(note)))
        return rows
    if rec.status == "InProgress":
        output = rec.tags.get("iu.output_path")
        if output:
            path = f"{output.rstrip('/')}/{rec.job_name}/output/model.tar.gz"
            return [("Modelo treinado", f"{path} (quando o job terminar)")]
        return [("Modelo treinado", "sai no S3 quando o job terminar")]
    if rec.status in ("Failed", "Stopped"):
        return [("Modelo treinado", "nenhum (o job não terminou com sucesso)")]
    return []


def error(rec: RunRecord) -> str:
    err = rec.error
    hint = (
        f'<p class="iu-muted">Para diagnosticar com o agente: "o job {_e(rec.job_name)} '
        'falhou, o que aconteceu?"</p>'
        if rec.status in ("Failed", "Stopped")
        else ""
    )
    if err:
        return (
            '<section class="iu-card iu-error">'
            f'<h2 class="iu-h2">Erro: <code>{_e(err.get("code"))}</code></h2>'
            f"<p><b>Causa:</b> {_e(err.get('message'))}</p>"
            f"<p><b>Como corrigir:</b> {_e(err.get('fix'))}</p>{hint}</section>"
        )
    reason = rec.tags.get("iu.failure_reason")
    if reason:
        return (
            '<section class="iu-card iu-error"><h2 class="iu-h2">Falha</h2>'
            f"<pre>{_e(reason)}</pre>{hint}</section>"
        )
    return ""


# --- training job e logs ------------------------------------------------------------------------


def job(rec: RunRecord | None) -> str:
    if rec is None:
        return ""
    if is_cache(rec):
        rows = [
            (label, rec.tags[key])
            for label, key in (
                ("Modelo", "iu.base_model"),
                ("Commit", "iu.cache_commit"),
                ("Destino no cache", "iu.cache_uri"),
                ("Para o treino", "iu.for_job"),
                ("Instância", "iu.instance_type"),
            )
            if rec.tags.get(key)
        ]
    else:
        rows = model_rows(rec)
        rows += [(label, rec.params[key]) for label, key in JOB_FIELDS if rec.params.get(key)]
    for label, key in JOB_TAGS:
        value = rec.tags.get(key)
        if value and key not in MODEL_TAGS:
            rows.append((label, value.rsplit("/", 1)[-1] if key == "iu.image" else value))
    items = "".join(
        f"<dt>{_e(a)}</dt>"
        + (
            f'<dd class="iu-mono">{_e(b)}</dd>'
            if str(b).startswith("s3://")
            else f"<dd>{_e(b)}</dd>"
        )
        for a, b in rows
    )
    return f'<section class="iu-job"><h2 class="iu-h2">Training job</h2><dl>{items}</dl></section>'


def logs(text: str) -> str:
    return f'<pre class="iu-logs">{_e(text)}</pre>' if text else ""
