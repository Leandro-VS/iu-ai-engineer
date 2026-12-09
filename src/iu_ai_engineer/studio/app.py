"""UI do studio em Gradio: lista de runs, detalhe do training job e a UI do MLflow embutida.

O studio cuida do que é do SageMaker (estado e fases do job, tempos, custo, configuração do job,
erro classificado, logs do CloudWatch). Gráficos de métricas, hiperparâmetros e comparação de runs
ficam na aba MLflow, que já faz isso bem.

Lê tudo do MLflow local (`RunStore`); a ingestão do S3 roda em paralelo (`StudioSync`). Os logs do
CloudWatch são buscados sob demanda, porque não ficam no MLflow.
"""

from __future__ import annotations

import importlib.util
import time
import warnings
from pathlib import Path
from typing import Any

import gradio as gr

from iu_ai_engineer.studio import run_page, runs_page, views
from iu_ai_engineer.studio.store import RunStore
from iu_ai_engineer.studio.sync import StudioSync

TITLE = "iu-ai-engineer studio"
# A UI do MLflow 3 abre no modo GenAI (traces). Mesma origem: o studio deixa salvo, no navegador,
# o modo "Model training" (chave do próprio MLflow), a menos que o usuário já tenha escolhido.
HEAD = """<script>
try {
  if (!localStorage.getItem("mlflow.workflowType_v1")) {
    localStorage.setItem("mlflow.workflowType_v1", JSON.stringify("machine_learning"));
  }
  // Tema claro por padrão também no MLflow (chave do próprio MLflow; o botão dele continua
  // valendo e a escolha fica salva).
  if (localStorage.getItem("_mlflow_dark_mode_toggle_enabled") === null) {
    localStorage.setItem("_mlflow_dark_mode_toggle_enabled", "false");
  }
  // Aba Runs: clicar numa linha (ou no nome do job) abre o run. O nome vai para uma caixa de
  // texto escondida (#iu-pick), cujo evento "input" o Gradio trata; o sufixo garante o evento
  // mesmo clicando duas vezes no mesmo run.
  document.addEventListener("click", function (e) {
    var row = e.target.closest && e.target.closest("[data-iu-job]");
    if (!row) return;
    e.preventDefault();
    var box = document.querySelector("#iu-pick textarea, #iu-pick input");
    if (!box) return;
    box.value = row.getAttribute("data-iu-job") + "|" + Date.now();
    box.dispatchEvent(new Event("input", {bubbles: true}));
  });
  // Assistente do MLflow escondido também dentro do iframe (além do CSS que o servidor insere),
  // caso o navegador tenha guardado uma página antiga do MLflow.
  document.addEventListener("load", function (e) {
    var t = e.target;
    if (!t || t.tagName !== "IFRAME") return;
    try {
      var doc = t.contentDocument;
      if (doc && !doc.getElementById("iu-hide-assistant")) {
        var st = doc.createElement("style");
        st.id = "iu-hide-assistant";
        st.textContent = "[data-assistant-ui]{display:none!important}";
        (doc.head || doc.documentElement).appendChild(st);
      }
    } catch (x) {}
  }, true);
  // Dica ao passar o mouse no botão com o ícone do MLflow (o gr.Button não tem tooltip).
  document.addEventListener("mouseover", function (e) {
    var b = e.target.closest && e.target.closest("#iu-mlflow-btn");
    if (b && !b.title) b.title = "Abrir este run no MLflow (gráficos, hiperparâmetros, artefatos)";
  });
} catch (e) {}
</script>"""
# Visual da aba Run (design "Relatório" com a linha do tempo do "Console"). O HTML vem de
# run_page.py; aqui ficam o estilo e os ajustes nos componentes do Gradio. Fontes do sistema: a
# rede corporativa costuma bloquear o Google Fonts.
CSS = """
.gradio-container {max-width: 100% !important; margin: 0 !important;
  padding: 0 clamp(16px, 3vw, 40px) !important}
#iu-pick {display: none !important}
.iu-filters {align-items: flex-end !important; gap: 12px !important; max-width: 820px}
.iu-filters > div {background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important}
#iu-sync-btn, #iu-pg-reload, #iu-pg-delete, #iu-pg-confirm, #iu-pg-cancel {
  flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; white-space: nowrap;
  height: 40px !important; border-radius: 999px !important; padding: 0 18px !important;
  font-weight: 600 !important; background: #FFFFFF !important; border: 1px solid #D4D4D8 !important;
  color: #3F3F46 !important; box-shadow: none !important}
#iu-sync-btn:hover, #iu-pg-reload:hover, #iu-pg-cancel:hover {background: #F4F4F5 !important}
#iu-pg-delete, #iu-pg-confirm {color: #B91C1C !important; border-color: #FCA5A5 !important}
#iu-pg-delete:hover, #iu-pg-confirm:hover {background: #FEF2F2 !important}
#iu-pg-confirm {background: #FEE2E2 !important}
.iu-runs-summary {font-size: 16px; color: #3F3F46; margin: 4px 0 14px}
.iu-runs-summary b {color: #18181B}
.iu-table-card {background: #FFFFFF; border: 1px solid #E4E4E7; border-radius: 12px;
  overflow-x: auto}
.iu-runs {width: 100%; border-collapse: collapse !important; font-size: 14px; min-width: 860px;
  border: none !important; margin: 0 !important}
.iu-runs tr, .iu-runs th, .iu-runs td {border-left: none !important;
  border-right: none !important; border-top: none !important}
.iu-runs tr {border-bottom: none !important}
.iu-runs th {text-align: left; font-size: 12px; font-weight: 600; color: #52525B;
  text-transform: uppercase; letter-spacing: .04em; padding: 12px 16px;
  border-bottom: 1px solid #E4E4E7; background: #FAFAFA}
.iu-runs td {padding: 12px 16px; border-bottom: 1px solid #F4F4F5; vertical-align: top;
  color: #27272A}
.iu-runs tbody tr {cursor: pointer}
.iu-runs tbody tr:hover {background: #F8F8FB}
.iu-runs tbody tr:last-child td {border-bottom: none}
.iu-job-link {font-weight: 600; color: #18181B !important; text-decoration: none}
.iu-job-link:hover, .iu-job-link:focus-visible {color: #4338CA !important;
  text-decoration: underline}
.iu-sub {display: block; font-size: 12px; color: #52525B; margin-top: 3px}
.iu-runs .iu-badge {display: inline-block}
.iu-prog {white-space: nowrap}
.iu-prog > span {vertical-align: middle}
.iu-mini {display: inline-block; width: 72px; height: 6px; background: #EEF2F7;
  border-radius: 999px; overflow: hidden; margin-right: 8px}
.iu-mini > span {display: block; height: 100%; background: #4338CA; border-radius: 999px}
.iu-mono {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px}
.iu-right {text-align: right !important}
.iu-dim {color: #A1A1AA}
.iu-hint {font-size: 12px; color: #71717A; margin: 10px 0 0}
#iu-header {display: flex; align-items: center; justify-content: space-between; gap: 16px;
  flex-wrap: wrap; padding: 8px 0 4px}
.iu-brand {font-size: 19px; font-weight: 700; letter-spacing: -0.01em; color: #18181B}
.iu-brand span {color: #4338CA}
.iu-status {font-size: 13px; color: #52525B; overflow-wrap: anywhere}
.iu-status code {font-size: 12px; background: #F4F4F5; padding: 1px 5px; border-radius: 4px}
.iu-status .iu-warn {color: #B45309}
button[role="tab"] {font-size: 14px !important}
.iu-runbar {justify-content: flex-end !important}
.iu-runbar > div {max-width: 380px !important; background: transparent !important;
  border: none !important; box-shadow: none !important; padding: 0 !important}
footer {display: none !important}
.iu-title-row {align-items: flex-end !important; gap: 10px !important; flex-wrap: wrap !important;
  margin-top: 8px !important}
.iu-title-row > .iu-title {flex: 0 1 auto !important; min-width: 0 !important;
  width: auto !important; padding: 0 0 0 12px !important}
.iu-title-row > .iu-title > div {margin: 0 !important; padding: 0 !important}
.iu-eyebrow {font-size: 13px; color: #4338CA; font-weight: 600; letter-spacing: .04em;
  text-transform: uppercase; margin-bottom: 6px}
.iu-h1row {display: flex; align-items: center; gap: 12px; flex-wrap: wrap}
.iu-h1 {margin: 0 !important; font-size: 34px !important; font-weight: 700 !important;
  letter-spacing: -0.02em; line-height: 1.15 !important; color: #18181B !important}
.iu-badge {font-size: 12px; font-weight: 600; border-radius: 999px; padding: 4px 10px}
#iu-mlflow-btn, #iu-refresh-btn {flex: 0 0 auto !important; min-width: 0 !important;
  width: auto !important; height: 36px !important; border-radius: 999px !important;
  font-weight: 600 !important; box-shadow: none !important; margin-bottom: 1px !important}
#iu-mlflow-btn {padding: 4px 14px 4px 10px !important; gap: 6px !important;
  color: #3730A3 !important;
  background: #EEF2FF !important; border: 1px solid #C7D2FE !important}
#iu-mlflow-btn:hover {background: #E0E7FF !important}
#iu-mlflow-btn img {width: 18px !important; height: 18px !important; margin: 0 !important}
#iu-refresh-btn {padding: 4px 14px !important; color: #3F3F46 !important;
  background: #FFFFFF !important; border: 1px solid #D4D4D8 !important}
#iu-refresh-btn:hover {background: #F4F4F5 !important}
.iu-summary {font-size: 17px; line-height: 1.55; color: #3F3F46; margin: 2px 0 22px;
  max-width: 800px}
.iu-summary b {color: #18181B}
.iu-card {background: #FFFFFF; border: 1px solid #E4E4E7; border-radius: 12px;
  padding: 18px 20px; margin-bottom: 20px; display: flex; flex-direction: column; gap: 10px}
.iu-h2 {margin: 0 !important; font-size: 17px !important; font-weight: 600 !important;
  color: #18181B !important}
.iu-tl-head {display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  font-size: 13px; color: #3F3F46}
.iu-tl-head b {color: #18181B}
.iu-progress {height: 8px; background: #EEF2F7; border-radius: 999px; overflow: hidden}
.iu-progress > div {height: 100%; background: #4338CA; border-radius: 999px;
  transition: width .6s}
.iu-segs {display: flex; height: 12px; gap: 2px; border-radius: 4px; overflow: hidden}
.iu-seg.iu-open {animation: iu-pulse 1.6s ease-in-out infinite}
@keyframes iu-pulse {50% {opacity: .55}}
@media (prefers-reduced-motion: reduce) {.iu-seg.iu-open {animation: none}}
.iu-legend {display: flex; gap: 6px 18px; flex-wrap: wrap; font-size: 12px; color: #52525B}
.iu-legend i {display: inline-block; width: 10px; height: 10px; border-radius: 2px;
  margin-right: 6px; vertical-align: -1px}
.iu-leg-train {color: #3730A3; font-weight: 600}
.iu-foot {font-size: 12px; color: #52525B}
.iu-numbers {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  border-top: 1px solid #E4E4E7; border-bottom: 1px solid #E4E4E7; margin-bottom: 20px}
.iu-num {padding: 16px; display: flex; flex-direction: column; gap: 4px; min-width: 0}
.iu-num + .iu-num {border-left: 1px solid #E4E4E7}
.iu-num-label {font-size: 13px; color: #52525B}
.iu-num-value {font-size: 26px; font-weight: 600; letter-spacing: -0.01em; color: #18181B}
.iu-num-sub {font-size: 12px; color: #52525B; overflow-wrap: anywhere}
.iu-num-note {font-size: 11px; color: #71717A; line-height: 1.4; margin-top: 2px}
@media (max-width: 720px) {.iu-numbers {grid-template-columns: repeat(2, minmax(0, 1fr))}}
.iu-error code {font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 13px; overflow-wrap: anywhere; background: none; padding: 0; color: #27272A}
.iu-muted {font-size: 13px; color: #52525B; margin: 0}
.iu-error {border-color: #FECACA; background: #FEF2F2}
.iu-error p {margin: 0; font-size: 14px; color: #3F3F46}
.iu-error pre {margin: 0; white-space: pre-wrap; font-size: 12px}
.iu-job dl {display: grid; grid-template-columns: minmax(120px, 190px) 1fr; row-gap: 8px;
  column-gap: 12px; margin: 12px 0 0; font-size: 14px}
.iu-job dt {color: #52525B}
.iu-job dd {margin: 0; overflow-wrap: anywhere; color: #18181B}
.iu-job dd.iu-mono {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px}
.iu-logs {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  line-height: 1.6; color: #3F3F46; background: #FAFAFA; border: 1px solid #E4E4E7;
  border-radius: 10px; padding: 12px 14px; white-space: pre-wrap; overflow-wrap: anywhere;
  max-height: 420px; overflow: auto; margin: 0}
.iu-empty {color: #52525B; font-size: 15px; padding: 24px 0}
#iu-logs-btn {align-self: flex-start !important; width: auto !important;
  max-width: 260px !important; border-radius: 999px !important; padding: 6px 16px !important;
  background: #FFFFFF !important; border: 1px solid #D4D4D8 !important; color: #3F3F46 !important;
  font-weight: 600 !important; box-shadow: none !important}
#iu-logs-btn:hover {background: #F4F4F5 !important}
.iu-mlflow-bar {align-items: center !important; justify-content: space-between !important;
  margin: 8px 0 4px !important}
.iu-mlflow-bar > div {background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important}
#iu-home-btn {flex: 0 0 auto !important; width: auto !important; height: 36px !important;
  border-radius: 999px !important; padding: 0 16px !important; font-weight: 600 !important;
  background: #FFFFFF !important; border: 1px solid #D4D4D8 !important; color: #3F3F46 !important;
  box-shadow: none !important}
#iu-home-btn:hover {background: #F4F4F5 !important}
"""
# Ícone do botão: o favicon que vem no próprio pacote do MLflow (o mesmo da aba do navegador).
MLFLOW_ICON = (
    Path(importlib.util.find_spec("mlflow").origin).parent
    / "server"
    / "js"
    / "build"
    / "favicon.ico"
)


def _fresh(mlflow_path: str, route: str) -> str:
    """URL do MLflow que recarrega o iframe a cada clique.

    A página de um run no MLflow não se atualiza sozinha. Sem o `?v=`, abrir de novo o mesmo run
    gera o mesmo HTML, o Gradio não troca o iframe e os gráficos ficam como estavam (vazios, se
    o run foi aberto antes das primeiras métricas).
    """
    return f"{mlflow_path}/?v={time.time_ns()}{route}"


def _iframe(src: str) -> str:
    return (
        f'<iframe src="{src}" title="MLflow" '
        'style="width:100%;height:78vh;border:0;border-radius:8px"></iframe>'
    )


def _status_line(store: RunStore, sync: StudioSync | None) -> str:
    """Cabeçalho do studio: marca à esquerda, bucket e hora da última sincronização à direita."""
    from html import escape

    parts = []
    if sync is not None:
        parts.append(f"<code>s3://{escape(sync.bucket)}/runs/</code>")
        if sync.last_sync:
            parts.append(f"sincronizado às {sync.last_sync.astimezone():%H:%M:%S}")
        errors = [r for r in sync.last_results if r.action == "erro"]
        if errors:
            parts.append(
                f'<span class="iu-warn">⚠ {len(errors)} erro(s) na sincronização: '
                f"{escape(str(errors[0].error))}</span>"
            )
    else:
        parts.append("modo leitura, sem sincronização com a AWS")
    parts.append(f"MLflow em <code>{escape(store.uri)}</code>")
    return (
        '<div id="iu-header"><span class="iu-brand">iu<span>·</span>studio</span>'
        f'<span class="iu-status">{" · ".join(parts)}</span></div>'
    )


def _note(text: str) -> str:
    from html import escape

    return f'<p class="iu-muted">{escape(text)}</p>'


def build_app(
    store: RunStore,
    sync: StudioSync | None = None,
    refresh_seconds: float = 10.0,
    mlflow_path: str | None = None,
    deploy_env: Any = None,
    log_playground: Any = None,
) -> gr.Blocks:
    """`mlflow_path`: onde a UI do MLflow é servida no mesmo endereço (ex.: "/mlflow"); com ele,
    o studio ganha a aba MLflow e o botão "abrir este run na aba MLflow".

    `deploy_env`: acesso aos endpoints de teste (F4); com ele, o studio ganha a aba Playground.
    """

    def records() -> list:
        return store.records()

    def by_name(name: str | None):
        if not name:
            return None
        return next((r for r in records() if r.job_name == name), None)

    experiments_url = f"{mlflow_path}/#/experiments?workflowType=machine_learning"

    # --- callbacks -------------------------------------------------------------------------------

    def refresh(project: str, status: str, current: str | None):
        recs = records()
        names = [r.job_name for r in recs]
        table = runs_page.render(recs, project or views.ALL, status or views.ALL)
        return (
            _status_line(store, sync),
            table,
            gr.update(choices=views.projects(recs)),
            gr.update(choices=views.statuses(recs)),
            gr.update(choices=names, value=current if current in names else None),
        )

    def show_run(name: str | None):
        rec = by_name(name)
        out = [run_page.title(rec), run_page.body(rec), run_page.job(rec)]
        out.append(gr.update(visible=rec is not None))  # training job + logs
        out += [gr.update(visible=rec is not None) for _ in run_buttons]
        return tuple(out)

    def refresh_run(name: str | None):
        """Botão ↻: sincroniza só este run agora (mesmo já finalizado) e redesenha a aba."""
        if name and sync is not None:
            result = sync.refresh_job(name)
            if result.action == "erro":
                gr.Warning(f"Não consegui atualizar {name}: {result.error}")
            else:
                gr.Info(f"{name} atualizado")
        return show_run(name)

    def show_logs(name: str | None):
        if not name:
            return _note("Escolha um run.")
        if sync is None:
            return _note("Logs indisponíveis no modo leitura (sem credenciais da AWS).")
        try:
            return run_page.logs(views.logs_text(sync.logs(name, tail=300)))
        except Exception as exc:  # sem permissão de logs, job sem logs ainda
            return _note(f"Não consegui ler os logs do CloudWatch: {exc}")

    def clear_logs(name: str | None) -> str:
        """Ao trocar de run, os logs do run anterior somem até carregar os do novo."""
        return (
            ""
            if not name
            else _note(f'Clique em "Carregar os últimos logs" para ver os de {name}.')
        )

    def sync_now(project: str, status: str, current: str | None):
        if sync is not None:
            sync.sync_all()
        return refresh(project, status, current)

    def open_in_mlflow(name: str | None):
        """Abre o run dentro da aba MLflow (o studio continua em volta, com as abas)."""
        rec = by_name(name)
        if rec is None:
            return gr.update(), gr.Tabs()
        route = f"#/experiments/{rec.experiment_id}/runs/{rec.run_id}?workflowType=machine_learning"
        return gr.update(value=_iframe(_fresh(mlflow_path, route))), gr.Tabs(selected="mlflow")

    def open_from_url(request: gr.Request):
        """Link direto: `/?run=<job>` abre o run na aba Run; `&tab=mlflow`, já nos gráficos."""
        params = dict(request.query_params) if request is not None else {}
        name, tab = params.get("run"), params.get("tab")
        keep = [gr.update()] if mlflow_path else []
        if not name:
            return gr.update(), gr.Tabs(), *keep
        if by_name(name) is None and sync is not None:
            sync.sync_one(name)  # o job pode ter sido enviado agora, antes da próxima rodada
        if by_name(name) is None:
            gr.Warning(
                f"O run {name} ainda não está no studio. Ele aparece na próxima sincronização."
            )
            return gr.update(), gr.Tabs(), *keep
        choices = [r.job_name for r in records()]
        if tab == "mlflow" and mlflow_path:
            frame_update, tabs_update = open_in_mlflow(name)
            return gr.update(choices=choices, value=name), tabs_update, frame_update
        return gr.update(choices=choices, value=name), gr.Tabs(selected="run"), *keep

    def pick_run(value: str | None):
        """Clique numa linha da aba Runs: abre o run na aba Run."""
        name = (value or "").split("|", 1)[0] or None
        if name is None:
            return gr.update(), gr.Tabs()
        return gr.update(value=name), gr.Tabs(selected="run")

    # --- layout --------------------------------------------------------------------------------

    with warnings.catch_warnings():
        # Gradio 5 avisa que theme/css vão para o launch() no 6.0; o pacote fixa gradio<6.
        warnings.simplefilter("ignore", DeprecationWarning)
        # Fontes do sistema: o tema padrão busca fontes no Google, que a rede corporativa bloqueia.
        theme = gr.themes.Base(
            primary_hue="indigo",
            neutral_hue="zinc",
            radius_size="md",
            font=["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
            font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
        )
        demo = gr.Blocks(title=TITLE, css=CSS, theme=theme, head=HEAD, fill_width=True)
    with demo:
        status_md = gr.HTML(_status_line(store, sync))
        with gr.Tabs() as tabs:
            with gr.Tab("Runs", id="runs"):
                gr.HTML('<h1 class="iu-h1" style="margin-top:8px !important">Runs</h1>')
                with gr.Row(elem_classes="iu-filters"):
                    project = gr.Dropdown(
                        choices=[views.ALL], value=views.ALL, label="Projeto", scale=2
                    )
                    status = gr.Dropdown(
                        choices=[views.ALL], value=views.ALL, label="Estado", scale=2
                    )
                    sync_btn = gr.Button(
                        "Sincronizar agora", elem_id="iu-sync-btn", scale=0, min_width=0
                    )
                table = gr.HTML(runs_page.render([]))
                pick = gr.Textbox(elem_id="iu-pick", show_label=False, container=False)
            with gr.Tab("Run", id="run"):
                with gr.Row(elem_classes="iu-runbar"):
                    run = gr.Dropdown(choices=[], label="Run", allow_custom_value=False)
                with gr.Row(elem_classes="iu-title-row"):
                    title = gr.HTML("", elem_classes="iu-title")
                    if mlflow_path:
                        open_btn = gr.Button(
                            "MLflow",
                            icon=str(MLFLOW_ICON) if MLFLOW_ICON.exists() else None,
                            elem_id="iu-mlflow-btn",
                            visible=False,
                            scale=0,
                            min_width=0,
                        )
                    if sync is not None:
                        refresh_btn = gr.Button(
                            "↻ Atualizar",
                            elem_id="iu-refresh-btn",
                            visible=False,
                            scale=0,
                            min_width=0,
                        )
                run_buttons = ([open_btn] if mlflow_path else []) + (
                    [refresh_btn] if sync is not None else []
                )
                body = gr.HTML(run_page.body(None))
                with gr.Row(visible=False, equal_height=False) as bottom:
                    with gr.Column():
                        job_html = gr.HTML("")
                    with gr.Column():
                        gr.HTML('<h2 class="iu-h2">Logs do CloudWatch</h2>')
                        logs = gr.HTML("")
                        logs_btn = gr.Button(
                            "Carregar os últimos logs", elem_id="iu-logs-btn", size="sm"
                        )
            playground_tab = None
            if deploy_env is not None:
                from iu_ai_engineer.studio import playground_page

                with gr.Tab("Playground", id="playground"):
                    playground_tab = playground_page.build_tab(deploy_env, log_playground)
            if mlflow_path:
                with gr.Tab("MLflow", id="mlflow"):
                    with gr.Row(elem_classes="iu-mlflow-bar"):
                        gr.HTML(
                            '<p class="iu-muted">Gráficos das métricas, hiperparâmetros, '
                            "comparação de runs e artefatos. Cada projeto é um experimento.</p>"
                        )
                        home_btn = gr.Button(
                            "Lista de experimentos", elem_id="iu-home-btn", scale=0, min_width=0
                        )
                    frame = gr.HTML(_iframe(experiments_url))

        refresh_inputs = [project, status, run]
        refresh_outputs = [status_md, table, project, status, run]
        run_outputs = [title, body, job_html, bottom] + run_buttons

        demo.load(refresh, refresh_inputs, refresh_outputs).then(
            open_from_url, None, [run, tabs] + ([frame] if mlflow_path else [])
        )
        if playground_tab is not None:

            def open_playground(current: str | None, request: gr.Request):
                """`/?tab=playground&endpoint=<nome>` abre o Playground com o endpoint escolhido."""
                params = dict(request.query_params) if request is not None else {}
                wanted = params.get("endpoint") or current
                updates = playground_tab["reload"](wanted)
                selected = (
                    gr.Tabs(selected="playground")
                    if params.get("tab") == "playground"
                    else gr.Tabs()
                )
                return (*updates, selected)

            demo.load(
                open_playground,
                [playground_tab["endpoint"]],
                [*playground_tab["reload_outputs"], tabs],
            )
        project.change(refresh, refresh_inputs, refresh_outputs)
        status.change(refresh, refresh_inputs, refresh_outputs)
        sync_btn.click(sync_now, refresh_inputs, refresh_outputs)
        pick.input(pick_run, [pick], [run, tabs])
        run.change(show_run, [run], run_outputs)
        run.change(clear_logs, [run], [logs])
        logs_btn.click(show_logs, [run], [logs])
        if mlflow_path:
            open_btn.click(open_in_mlflow, [run], [frame, tabs])
            home_btn.click(
                lambda: _iframe(_fresh(mlflow_path, "#/experiments?workflowType=machine_learning")),
                None,
                [frame],
            )
        if sync is not None:
            refresh_btn.click(refresh_run, [run], run_outputs)

        # Ao vivo: a lista e o run aberto se atualizam sozinhos enquanto o poller ingere o S3.
        timer = gr.Timer(refresh_seconds)
        timer.tick(refresh, refresh_inputs, refresh_outputs)
        timer.tick(show_run, [run], run_outputs)
    return demo
