"""Aba Submeter do studio (F5): edita um job.yaml existente, grava de volta, revisa o plano e
submete. A lógica fica em `submit_form`; aqui só o layout e os callbacks do Gradio."""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from iu_ai_engineer.catalogs.instances import load_instances
from iu_ai_engineer.studio import submit_form as sf

INTRO = (
    '<p class="iu-muted">Edita um <code>job.yaml</code> que já existe. "Salvar e revisar" grava só '
    "o que mudou no arquivo (com os comentários, igual ao <code>iu-ai-engineer set</code>) e monta "
    "o plano: custo, limites, avisos e bloqueios. A submissão só sai depois da sua confirmação do "
    "plano revisado. Para criar um job novo, use <code>iu-ai-engineer init</code> ou peça ao "
    "agente.</p>"
)


def _instance_choices() -> list[str]:
    return sorted(load_instances()["instances"])


def build_tab(
    workdir: Path,
    plan_env: Callable[[], Any],
    submit: Callable[..., Any],
    bucket: str | None = None,
    on_submitted: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Monta a aba (chamar dentro de `gr.Tabs`). Devolve os componentes que o app usa
    (seleção do arquivo, abrir o run enviado)."""
    from iu_ai_engineer.core.plan import build_plan, render_plan

    submissions: dict[str, sf.Submission] = {}

    def file_choices() -> list[tuple[str, str]]:
        return [(sf.job_label(p, workdir), str(p)) for p in sf.find_job_files(workdir)]

    def blank_form():
        return [gr.update(value=None) for _ in sf.KEYS] + [gr.update(value=[])]

    def load(path_value: str | None):
        """Arquivo escolhido → formulário. Zera a revisão (o plano precisa ser refeito)."""
        reset = ["", None, gr.update(value=False, interactive=False), gr.update(interactive=False)]
        if not path_value:
            return ['<p class="iu-muted">Escolha um job.yaml.</p>', *blank_form(), *reset]
        try:
            path = sf.resolve_job_path(workdir, path_value)
            data = sf.effective(path)
        except Exception as exc:
            return [f'<p class="iu-err">{escape(str(exc))}</p>', *blank_form(), *reset]
        form = sf.to_form(data)
        values = [gr.update(value=form[k]) for k in sf.KEYS]
        values.append(gr.update(value=form["hyperparameters"]))
        info = f'<p class="iu-muted">Arquivo: <code>{escape(str(path))}</code></p>'
        if data.get("_error"):
            info += (
                f'<p class="iu-err">O job.yaml está inválido: {escape(data["_error"])}. Corrija '
                "pelo formulário e salve.</p>"
            )
        return [info, *values, *reset]

    def reload_files(current: str | None):
        choices = file_choices()
        values = [v for _, v in choices]
        value = current if current in values else (values[0] if values else None)
        return gr.update(choices=choices, value=value)

    def form_from(values: list[Any]) -> dict[str, Any]:
        form = dict(zip(sf.KEYS, values[: len(sf.KEYS)], strict=True))
        form["hyperparameters"] = values[len(sf.KEYS)]
        return form

    def save_and_review(path_value: str | None, *values: Any):
        """Grava as mudanças e monta o plano a partir do arquivo gravado."""
        disabled = (gr.update(value=False, interactive=False), gr.update(interactive=False))
        if not path_value:
            return '<p class="iu-err">Escolha um job.yaml.</p>', None, *disabled
        try:
            path = sf.resolve_job_path(workdir, path_value)
            changes = sf.save(path, form_from(list(values)))
        except sf.FormError as exc:
            return f'<p class="iu-err">{escape(str(exc))}</p>', None, *disabled
        try:
            spec = sf.JobSpec.model_validate(sf.job_file.read_values(path))
            plan = build_plan(spec, plan_env(), cli_bucket=bucket, job_dir=path.parent)
        except Exception as exc:
            html = sf.changes_html(changes) + (
                f'<p class="iu-err">Não consegui montar o plano: {escape(str(exc))}</p>'
            )
            return html, None, *disabled
        html = sf.changes_html(changes) + sf.plan_html(plan, render_plan(plan))
        reviewed = {"path": str(path), "hash": plan.hash} if plan.ready else None
        label = (
            f"Revisei o plano {plan.hash} e aprovo submeter (gera custo na AWS)"
            if plan.ready
            else "Corrija os bloqueios para poder submeter"
        )
        return (
            html,
            reviewed,
            gr.update(value=False, interactive=plan.ready, label=label),
            gr.update(interactive=False),
        )

    def invalidate():
        """Qualquer edição no formulário depois da revisão pede revisar de novo."""
        return (
            None,
            gr.update(value=False, interactive=False, label="Salve e revise o plano de novo"),
            gr.update(interactive=False),
        )

    def toggle_submit(confirmed: bool, reviewed: dict | None):
        return gr.update(interactive=bool(confirmed and reviewed))

    def do_submit(confirmed: bool, reviewed: dict | None):
        """Monta o plano de novo e só submete se o hash for o mesmo que foi revisado."""
        idle = (gr.update(), gr.update(), None, gr.update(active=False))
        if not (confirmed and reviewed):
            gr.Warning("Revise o plano e confirme antes de submeter.")
            return idle
        path = Path(reviewed["path"])
        try:
            spec = sf.JobSpec.model_validate(sf.job_file.read_values(path))
            env = plan_env()
            plan = build_plan(spec, env, cli_bucket=bucket, job_dir=path.parent)
        except Exception as exc:
            gr.Warning(f"Não consegui montar o plano: {exc}")
            return idle
        if plan.hash != reviewed["hash"] or not plan.ready:
            gr.Warning(
                "O plano mudou desde a revisão (o job.yaml foi editado ou o ambiente mudou). "
                "Revise de novo antes de submeter."
            )
            return (
                gr.update(value=False, interactive=False),
                gr.update(interactive=False),
                None,
                gr.update(active=False),
            )
        sub = sf.start_submission(path, spec, plan, env, submit, on_submitted)
        key = f"{spec.name}:{plan.hash}:{sub.started_at}"
        submissions[key] = sub
        return (
            gr.update(value=False, interactive=False),
            gr.update(interactive=False),
            key,
            gr.update(active=True),
        )

    def poll(key: str | None):
        sub = submissions.get(key or "")
        if sub is None:
            return gr.update(), gr.update(active=False), gr.update(visible=False)
        return (
            sf.submission_html(sub),
            gr.update(active=sub.active),
            gr.update(visible=sub.status == "enviado"),
        )

    def size(path_value: str | None, objective: str):
        from iu_ai_engineer.core.policies import resolve_tracking_bucket
        from iu_ai_engineer.core.sizing_report import render_sizing, size_job

        if not path_value:
            return '<p class="iu-err">Escolha um job.yaml.</p>', gr.update(visible=False), None
        try:
            path = sf.resolve_job_path(workdir, path_value)
            spec = sf.JobSpec.model_validate(sf.job_file.read_values(path))
            env = plan_env()
            identity = env.identity()
            if not identity.ok:
                raise sf.FormError(f"Credenciais AWS indisponíveis: {identity.error}")
            model = env.model_status(spec, resolve_tracking_bucket(spec, bucket))
            report = size_job(spec, env, model, identity.region, objective, job_dir=path.parent)
        except Exception as exc:
            return f'<p class="iu-err">{escape(str(exc))}</p>', gr.update(visible=False), None
        rec = (report.get("recommendation") or {}).get("instance_type")
        html = (
            '<p class="iu-muted">Estimativa teórica (memória, tempo e custo), do mesmo jeito que o '
            "<code>iu-ai-engineer size</code>. Calculada sobre o job.yaml salvo.</p>"
            f'<pre class="iu-log">{escape(render_sizing(report))}</pre>'
        )
        button = gr.update(visible=bool(rec), value=f"Usar {rec} no formulário" if rec else "")
        return html, button, rec

    # --- layout --------------------------------------------------------------------------------

    gr.HTML('<h1 class="iu-h1" style="margin-top:8px !important">Submeter</h1>')
    gr.HTML(INTRO)
    with gr.Row(elem_classes="iu-filters"):
        job_dd = gr.Dropdown(choices=file_choices(), value=None, label="job.yaml", scale=4)
        files_btn = gr.Button("↻ Procurar", elem_id="iu-submit-reload", scale=0, min_width=0)
    file_info = gr.HTML('<p class="iu-muted">Escolha um job.yaml.</p>')

    widgets: dict[str, Any] = {}
    labels = {k: lbl for k, lbl, _ in sf.FIELDS}

    def widget(key: str) -> Any:
        kind = sf.KINDS[key]
        if kind == "bool":
            w = gr.Checkbox(label=labels[key])
        elif kind in ("int", "float", "hours"):
            w = gr.Number(label=labels[key], precision=0 if kind == "int" else None)
        elif key == "task":
            w = gr.Dropdown(choices=list(sf.TASKS), value=None, label=labels[key])
        elif key == "instance_type":
            w = gr.Dropdown(
                choices=_instance_choices(),
                value=None,
                label=labels[key],
                allow_custom_value=True,
            )
        else:
            w = gr.Textbox(label=labels[key], lines=1)
        widgets[key] = w
        return w

    with gr.Group():
        gr.HTML('<h2 class="iu-h2">Modelo e dados</h2>')
        with gr.Row():
            widget("name")
            widget("project")
            widget("task")
        with gr.Row():
            widget("base_model")
            widget("base_model_revision")
        with gr.Row():
            widget("train_data")
            widget("validation_data")
    with gr.Group():
        gr.HTML('<h2 class="iu-h2">Máquina e limites</h2>')
        with gr.Row():
            widget("instance_type")
            widget("limits.max_run_seconds")
            widget("limits.max_cost_usd")
        with gr.Row():
            widget("limits.use_spot")
            widget("checkpoints.enabled")
            widget("checkpoints.save_steps")
            widget("warm_pool.keep_alive_minutes")
    with gr.Accordion("Dimensionar a máquina (sugestão de instância)", open=False):
        with gr.Row():
            objective = gr.Dropdown(
                choices=[("custo", "custo"), ("teste", "teste"), ("tempo", "tempo")],
                value="custo",
                label="Objetivo",
                scale=1,
            )
            size_btn = gr.Button("Dimensionar", scale=0, min_width=0, elem_id="iu-size-btn")
        size_out = gr.HTML("")
        use_btn = gr.Button("Usar", visible=False, elem_id="iu-use-btn")
        recommended = gr.State(None)
    gr.HTML('<h2 class="iu-h2">Hiperparâmetros</h2>')
    hps = gr.Dataframe(
        headers=["chave", "valor"],
        datatype=["str", "str"],
        col_count=(2, "fixed"),
        row_count=(1, "dynamic"),
        interactive=True,
        label="Hiperparâmetros (linha vazia é ignorada; apagar a linha remove do job.yaml)",
    )
    with gr.Accordion("Avançado", open=False), gr.Row():
        widget("use_model_cache")
        widget("execution_role")
        widget("tracking_bucket")
    with gr.Accordion("Imagem", open=False), gr.Row():
        widget("framework.version")
        widget("image_uri")

    with gr.Row():
        review_btn = gr.Button(
            "Salvar e revisar o plano",
            variant="primary",
            scale=0,
            min_width=0,
            elem_id="iu-review-btn",
        )
        discard_btn = gr.Button(
            "Descartar alterações", scale=0, min_width=0, elem_id="iu-discard-btn"
        )
    plan_out = gr.HTML("")
    reviewed = gr.State(None)
    with gr.Row(equal_height=True):
        confirm = gr.Checkbox(
            label="Salve e revise o plano para poder submeter", value=False, interactive=False
        )
        submit_btn = gr.Button("Submeter", variant="primary", interactive=False, scale=0)
    sub_key = gr.State(None)
    sub_out = gr.HTML("")
    with gr.Row():
        open_run_btn = gr.Button(
            "Abrir o run", visible=False, scale=0, min_width=0, elem_id="iu-open-run-btn"
        )
    timer = gr.Timer(2.0, active=False)

    form_inputs = [widgets[k] for k in sf.KEYS] + [hps]
    load_outputs = [file_info, *form_inputs, plan_out, reviewed, confirm, submit_btn]
    job_dd.change(load, [job_dd], load_outputs)
    discard_btn.click(load, [job_dd], load_outputs)
    files_btn.click(reload_files, [job_dd], [job_dd])
    review_btn.click(
        save_and_review, [job_dd, *form_inputs], [plan_out, reviewed, confirm, submit_btn]
    )
    for w in form_inputs:
        w.input(invalidate, None, [reviewed, confirm, submit_btn])
    confirm.change(toggle_submit, [confirm, reviewed], [submit_btn])
    submit_btn.click(do_submit, [confirm, reviewed], [confirm, submit_btn, sub_key, timer])
    timer.tick(poll, [sub_key], [sub_out, timer, open_run_btn])
    size_btn.click(size, [job_dd, objective], [size_out, use_btn, recommended])
    use_btn.click(lambda rec: gr.update(value=rec), [recommended], [widgets["instance_type"]]).then(
        invalidate, None, [reviewed, confirm, submit_btn]
    )

    def submitted_job(key: str | None) -> str | None:
        sub = submissions.get(key or "")
        return sub.job_name if sub else None

    return {
        "job": job_dd,
        "load": load,
        "load_outputs": load_outputs,
        "open_run_btn": open_run_btn,
        "sub_key": sub_key,
        "submitted_job": submitted_job,
        "find_by_name": lambda name: sf.find_by_name(workdir, name),
        "callbacks": {
            "load": load,
            "save_and_review": save_and_review,
            "do_submit": do_submit,
            "poll": poll,
            "invalidate": invalidate,
            "size": size,
        },
    }
