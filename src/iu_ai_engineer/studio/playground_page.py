"""Aba Playground do studio (F4): conversar com o modelo treinado num endpoint de teste.

- Escolhe um endpoint criado pelo `iu-ai-engineer deploy` (lista com status, TTL e custo).
- Adapter (LoRA/QLoRA): dois chats lado a lado, modelo treinado e modelo base, com o mesmo
  prompt. O base sai do mesmo endpoint (sem o adapter), então a comparação não custa nada a mais.
  Outras técnicas (modelo inteiro): um chat só, com o modelo treinado.
- Cada prompt vira um trace no MLflow local, ligado ao run do treino.
- Botão para apagar o endpoint (com confirmação); o TTL do reaper vale mesmo sem apagar.

O studio não cria endpoints: isso é do `deploy` (plano com custo e ok do usuário).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from html import escape
from typing import Any

import gradio as gr

from iu_ai_engineer.core import playground

EMPTY = (
    '<div class="iu-card"><p><b>Nenhum endpoint de teste ativo.</b></p>'
    '<p class="iu-muted">Crie um com <code>iu-ai-engineer deploy &lt;job&gt;</code> (ou peça ao '
    "agente: “quero testar o modelo do job X”). O deploy mostra a instância e o custo por hora "
    "antes de criar, e o endpoint é apagado sozinho após 1 h sem uso ou 8 h de vida.</p></div>"
)

GRID = "grid-template-columns: repeat(auto-fit, minmax(150px, 1fr))"


def _minutes(seconds: int | None) -> str:
    if seconds is None:
        return "n/d"
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
    return f"{seconds // 60} min"


def status_html(entry: dict[str, Any] | None) -> str:
    if entry is None:
        return EMPTY
    ttl = entry.get("ttl") or {}
    cost = entry.get("cost_so_far_usd")
    usd = entry.get("usd_per_hour")
    mode = (
        "Modelo treinado e modelo base lado a lado (mesma GPU, sem custo extra)."
        if entry.get("comparable")
        else "Só o modelo treinado (comparar com o base exigiria uma segunda cópia do modelo)."
    )
    ready = entry.get("status") == "InService"
    state = "pronto" if ready else escape(str(entry.get("status")))
    rows = [
        ("Estado", state),
        ("Job", escape(str(entry.get("job_name") or "-"))),
        ("Instância", escape(str(entry.get("instance_type") or "-"))),
        (
            "Expira em",
            f"{_minutes(ttl.get('expires_in_seconds'))} ({escape(str(ttl.get('reason', '-')))})",
        ),
        (
            "Custo até agora",
            f"~US$ {cost:.2f}" + (f" (US$ {usd:.2f}/h)" if usd else "")
            if cost is not None
            else "n/d",
        ),
    ]
    cells = "".join(f'<div><span class="iu-muted">{k}</span><br><b>{v}</b></div>' for k, v in rows)
    return (
        f'<div class="iu-card"><div class="iu-numbers" style="{GRID}">{cells}</div>'
        f'<p class="iu-muted" style="margin-top:8px">{escape(mode)} Cada prompt fica registrado '
        "no run do treino, na aba MLflow (Traces).</p></div>"
    )


def build_tab(
    env: Any,
    log_playground: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Monta a aba (chamar dentro de `gr.Tabs`). Devolve os componentes usados pelo app."""

    def entries() -> list[dict[str, Any]]:
        try:
            return env.list_endpoints()
        except Exception as exc:
            gr.Warning(f"Não deu para listar os endpoints: {exc}")
            return []

    def find(name: str | None) -> dict[str, Any] | None:
        if not name:
            return None
        try:
            return env.endpoint_entry(name)
        except Exception:
            return None

    def show(name: str | None):
        entry = find(name)
        ready = bool(entry and entry.get("status") == "InService")
        comparable = bool(entry and entry.get("comparable"))
        return (
            status_html(entry),
            gr.update(visible=comparable),
            gr.update(interactive=ready),
            gr.update(interactive=ready),
            gr.update(visible=entry is not None),
        )

    def reload(current: str | None):
        items = entries()
        names = [e["endpoint"] for e in items]
        value = current if current in names else (names[0] if names else None)
        return gr.update(choices=names, value=value), *show(value)

    def send(name, prompt, system, max_tokens, temperature, ft_hist, base_hist):
        entry = find(name)
        if not prompt or entry is None:
            return gr.update(), ft_hist, base_hist
        if entry.get("status") != "InService":
            gr.Warning(f"O endpoint está em {entry.get('status')}.")
            return gr.update(), ft_hist, base_hist
        variants = playground.variants_for(entry, compare=True)
        histories = {playground.FINETUNED: ft_hist or [], playground.BASE: base_hist or []}

        def call(variant: tuple[str, str]):
            msgs = playground.messages(prompt, system or None, _plain(histories[variant[0]]))
            return playground.run(
                env,
                entry,
                msgs,
                [variant],
                max_tokens=int(max_tokens),
                temperature=float(temperature),
            )

        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            outcomes = list(pool.map(call, variants))
        results = [res for _, items in outcomes for res in items]
        request = outcomes[0][0]
        if log_playground is not None:
            try:
                log_playground(entry["job_name"], entry.get("project"), request, results)
            except Exception as exc:
                gr.Warning(f"Prompt não registrado no MLflow: {exc}")
        out = {}
        for res in results:
            text = res.get("text") if "error" not in res else f"⚠️ erro: {res['error']}"
            hist = list(histories[res["variant"]])
            hist += [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": text or ""},
            ]
            out[res["variant"]] = hist
        return "", out.get(playground.FINETUNED, ft_hist), out.get(playground.BASE, base_hist)

    def ask_teardown(name: str | None):
        return gr.update(visible=bool(name)), gr.update(visible=bool(name))

    def teardown(name: str | None):
        if not name:
            return gr.update(visible=False), gr.update(visible=False), gr.update()
        try:
            result = env.teardown_step(name)
        except Exception as exc:
            gr.Warning(f"Falha ao apagar: {exc}")
            return gr.update(visible=False), gr.update(visible=False), gr.update()
        if result["status"] == "deleted":
            gr.Info(f"{name} apagado.")
        else:
            gr.Info(
                f"Apagando {name} (a AWS leva alguns minutos). Se sobrar algo, o reaper termina."
            )
            # O resto da remoção roda no reaper ou num `teardown` de novo; aqui só iniciamos.
        return gr.update(visible=False), gr.update(visible=False), status_html(find(name))

    gr.HTML('<h1 class="iu-h1" style="margin-top:8px !important">Playground</h1>')
    with gr.Row(elem_classes="iu-filters"):
        endpoint = gr.Dropdown(choices=[], label="Endpoint", scale=3)
        reload_btn = gr.Button("↻ Atualizar", elem_id="iu-pg-reload", scale=0, min_width=0)
        delete_btn = gr.Button(
            "Apagar endpoint", elem_id="iu-pg-delete", scale=0, min_width=0, visible=False
        )
    with gr.Row(visible=False, elem_classes="iu-filters") as confirm_row:
        gr.HTML(
            '<p class="iu-muted">Apagar o endpoint encerra a cobrança da GPU. Os prompts já '
            "registrados continuam no MLflow.</p>"
        )
        confirm_btn = gr.Button("Confirmar: apagar", elem_id="iu-pg-confirm", scale=0, min_width=0)
        cancel_btn = gr.Button("Cancelar", elem_id="iu-pg-cancel", scale=0, min_width=0)
    status = gr.HTML(EMPTY)
    with gr.Accordion("Configurações da geração", open=False):
        system = gr.Textbox(label="System prompt", lines=2, placeholder="(opcional)")
        with gr.Row():
            max_tokens = gr.Slider(16, 2048, value=256, step=16, label="Máximo de tokens")
            temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperatura")
    with gr.Row(equal_height=True):
        with gr.Column():
            ft_chat = gr.Chatbot(type="messages", label="Modelo treinado", height=420)
        with gr.Column(visible=False) as base_col:
            base_chat = gr.Chatbot(type="messages", label="Modelo base", height=420)
    with gr.Row():
        prompt = gr.Textbox(
            show_label=False, placeholder="Escreva um prompt e tecle Enter", scale=6
        )
        send_btn = gr.Button("Enviar", variant="primary", scale=1, interactive=False)
        clear_btn = gr.Button("Limpar conversa", scale=1)

    show_outputs = [status, base_col, send_btn, prompt, delete_btn]
    endpoint.change(show, [endpoint], show_outputs)
    endpoint.change(lambda: ([], []), None, [ft_chat, base_chat])
    reload_btn.click(reload, [endpoint], [endpoint, *show_outputs])
    send_inputs = [endpoint, prompt, system, max_tokens, temperature, ft_chat, base_chat]
    send_btn.click(send, send_inputs, [prompt, ft_chat, base_chat])
    prompt.submit(send, send_inputs, [prompt, ft_chat, base_chat])
    clear_btn.click(lambda: ([], []), None, [ft_chat, base_chat])
    delete_btn.click(ask_teardown, [endpoint], [confirm_row, confirm_btn])
    cancel_btn.click(lambda: (gr.update(visible=False),) * 2, None, [confirm_row, confirm_btn])
    confirm_btn.click(teardown, [endpoint], [confirm_row, confirm_btn, status])
    return {"endpoint": endpoint, "reload": reload, "reload_outputs": [endpoint, *show_outputs]}


def _plain(history: list[Any]) -> list[dict[str, str]]:
    """Histórico do gr.Chatbot (mensagens) → mensagens do modelo, sem os avisos de erro."""
    out = []
    for item in history or []:
        role = item.get("role") if isinstance(item, dict) else getattr(item, "role", None)
        content = item.get("content") if isinstance(item, dict) else getattr(item, "content", "")
        if role in ("user", "assistant") and isinstance(content, str):
            if role == "assistant" and content.startswith("⚠️ erro:"):
                if out and out[-1]["role"] == "user":
                    out.pop()  # a pergunta que deu erro sai junto
                continue
            out.append({"role": role, "content": content})
    return out
