"""Entrada do CLI.

Todo comando aceita `--json` (opção global, antes do subcomando) para que o agente
consiga interpretar resultado e erros. Comandos que geram custo exigem `--yes`;
sem ele, só mostram o plano.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from iu_ai_engineer import __version__, skills_installer
from iu_ai_engineer.aws.credentials import describe_credentials
from iu_ai_engineer.core.job_spec import load_job_spec
from iu_ai_engineer.core.policies import validate_job
from iu_ai_engineer.telemetry import tracer

app = typer.Typer(
    help="Agente MLOps para fine-tuning de LLM no SageMaker.",
    no_args_is_help=True,
    add_completion=False,
)
skills_app = typer.Typer(help="Instala e atualiza as skills nos harnesses.", no_args_is_help=True)
images_app = typer.Typer(help="Catálogo de imagens nativas da AWS (DLCs).", no_args_is_help=True)
docs_app = typer.Typer(help="Busca no corpus de documentação.", no_args_is_help=True)
app.add_typer(skills_app, name="skills")
app.add_typer(images_app, name="images")
app.add_typer(docs_app, name="docs")

JobPath = Annotated[Path, typer.Argument(help="Caminho do job.yaml")]
Yes = Annotated[bool, typer.Option("--yes", help="Confirma uma ação que gera custo na AWS.")]


def _emit(ctx: typer.Context, data: dict[str, Any], human: str) -> None:
    if ctx.obj and ctx.obj.get("json"):
        typer.echo(json.dumps(data, ensure_ascii=False, default=str))
    else:
        typer.echo(human)


def _not_implemented(ctx: typer.Context, command: str, phase: str) -> None:
    _emit(
        ctx,
        {"ok": False, "error": "not_implemented", "command": command, "phase": phase},
        f"`{command}` ainda não foi implementado (previsto para a fase {phase}).",
    )
    raise typer.Exit(code=2)


@app.callback()
def main(
    ctx: typer.Context,
    json_output: Annotated[bool, typer.Option("--json", help="Saída em JSON.")] = False,
) -> None:
    ctx.obj = {"json": json_output}


@app.command()
def version(ctx: typer.Context) -> None:
    """Mostra a versão do pacote."""
    _emit(ctx, {"ok": True, "version": __version__}, __version__)


@app.command()
def doctor(
    ctx: typer.Context,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Diagnostica credenciais, região e a versão das skills instaladas."""
    with tracer.start_as_current_span("cli.doctor"):
        creds = describe_credentials(profile=profile, region=region)
        skills = skills_installer.installed_versions()
    outdated = {
        target: [name for name, v in versions.items() if v is not None and v != __version__]
        for target, versions in skills.items()
    }
    data = {"ok": creds["ok"], "version": __version__, "aws": creds, "skills": skills}
    if any(outdated.values()):
        data["warnings"] = ["Skills numa versão diferente do CLI: rode `skills install`."]

    lines = [f"iu-ai-engineer {__version__}"]
    if creds["ok"]:
        lines += [
            f"  Credencial: {creds['source']} (conta {creds['account']})",
            f"  Identidade: {creds['arn']}",
            f"  Região:     {creds['region']}",
            f"  Expira em:  {creds.get('expires_at') or 'n/d'}",
        ]
    else:
        lines.append(f"  Problema nas credenciais: {creds.get('error')}")
        lines.append("  Peça ajuda ao agente (skill aws-auth) para configurar o login.")
    if creds.get("env_credentials_set"):
        lines.append("  Atenção: variáveis AWS_* no shell têm prioridade sobre o profile.")
    for warning in data.get("warnings", []):
        lines.append(f"  Aviso: {warning}")
    _emit(ctx, data, "\n".join(lines))
    if not creds["ok"]:
        raise typer.Exit(code=1)


@skills_app.command("install")
def skills_install(
    ctx: typer.Context,
    target: Annotated[
        list[str] | None,
        typer.Option(help="claude-code e/ou agents (Devin CLI, OpenCode). Padrão: detectados."),
    ] = None,
    dry_run: Annotated[bool, typer.Option(help="Só mostra o que seria gravado.")] = False,
) -> None:
    """Copia ou atualiza as skills nos harnesses detectados (ou nos passados em --target)."""
    targets = target or skills_installer.detect_targets()
    if not targets:
        _emit(
            ctx,
            {"ok": False, "error": "no_harness_detected"},
            "Nenhum harness detectado. Use --target claude-code ou --target agents.",
        )
        raise typer.Exit(code=1)
    try:
        written = skills_installer.install(targets, dry_run=dry_run)
    except ValueError as exc:
        _emit(ctx, {"ok": False, "error": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    verb = "Seriam gravadas" if dry_run else "Gravadas"
    _emit(
        ctx,
        {"ok": True, "dry_run": dry_run, "targets": targets, "paths": [str(p) for p in written]},
        f"{verb} {len(written)} skills em: {', '.join(targets)}",
    )


@app.command()
def validate(
    ctx: typer.Context,
    job: JobPath = Path("job.yaml"),
    bucket: Annotated[str | None, typer.Option(help="Bucket de tracking")] = None,
) -> None:
    """Valida o job.yaml contra o schema e as políticas."""
    try:
        spec = load_job_spec(job)
    except (OSError, ValidationError) as exc:
        _emit(ctx, {"ok": False, "error": "invalid_job_spec", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    violations = validate_job(spec, cli_bucket=bucket)
    data = {"ok": not violations, "violations": [v.to_dict() for v in violations]}
    human = (
        "job.yaml válido."
        if not violations
        else "\n".join(f"- [{v.rule}] {v.message} Correção: {v.fix}" for v in violations)
    )
    _emit(ctx, data, human)
    if violations:
        raise typer.Exit(code=1)


# --- Comandos previstos, ainda não implementados -----------------------------


@app.command()
def init(ctx: typer.Context) -> None:
    """Cria job.yaml + train.py a partir de um template."""
    _not_implemented(ctx, "init", "F1")


@app.command()
def estimate(ctx: typer.Context, job: JobPath = Path("job.yaml")) -> None:
    """Estima o custo do job."""
    _not_implemented(ctx, "estimate", "F1")


@app.command()
def submit(ctx: typer.Context, job: JobPath = Path("job.yaml"), yes: Yes = False) -> None:
    """Submete o training job (exige --yes)."""
    _not_implemented(ctx, "submit", "F1")


@app.command()
def status(ctx: typer.Context, job_name: str) -> None:
    """Status de um training job."""
    _not_implemented(ctx, "status", "F1")


@app.command()
def logs(ctx: typer.Context, job_name: str) -> None:
    """Logs do CloudWatch de um training job."""
    _not_implemented(ctx, "logs", "F1")


@app.command()
def metrics(ctx: typer.Context, job_name: str) -> None:
    """Métricas gravadas no S3 por um training job."""
    _not_implemented(ctx, "metrics", "F1")


@app.command()
def deploy(ctx: typer.Context, job_name: str, yes: Yes = False) -> None:
    """Sobe um endpoint temporário com o modelo treinado (exige --yes)."""
    _not_implemented(ctx, "deploy", "F4")


@app.command()
def invoke(ctx: typer.Context, endpoint: str, prompt: str) -> None:
    """Envia um prompt ao endpoint temporário."""
    _not_implemented(ctx, "invoke", "F4")


@app.command()
def teardown(ctx: typer.Context, endpoint: str) -> None:
    """Apaga um endpoint temporário."""
    _not_implemented(ctx, "teardown", "F4")


@app.command()
def studio(ctx: typer.Context) -> None:
    """Sobe a UI local (studio) e abre o navegador."""
    _not_implemented(ctx, "studio", "F3")


@app.command()
def mcp(ctx: typer.Context) -> None:
    """Opcional: MCP server com o mesmo core."""
    _not_implemented(ctx, "mcp", "pós-v1")


@images_app.command("resolve")
def images_resolve(ctx: typer.Context, framework: str, instance_type: str) -> None:
    """Resolve a URI de uma DLC a partir do catálogo gerado."""
    _not_implemented(ctx, "images resolve", "F2")


@docs_app.command("search")
def docs_search(ctx: typer.Context, query: str) -> None:
    """Busca no corpus de documentação normalizado para o SDK v3."""
    _not_implemented(ctx, "docs search", "F2")


if __name__ == "__main__":  # pragma: no cover
    app()
