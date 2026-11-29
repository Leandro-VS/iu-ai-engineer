"""Entrada do CLI.

Todo comando aceita `--json` (opção global, antes do subcomando) para que o agente
consiga interpretar resultado e erros. Comandos que geram custo exigem `--yes`;
sem ele, só mostram o plano.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from iu_ai_engineer import __version__, skills_installer
from iu_ai_engineer.aws.credentials import describe_credentials
from iu_ai_engineer.core.job_spec import JobSpec, load_job_spec
from iu_ai_engineer.core.plan import build_plan, render_plan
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
models_app = typer.Typer(help="Cache central de modelos no S3 (models/).", no_args_is_help=True)
app.add_typer(skills_app, name="skills")
app.add_typer(images_app, name="images")
app.add_typer(docs_app, name="docs")
app.add_typer(models_app, name="models")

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
        typer.Option(help="Harness: claude-code, opencode ou devin. Padrão: os detectados."),
    ] = None,
    dry_run: Annotated[bool, typer.Option(help="Só mostra o que seria gravado.")] = False,
) -> None:
    """Copia ou atualiza as skills nos harnesses, sem duplicar skills num mesmo harness."""
    harnesses = target or skills_installer.detect_harnesses()
    if not harnesses:
        _emit(
            ctx,
            {"ok": False, "error": "no_harness_detected"},
            "Nenhum harness detectado. Use --target claude-code, opencode ou devin.",
        )
        raise typer.Exit(code=1)
    try:
        result = skills_installer.install(harnesses, dry_run=dry_run)
    except ValueError as exc:
        _emit(ctx, {"ok": False, "error": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc

    names = [skills_installer.HARNESSES[h].name for h in harnesses]
    verb = "Seriam gravadas" if dry_run else "Gravadas"
    count = len(skills_installer.bundled_skill_names())
    lines = [f"Harnesses: {', '.join(names)}", f"{verb} {count} skills em:"]
    lines += [f"  {line}" for line in result.describe()]
    lines += [f"Aviso: {w}" for w in result.warnings]
    _emit(
        ctx,
        {
            "ok": True,
            "dry_run": dry_run,
            "harnesses": harnesses,
            "dirs": [skills_installer.SKILL_DIRS[d].path for d in result.dirs],
            "paths": [str(p) for p in result.paths],
            "warnings": result.warnings,
        },
        "\n".join(lines),
    )


def _load_spec(ctx: typer.Context, job: Path) -> JobSpec:
    try:
        return load_job_spec(job)
    except (OSError, ValidationError) as exc:
        _emit(ctx, {"ok": False, "error": "invalid_job_spec", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc


@app.command()
def validate(
    ctx: typer.Context,
    job: JobPath = Path("job.yaml"),
    bucket: Annotated[str | None, typer.Option(help="Bucket de tracking")] = None,
) -> None:
    """Valida o job.yaml contra o schema e as políticas."""
    spec = _load_spec(ctx, job)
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


def _plan_env(profile: str | None, region: str | None) -> Any:
    """Ambiente real do plano; os testes trocam por um falso."""
    from iu_ai_engineer.aws.plan_env import AwsPlanEnvironment

    return AwsPlanEnvironment(profile, region)


@app.command()
def estimate(
    ctx: typer.Context,
    job: JobPath = Path("job.yaml"),
    bucket: Annotated[str | None, typer.Option(help="Bucket de tracking")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Monta o plano do job (dry-run): config resolvida, custo, limites, cache e bloqueios."""
    spec = _load_spec(ctx, job)
    with tracer.start_as_current_span("cli.estimate"):
        plan = build_plan(spec, _plan_env(profile, region), cli_bucket=bucket)
    _emit(ctx, {"ok": plan.ready, "plan": plan.model_dump(mode="json")}, render_plan(plan))
    if not plan.ready:
        raise typer.Exit(code=1)


def _submit(spec: JobSpec, plan: Any, job_dir: Path, env: Any) -> Any:
    """Separado para os testes trocarem pelo falso."""
    from iu_ai_engineer.aws.submit import submit_job

    return submit_job(spec, plan, job_dir, env, log=lambda m: typer.echo(m, err=True))


@app.command()
def submit(
    ctx: typer.Context,
    job: JobPath = Path("job.yaml"),
    yes: Yes = False,
    plan_hash: Annotated[
        str | None, typer.Option(help="Hash do plano revisado (obrigatório com --yes).")
    ] = None,
    bucket: Annotated[str | None, typer.Option(help="Bucket de tracking")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Submete o training job.

    Sem --yes: mostra o plano e, num terminal interativo, pede confirmação.
    Com --yes: exige --plan-hash igual ao do plano atual (o agente usa este modo).
    """
    from iu_ai_engineer.aws.submit import SubmitError

    json_mode = bool(ctx.obj and ctx.obj.get("json"))
    spec = _load_spec(ctx, job)
    env = _plan_env(profile, region)
    with tracer.start_as_current_span("cli.submit.plan"):
        plan = build_plan(spec, env, cli_bucket=bucket)
    plan_data = plan.model_dump(mode="json")

    if not plan.ready:
        _emit(ctx, {"ok": False, "error": "plan_blocked", "plan": plan_data}, render_plan(plan))
        raise typer.Exit(code=1)

    if yes:
        if plan_hash != plan.hash:
            reason = "--plan-hash ausente" if plan_hash is None else "o plano mudou"
            _emit(
                ctx,
                {
                    "ok": False,
                    "error": "plan_hash_mismatch",
                    "expected": plan.hash,
                    "given": plan_hash,
                    "plan": plan_data,
                },
                render_plan(plan) + f"\n\nNão submetido: {reason}. Revise o plano acima e rode com "
                f"--yes --plan-hash {plan.hash}",
            )
            raise typer.Exit(code=1)
    elif json_mode or not sys.stdin.isatty():
        _emit(
            ctx,
            {"ok": True, "submitted": False, "plan": plan_data},
            render_plan(plan) + f"\n\nPara submeter: --yes --plan-hash {plan.hash}",
        )
        return
    else:
        typer.echo(render_plan(plan))
        if not typer.confirm("\nSubmeter este job?", default=False):
            typer.echo("Nada foi submetido.")
            raise typer.Exit(code=1)

    try:
        with tracer.start_as_current_span("cli.submit.run"):
            result = _submit(spec, plan, job.resolve().parent, env)
    except SubmitError as exc:
        _emit(ctx, {"ok": False, "error": "submit_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc

    lines = [f"Job submetido: {result.job_name}", f"  Run:   {result.run_prefix}"]
    if result.cache_job_name:
        lines.append(f"  Cache: {result.cache_job_name}")
    lines.append(f"  Acompanhe com: iu-ai-engineer status {result.job_name}")
    _emit(
        ctx,
        {
            "ok": True,
            "submitted": True,
            "job_name": result.job_name,
            "run_prefix": result.run_prefix,
            "plan_uri": result.plan_uri,
            "cache_job_name": result.cache_job_name,
            "plan_hash": plan.hash,
        },
        "\n".join(lines),
    )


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


@models_app.command("cache")
def models_cache(
    ctx: typer.Context, model_id: str, revision: str = "main", yes: Yes = False
) -> None:
    """Pré-carrega um modelo do Hub no cache central (roda um job de cache em CPU)."""
    _not_implemented(ctx, "models cache", "F1")


@models_app.command("list")
def models_list(ctx: typer.Context) -> None:
    """Lista os modelos completos no cache central."""
    _not_implemented(ctx, "models list", "F1")


@docs_app.command("search")
def docs_search(ctx: typer.Context, query: str) -> None:
    """Busca no corpus de documentação normalizado para o SDK v3."""
    _not_implemented(ctx, "docs search", "F2")


if __name__ == "__main__":  # pragma: no cover
    app()
