"""Entrada do CLI.

Todo comando aceita `--json` (opção global, antes do subcomando) para que o agente
consiga interpretar resultado e erros. Comandos que geram custo exigem `--yes`;
sem ele, só mostram o plano.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError

from iu_ai_engineer import __version__, skills_installer
from iu_ai_engineer.aws.credentials import describe_credentials
from iu_ai_engineer.core.config import (
    CACHE_JOB_INSTANCE_TYPE,
    CACHE_JOB_MAX_RUN_SECONDS,
    DEFAULT_FRAMEWORK,
    DEFAULT_FRAMEWORK_VERSION,
    DEFAULT_PY_VERSION,
    DEPLOY_LMI_VERSION,
    DEPLOY_MAX_MODEL_LEN,
)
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
warm_app = typer.Typer(
    help="Warm pools: máquinas mantidas ligadas entre jobs.", no_args_is_help=True
)
models_app = typer.Typer(help="Cache central de modelos no S3 (models/).", no_args_is_help=True)
app.add_typer(skills_app, name="skills")
app.add_typer(images_app, name="images")
app.add_typer(docs_app, name="docs")
app.add_typer(warm_app, name="warm-pool")
datasets_app = typer.Typer(
    help="Datasets locais enviados para o bucket (datasets/).", no_args_is_help=True
)
endpoints_app = typer.Typer(
    help="Endpoints de teste criados pelo `deploy` (F4).", no_args_is_help=True
)
reaper_app = typer.Typer(
    help="Reaper: apaga endpoints de teste que passaram do TTL (instalação por admin).",
    no_args_is_help=True,
)
app.add_typer(models_app, name="models")
app.add_typer(datasets_app, name="datasets")
app.add_typer(endpoints_app, name="endpoints")
app.add_typer(reaper_app, name="reaper")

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


def _slug(text: str) -> str:
    import re

    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return slug[:63] or "meu-job"


@app.command()
def init(
    ctx: typer.Context,
    directory: Annotated[Path, typer.Argument(help="Pasta do job (padrão: a atual)")] = Path("."),
    name: Annotated[str | None, typer.Option(help="Nome do job")] = None,
    project: Annotated[str | None, typer.Option(help="Projeto (vira a tag project)")] = None,
    task: Annotated[str | None, typer.Option(help="sft-lora ou sft-qlora")] = None,
    model: Annotated[str | None, typer.Option(help="Modelo base: org/nome do Hub ou s3://")] = None,
    train_data: Annotated[
        str | None,
        typer.Option(
            help="Dataset de treino: s3://...jsonl ou um arquivo local (enviado no submit)"
        ),
    ] = None,
    instance_type: Annotated[str | None, typer.Option(help="Instância do treino")] = None,
    force: Annotated[bool, typer.Option(help="Sobrescreve arquivos existentes.")] = False,
) -> None:
    """Cria job.yaml, train.py e requirements.txt a partir do template (SFT com LoRA)."""
    from iu_ai_engineer.core.job_file import JobFileError, init_job, template_values

    json_mode = bool(ctx.obj and ctx.obj.get("json"))
    interactive = not json_mode and sys.stdin.isatty()
    defaults = template_values()
    folder = directory.resolve()

    def ask(label: str, value: str | None, default: str) -> str:
        if value is not None:
            return value
        return typer.prompt(label, default=default) if interactive else default

    name = _slug(ask("Nome do job", name, _slug(folder.name)))
    values = {
        "name": name,
        "project": ask("Projeto", project, name),
        "task": ask("Tarefa (sft-lora ou sft-qlora)", task, defaults["task"]),
        "base_model": ask("Modelo base", model, defaults["base_model"]),
        "train_data": ask(
            "Dataset de treino (s3:// ou arquivo local)", train_data, defaults["train_data"]
        ),
        "instance_type": ask("Instância", instance_type, defaults["instance_type"]),
    }
    try:
        written = init_job(folder, values, force=force)
    except JobFileError as exc:
        _emit(ctx, {"ok": False, "error": "init_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc

    warnings = []
    if values["train_data"] == defaults["train_data"]:
        warnings.append(
            "train_data ainda é o exemplo: ajuste com `iu-ai-engineer set train_data=s3://...`."
        )
    lines = [f"Job criado em {folder}:"] + [f"  {p.name}" for p in written]
    lines += [f"Aviso: {w}" for w in warnings]
    lines += ["Próximo passo: iu-ai-engineer estimate"]
    _emit(
        ctx,
        {
            "ok": True,
            "dir": str(folder),
            "files": [str(p) for p in written],
            "values": values,
            "warnings": warnings,
        },
        "\n".join(lines),
    )


@app.command("set")
def set_cmd(
    ctx: typer.Context,
    assignments: Annotated[
        list[str], typer.Argument(help="chave=valor (ex.: limits.use_spot=false)")
    ],
    job: Annotated[Path, typer.Option("--job", help="Caminho do job.yaml")] = Path("job.yaml"),
    dry_run: Annotated[bool, typer.Option(help="Só mostra o que mudaria.")] = False,
) -> None:
    """Edita o job.yaml: valida pelo schema antes de gravar e preserva os comentários."""
    from iu_ai_engineer.core.job_file import JobFileError, parse_assignments, set_values

    try:
        changes = set_values(job, parse_assignments(assignments), dry_run=dry_run)
    except (JobFileError, OSError) as exc:
        _emit(ctx, {"ok": False, "error": "set_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    if not changes:
        _emit(ctx, {"ok": True, "changes": []}, "Nada mudou: os valores já eram esses.")
        return
    verb = "Mudaria" if dry_run else "Alterado"
    lines = [f"{verb} em {job}:"] + [f"  {k}: {b} → {a}" for k, b, a in changes]
    if not dry_run:
        lines.append("Rode o estimate de novo para ver o plano atualizado.")
    _emit(
        ctx,
        {
            "ok": True,
            "dry_run": dry_run,
            "changes": [{"key": k, "before": b, "after": a} for k, b, a in changes],
        },
        "\n".join(lines),
    )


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
        plan = build_plan(
            spec, _plan_env(profile, region), cli_bucket=bucket, job_dir=job.resolve().parent
        )
    _emit(ctx, {"ok": plan.ready, "plan": plan.model_dump(mode="json")}, render_plan(plan))
    if not plan.ready:
        raise typer.Exit(code=1)


@app.command()
def size(
    ctx: typer.Context,
    job: JobPath = Path("job.yaml"),
    objective: Annotated[
        str, typer.Option(help="teste (mais barata que cabe), custo (menor custo) ou tempo")
    ] = "custo",
    bucket: Annotated[str | None, typer.Option(help="Bucket de tracking")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Compara instâncias para o job: memória, tempo, custo e quota, com recomendação e motivos."""
    from iu_ai_engineer.core.policies import resolve_tracking_bucket
    from iu_ai_engineer.core.sizing import OBJECTIVES
    from iu_ai_engineer.core.sizing_report import render_sizing, size_job

    if objective not in OBJECTIVES:
        _emit(
            ctx,
            {"ok": False, "error": "invalid_objective"},
            f"Objetivo inválido: use {', '.join(OBJECTIVES)}.",
        )
        raise typer.Exit(code=1)
    from rich.console import Console

    spec = _load_spec(ctx, job)
    env = _plan_env(profile, region)
    console = Console(stderr=True)
    show = not (ctx.obj and ctx.obj.get("json")) and console.is_terminal
    report = None
    # Barra no terminal: ler o modelo, a amostra do dataset e os preços pode levar um tempo.
    with _steps(console, show) as step, tracer.start_as_current_span("cli.size"):
        step("Conferindo as credenciais da AWS")
        identity = env.identity()
        if identity.ok:
            step("Verificando o modelo (cache central)")
            model = env.model_status(spec, resolve_tracking_bucket(spec, bucket))
            report = size_job(
                spec,
                env,
                model,
                identity.region,
                objective,
                progress=step,
                job_dir=job.resolve().parent,
            )
    if report is None:
        _emit(
            ctx,
            {"ok": False, "error": "aws_credentials", "detail": identity.error},
            f"Credenciais AWS indisponíveis: {identity.error}",
        )
        raise typer.Exit(code=1)
    _emit(ctx, {"ok": True, "sizing": report}, render_sizing(report))


def _submit(
    spec: JobSpec,
    plan: Any,
    job_dir: Path,
    env: Any,
    wait_cache: bool = True,
    retry_cache: bool = False,
) -> Any:
    """Separado para os testes trocarem pelo falso."""
    from iu_ai_engineer.aws.submit import submit_job

    return submit_job(
        spec,
        plan,
        job_dir,
        env,
        log=lambda m: typer.echo(m, err=True),
        wait_cache=wait_cache,
        retry_cache=retry_cache,
    )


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
    retry_cache: Annotated[
        bool,
        typer.Option(help="Tenta de novo o job de cache do modelo que falhou nas últimas 24 h."),
    ] = False,
) -> None:
    """Submete o training job.

    Sem --yes: mostra o plano e, num terminal interativo, pede confirmação.
    Com --yes: exige --plan-hash igual ao do plano atual (o agente usa este modo).
    Em cache miss: no terminal, espera o job de cache; com --json ou fora do terminal, inicia o
    job de cache e responde `cache_pending` na hora. Repita o mesmo comando até o treino sair.
    """
    from iu_ai_engineer.aws.submit import CachePending, SubmitError, UploadRequired

    json_mode = bool(ctx.obj and ctx.obj.get("json"))
    spec = _load_spec(ctx, job)
    env = _plan_env(profile, region)
    with tracer.start_as_current_span("cli.submit.plan"):
        plan = build_plan(spec, env, cli_bucket=bucket, job_dir=job.resolve().parent)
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

    # O agente não pode ficar minutos preso num comando (o harness corta por tempo).
    wait_cache = not json_mode and sys.stdin.isatty()
    try:
        with tracer.start_as_current_span("cli.submit.run"):
            result = _submit(
                spec,
                plan,
                job.resolve().parent,
                env,
                wait_cache=wait_cache,
                retry_cache=retry_cache,
            )
    except CachePending as pending:
        from iu_ai_engineer.studio.links import studio_links

        minutes = pending.elapsed_seconds / 60
        what = "iniciado agora" if pending.started else f"rodando há {minutes:.0f} min"
        _emit(
            ctx,
            {
                "ok": True,
                "submitted": False,
                "status": "cache_pending",
                "cache_job_name": pending.job_name,
                "cache_started_now": pending.started,
                "cache_elapsed_seconds": round(pending.elapsed_seconds),
                "plan_hash": plan.hash,
                "next": "Repita este mesmo comando em ~1 min: com o cache pronto, ele envia o "
                "treino; enquanto o cache roda, responde cache_pending de novo.",
                "studio": studio_links(
                    pending.job_name, plan.tracking_bucket, profile, timeout=0.5
                ),
            },
            f"O modelo não está no cache central: job de cache {pending.job_name} ({what}).\n"
            "O treino ainda não foi enviado. Repita este comando em ~1 min para enviar o treino "
            "quando o cache terminar.",
        )
        return
    except UploadRequired as exc:
        item = exc.item
        _emit(
            ctx,
            {
                "ok": False,
                "error": "upload_required",
                "detail": str(exc),
                "dataset": item,
                "command": f"iu-ai-engineer datasets upload {item['path']} --job {job}",
            },
            str(exc),
        )
        raise typer.Exit(code=1) from exc
    except SubmitError as exc:
        _emit(ctx, {"ok": False, "error": "submit_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc

    lines = [f"Job submetido: {result.job_name}", f"  Run:   {result.run_prefix}"]
    if result.cache_job_name:
        lines.append(f"  Cache: {result.cache_job_name}")
    lines.append(f"  Acompanhe com: iu-ai-engineer status {result.job_name} --watch")
    from iu_ai_engineer.studio.links import studio_links

    studio = studio_links(result.job_name, plan.tracking_bucket, profile, timeout=0.5)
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
            "studio": studio,
        },
        "\n".join(lines),
    )


def _run_reader(job_name: str, bucket: str | None, profile: str | None, region: str | None):
    """Leitor do job e do run; os testes trocam por um falso. Devolve (leitor, sessão boto3)."""
    import boto3

    from iu_ai_engineer.aws.monitor import RunReader

    session = boto3.Session(profile_name=profile, region_name=region)
    return RunReader(session, job_name, bucket), session


def _price(session: Any, instance_type: str | None) -> tuple[float | None, str]:
    from iu_ai_engineer.aws.pricing import training_price

    if session is None or not instance_type:
        return None, "indisponível"
    found = training_price(session, instance_type, session.region_name or "us-east-1")
    return found.usd_per_hour, found.source


def _snapshot_text(snap: dict) -> str:
    from iu_ai_engineer.aws.job_timing import format_seconds

    cost = "n/d" if snap["cost_usd"] is None else f"US$ {snap['cost_usd']:.4f}"
    lines = [
        f"{snap['job_name']}: {snap['phase_label']} ({snap['status']})",
        f"  Decorrido: {format_seconds(snap['elapsed_seconds'])}   "
        f"Faturado: {format_seconds(snap['billable_seconds'])}   Custo: {cost}",
    ]
    if snap["step"] is not None:
        total = f"/{snap['max_steps']}" if snap["max_steps"] else ""
        metrics = "  ".join(
            f"{k}={snap['metrics'][k]:.4g}"
            for k in ("loss", "learning_rate", "grad_norm")
            if k in snap["metrics"]
        )
        lines.append(f"  Passo {snap['step']}{total}   {metrics}")
    if snap["failure_reason"]:
        lines.append(f"  Falha: {snap['failure_reason']}")
    return "\n".join(lines)


def _watch(reader: Any, session: Any, interval: float) -> tuple[dict, dict]:
    """Painel ao vivo até o job terminar. Devolve o último describe e o último snapshot."""
    from rich.console import Group
    from rich.live import Live
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
    )
    from rich.text import Text

    from iu_ai_engineer.aws.job_timing import format_seconds
    from iu_ai_engineer.aws.monitor import snapshot

    job = reader.describe()
    usd_per_hour, _ = _price(session, job.get("ResourceConfig", {}).get("InstanceType"))
    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("passos"),
        TimeRemainingColumn(),
    )
    task = progress.add_task("Iniciando", total=None)

    def render(snap: dict) -> Group:
        cost = "n/d" if snap["cost_usd"] is None else f"US$ {snap['cost_usd']:.4f}"
        header = Text.assemble(
            (snap["job_name"], "bold"),
            f"   decorrido {format_seconds(snap['elapsed_seconds'])}",
            f"   faturado {format_seconds(snap['billable_seconds'])}",
            f"   custo até agora {cost}",
        )
        metrics = "  ".join(
            f"{k} {snap['metrics'][k]:.4g}"
            for k in ("loss", "learning_rate", "grad_norm")
            if k in snap["metrics"]
        )
        epoch = f"época {snap['epoch']:.2f}   " if snap["epoch"] is not None else ""
        return Group(header, progress, Text(f"{epoch}{metrics}", style="dim"))

    snap: dict = {}
    with Live(refresh_per_second=8, transient=False) as live:
        while True:
            job = reader.describe()
            reader.poll_metrics()
            snap = snapshot(job, reader.read_json("status.json"), reader.metrics, usd_per_hour)
            training = snap["secondary_status"] == "Training"
            progress.update(
                task,
                description=snap["phase_label"],
                total=snap["max_steps"] if training else None,
                completed=snap["step"] or 0,
            )
            live.update(render(snap))
            if snap["terminal"]:
                break
            time.sleep(interval)
    return job, snap


@app.command()
def status(
    ctx: typer.Context,
    job_name: str,
    watch: Annotated[bool, typer.Option(help="Painel ao vivo até o job terminar.")] = False,
    interval: Annotated[float, typer.Option(help="Segundos entre leituras.")] = 10.0,
    bucket: Annotated[str | None, typer.Option(help="Bucket do run (padrão: o do job)")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Status de um training job: fase, progresso, métricas, custo e, no fim, o relatório."""
    from iu_ai_engineer.aws.monitor import report, report_lines, snapshot

    json_mode = bool(ctx.obj and ctx.obj.get("json"))
    try:
        reader, session = _run_reader(job_name, bucket, profile, region)
        if watch and not json_mode:
            job, snap = _watch(reader, session, interval)
        else:
            job = reader.describe()
            reader.poll_metrics()
            usd, _ = _price(session, job.get("ResourceConfig", {}).get("InstanceType"))
            snap = snapshot(job, reader.read_json("status.json"), reader.metrics, usd)
    except KeyboardInterrupt:
        typer.echo("\nParou de acompanhar. O job continua rodando na AWS.")
        raise typer.Exit(code=0) from None
    except Exception as exc:  # job inexistente, sem permissão, sem rede
        _emit(ctx, {"ok": False, "error": "status_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc

    data: dict[str, Any] = {"ok": snap["status"] != "Failed", "job": snap}
    if json_mode:
        # Para o agente mandar o usuário ao studio com um link direto para este run.
        import os

        from iu_ai_engineer.studio.links import studio_links

        studio_profile = profile or os.environ.get("AWS_PROFILE")
        data["studio"] = studio_links(job_name, reader.bucket, studio_profile, timeout=0.5)
    lines = [] if watch and not json_mode else [_snapshot_text(snap)]
    if snap["status"] == "Failed":
        error = reader.read_json("error.json")
        if error:
            # Erro classificado pelo train.py (ex.: imagem incompatível): causa e correção.
            data["error"] = error
            lines += [
                "",
                f"Causa ({error.get('code')}): {error.get('message')}",
                f"Como corrigir: {error.get('fix')}",
            ]
    if snap["terminal"]:
        summary = reader.read_json("eval/summary.json") or {}
        usd, source = _price(session, snap["instance_type"])
        final = report(job, summary.get("timings"), usd, source)
        data["report"] = final
        lines += ["", *report_lines(final)]
        if summary.get("mean_train_loss") is not None:
            lines.append(f"\nLoss média do treino: {summary['mean_train_loss']:.4f}")
        real = summary.get("gpu_memory")
        if real:
            # O reservado é o que conta para faltar memória (o alocador guarda folga).
            estimated = ((reader.read_json("plan.json") or {}).get("sizing") or {}).get("memory")
            line = (
                f"Memória GPU (pico): {real['peak_reserved_gib']:.1f} GiB reservada, "
                f"{real['peak_allocated_gib']:.1f} GiB alocada"
            )
            if estimated:
                line += f"; estimativa do plano: {estimated['total']:.1f} GiB"
            lines.append(line)
            data["gpu_memory"] = {"real": real, "estimated": estimated}
    _emit(ctx, data, "\n".join(lines))
    if snap["status"] == "Failed":
        raise typer.Exit(code=1)


@app.command()
def metrics(
    ctx: typer.Context,
    job_name: str,
    tail: Annotated[int, typer.Option(help="Quantas linhas mostrar (0 = todas).")] = 20,
    bucket: Annotated[str | None, typer.Option(help="Bucket do run (padrão: o do job)")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Métricas gravadas no S3 pelo treino."""
    try:
        reader, _ = _run_reader(job_name, bucket, profile, region)
        reader.describe()
        reader.poll_metrics()
        status_json = reader.read_json("status.json")
    except Exception as exc:
        _emit(ctx, {"ok": False, "error": "metrics_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    lines = reader.metrics[-tail:] if tail else reader.metrics
    human = [
        f"{len(reader.metrics)} linhas de métricas (status: {(status_json or {}).get('phase')})"
    ]
    for line in lines:
        values = "  ".join(f"{k}={v:.4g}" for k, v in line["metrics"].items())
        epoch = f"  época {line['epoch']:.2f}" if line.get("epoch") is not None else ""
        human.append(f"  passo {line['step']:>5}{epoch}  {values}")
    _emit(
        ctx,
        {"ok": True, "total": len(reader.metrics), "status": status_json, "metrics": lines},
        "\n".join(human),
    )


@app.command()
def logs(
    ctx: typer.Context,
    job_name: str,
    tail: Annotated[int, typer.Option(help="Quantas linhas do fim do log.")] = 50,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Fim dos logs do CloudWatch de um training job."""
    from datetime import UTC, datetime

    try:
        reader, _ = _run_reader(job_name, None, profile, region)
        events = reader.logs(tail)
    except Exception as exc:
        _emit(ctx, {"ok": False, "error": "logs_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    if not events:
        msg = "Sem logs ainda (o container ainda não começou ou o nome do job está errado)."
        _emit(ctx, {"ok": True, "events": []}, msg)
        return
    human = [
        f"{datetime.fromtimestamp(e['timestamp'] / 1000, UTC):%H:%M:%S}  {e['message'].rstrip()}"
        for e in events
    ]
    _emit(ctx, {"ok": True, "events": events}, "\n".join(human))


def _deploy_env(profile: str | None, region: str | None) -> Any:
    """Ambiente real do deploy (boto3); os testes e as evals trocam por um falso."""
    from iu_ai_engineer.aws.endpoint import AwsDeployEnvironment

    return AwsDeployEnvironment(profile, region)


def _log_playground(
    job_name: str, project: str | None, request: dict, results: list[dict]
) -> str | None:
    """Grava o prompt e as respostas como trace no MLflow local, ligado ao run do treino."""
    from iu_ai_engineer.studio.store import RunStore

    return RunStore().log_playground(job_name, project, request, results)


Profile = Annotated[str | None, typer.Option(help="Profile da AWS CLI")]
Region = Annotated[str | None, typer.Option(help="Região AWS")]
DEPLOY_POLL_SECONDS = 15
DEPLOY_MAX_WAIT_SECONDS = 45 * 60


def _deploy_done_text(result: dict, plan: Any) -> str:
    endpoint = result["endpoint"]
    lines = [f"Endpoint pronto: {endpoint}"]
    if plan.comparable:
        lines.append("  Modelo treinado e modelo base no mesmo endpoint (comparação lado a lado).")
    lines += [
        f'  Teste:    iu-ai-engineer invoke {endpoint} "seu prompt"'
        + (" --compare" if plan.comparable else ""),
        f"  Apague:   iu-ai-engineer teardown {endpoint} --yes",
        "  Sem uso por 1 h (ou com 8 h de vida) o reaper apaga o endpoint sozinho.",
    ]
    return "\n".join(lines)


@app.command()
def deploy(
    ctx: typer.Context,
    job_name: Annotated[str, typer.Argument(help="Nome do training job concluído")],
    yes: Yes = False,
    plan_hash: Annotated[
        str | None, typer.Option(help="Hash do plano revisado (obrigatório com --yes).")
    ] = None,
    instance_type: Annotated[
        str | None, typer.Option(help="Instância do endpoint (default: a mais barata que cabe)")
    ] = None,
    lmi_version: Annotated[
        str, typer.Option(help="Versão do container LMI (djl-inference)")
    ] = DEPLOY_LMI_VERSION,
    max_model_len: Annotated[
        int, typer.Option(help="Contexto máximo (tokens) do endpoint")
    ] = DEPLOY_MAX_MODEL_LEN,
    profile: Profile = None,
    region: Region = None,
) -> None:
    """Sobe um endpoint temporário para testar o modelo treinado (adapter LoRA/QLoRA).

    Sem --yes: mostra o plano (instância, custo por hora, TTL) e, no terminal, pede confirmação.
    Com --yes: exige --plan-hash. No terminal, espera o endpoint ficar pronto (~5-15 min); com
    --json ou fora do terminal, cria o que falta e responde `deploy_pending` na hora: repita o
    mesmo comando até a resposta ser `deployed`.
    """
    from iu_ai_engineer.core.deploy_plan import build_deploy_plan, render_deploy_plan
    from iu_ai_engineer.studio.links import studio_links

    json_mode = bool(ctx.obj and ctx.obj.get("json"))
    env = _deploy_env(profile, region)
    with tracer.start_as_current_span("cli.deploy.plan"):
        plan = build_deploy_plan(
            job_name,
            env,
            instance_type=instance_type,
            lmi_version=lmi_version,
            max_model_len=max_model_len,
        )
    data = plan.model_dump(mode="json")
    text = render_deploy_plan(plan)
    if not plan.ready:
        _emit(ctx, {"ok": False, "error": "plan_blocked", "plan": data}, text)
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
                    "plan": data,
                },
                text + f"\n\nNada foi criado: {reason}. Revise o plano e rode com "
                f"--yes --plan-hash {plan.hash}",
            )
            raise typer.Exit(code=1)
    elif json_mode or not sys.stdin.isatty():
        _emit(
            ctx,
            {"ok": True, "deployed": False, "plan": data},
            text + f"\n\nPara criar o endpoint: --yes --plan-hash {plan.hash}",
        )
        return
    else:
        typer.echo(text)
        if not typer.confirm("\nCriar este endpoint?", default=False):
            typer.echo("Nada foi criado.")
            raise typer.Exit(code=1)

    endpoint = plan.names["endpoint"]
    interactive = not json_mode and sys.stdin.isatty()
    from rich.console import Console

    console = Console(stderr=True)
    result: dict[str, Any] = {}
    started = time.monotonic()
    with (
        _steps(console, interactive and console.is_terminal) as step,
        tracer.start_as_current_span("cli.deploy.run"),
    ):
        while True:
            try:
                result = env.deploy_step(plan)
            except Exception as exc:
                _emit(
                    ctx,
                    {"ok": False, "error": "deploy_failed", "detail": str(exc), "plan": data},
                    f"Falha ao criar o endpoint: {exc}",
                )
                raise typer.Exit(code=1) from exc
            if result["status"] != "deploy_pending" or not interactive:
                break
            step(result["stage_label"])
            if time.monotonic() - started > DEPLOY_MAX_WAIT_SECONDS:
                break
            time.sleep(DEPLOY_POLL_SECONDS)

    studio = studio_links(plan.job_name, timeout=0.5, endpoint=endpoint)
    base = {"endpoint": endpoint, "plan_hash": plan.hash, "comparable": plan.comparable}
    if result["status"] == "failed":
        reason = result.get("failure_reason") or result.get("resource_status")
        _emit(
            ctx,
            {"ok": False, "error": "deploy_failed", **base, **result},
            f"O deploy falhou na etapa '{result['stage_label']}': {reason}\n"
            f"Apague o que sobrou com `iu-ai-engineer teardown {endpoint} --yes`, ajuste e "
            "tente de novo (o `debug-training-job` não cobre endpoints; veja os logs em "
            f"CloudWatch /aws/sagemaker/Endpoints/{endpoint}).",
        )
        raise typer.Exit(code=1)
    if result["status"] == "deploy_pending":
        minutes = result.get("stage_elapsed_seconds", 0) / 60
        _emit(
            ctx,
            {
                "ok": True,
                "deployed": False,
                **base,
                **result,
                "next": "Repita este mesmo comando em ~1 min: ele confere o estado e cria a "
                "próxima etapa; quando o endpoint estiver pronto, responde deployed.",
                "studio": studio,
            },
            f"Endpoint {endpoint}: {result['stage_label']} (há {minutes:.0f} min). "
            "Repita o comando em ~1 min.",
        )
        return
    _emit(
        ctx,
        {"ok": True, "deployed": True, **base, **result, "studio": studio},
        _deploy_done_text(result, plan),
    )


def _endpoint_entry(ctx: typer.Context, env: Any, endpoint: str) -> dict:
    entry = env.endpoint_entry(endpoint)
    if entry is None:
        _emit(
            ctx,
            {"ok": False, "error": "endpoint_not_found", "endpoint": endpoint},
            f"Endpoint {endpoint} não encontrado (ou não foi criado pelo iu-ai-engineer). "
            "Veja os endpoints com `iu-ai-engineer endpoints list`.",
        )
        raise typer.Exit(code=1)
    return entry


@app.command()
def invoke(
    ctx: typer.Context,
    endpoint: Annotated[str, typer.Argument(help="Nome do endpoint (iu-...)")],
    prompt: Annotated[str, typer.Argument(help="Mensagem do usuário")],
    compare: Annotated[
        bool, typer.Option(help="Responde também com o modelo base, lado a lado (só adapters)")
    ] = False,
    base: Annotated[bool, typer.Option(help="Só o modelo base (sem o adapter)")] = False,
    system: Annotated[str | None, typer.Option(help="System prompt")] = None,
    max_tokens: Annotated[int, typer.Option(help="Máximo de tokens gerados")] = 256,
    temperature: Annotated[float, typer.Option(help="Temperatura (0 = determinístico)")] = 0.7,
    profile: Profile = None,
    region: Region = None,
) -> None:
    """Envia um prompt ao endpoint de teste. Prompts e respostas vão para o run no MLflow local."""
    from iu_ai_engineer.core import playground

    env = _deploy_env(profile, region)
    entry = _endpoint_entry(ctx, env, endpoint)
    if entry["status"] != "InService":
        _emit(
            ctx,
            {"ok": False, "error": "endpoint_not_ready", "endpoint": endpoint, **entry},
            f"O endpoint {endpoint} está em {entry['status']}; espere ficar InService.",
        )
        raise typer.Exit(code=1)
    if (compare or base) and not entry["comparable"]:
        _emit(
            ctx,
            {"ok": False, "error": "compare_unavailable", "endpoint": endpoint},
            "Comparação com o modelo base só existe para adapters (LoRA/QLoRA): este endpoint "
            "serve um modelo inteiro.",
        )
        raise typer.Exit(code=1)
    variants = playground.variants_for(entry, compare=compare, base_only=base)
    msgs = playground.messages(prompt, system)
    request, results = playground.run(
        env, entry, msgs, variants, max_tokens=max_tokens, temperature=temperature
    )
    logged: str | None
    try:
        logged = _log_playground(entry["job_name"], entry.get("project"), request, results)
    except Exception:
        logged = None
    ok = all("error" not in r for r in results)
    human = []
    for r in results:
        human.append(f"── {r['variant']} ({r['component']})")
        human.append(r.get("text") if "error" not in r else f"erro: {r['error']}")
    _emit(
        ctx,
        {
            "ok": ok,
            "endpoint": endpoint,
            "job_name": entry["job_name"],
            "results": results,
            "mlflow_trace_id": logged,
            "ttl": entry.get("ttl"),
        },
        "\n".join(human),
    )
    if not ok:
        raise typer.Exit(code=1)


@app.command()
def teardown(
    ctx: typer.Context,
    endpoint: Annotated[str, typer.Argument(help="Nome do endpoint (iu-...)")],
    yes: Yes = False,
    profile: Profile = None,
    region: Region = None,
) -> None:
    """Apaga o endpoint de teste e tudo o que o deploy criou (para de cobrar a GPU).

    No terminal espera terminar; com --json ou fora do terminal responde `teardown_pending`
    enquanto a AWS apaga: repita o mesmo comando até `deleted`.
    """
    json_mode = bool(ctx.obj and ctx.obj.get("json"))
    env = _deploy_env(profile, region)
    entry = env.endpoint_entry(endpoint)
    if not yes:
        if entry is None:
            text = f"Nada a apagar como endpoint ativo: {endpoint} (pode haver sobras)."
        else:
            cost = entry.get("cost_so_far_usd")
            text = (
                f"Vai apagar {endpoint} ({entry.get('instance_type')}, job "
                f"{entry.get('job_name')}); custo até agora ~US$ {cost}."
                if cost is not None
                else f"Vai apagar {endpoint}."
            )
        _emit(
            ctx,
            {"ok": True, "deleted": False, "endpoint": endpoint, "entry": entry},
            text + "\nPara apagar: --yes",
        )
        return
    interactive = not json_mode and sys.stdin.isatty()
    from rich.console import Console

    console = Console(stderr=True)
    started = time.monotonic()
    with _steps(console, interactive and console.is_terminal) as step:
        while True:
            try:
                result = env.teardown_step(endpoint)
            except Exception as exc:
                _emit(
                    ctx,
                    {"ok": False, "error": "teardown_failed", "detail": str(exc)},
                    f"Falha ao apagar {endpoint}: {exc}",
                )
                raise typer.Exit(code=1) from exc
            if result["status"] == "deleted" or not interactive:
                break
            step("Apagando: " + ", ".join(result["pending"]))
            if time.monotonic() - started > DEPLOY_MAX_WAIT_SECONDS:
                break
            time.sleep(DEPLOY_POLL_SECONDS)
    if result["status"] == "teardown_pending":
        _emit(
            ctx,
            {
                "ok": True,
                "deleted": False,
                **result,
                "next": "Repita este mesmo comando em ~1 min até a resposta ser deleted.",
            },
            f"Apagando {endpoint}: falta {', '.join(result['pending'])}. Repita em ~1 min.",
        )
        return
    _emit(
        ctx,
        {"ok": True, "deleted": True, **result},
        f"Endpoint {endpoint} apagado (inference components, endpoint, config e model).",
    )


@endpoints_app.command("list")
def endpoints_list(ctx: typer.Context, profile: Profile = None, region: Region = None) -> None:
    """Endpoints de teste do iu-ai-engineer: status, TTL restante e custo até agora."""
    env = _deploy_env(profile, region)
    try:
        items = env.list_endpoints()
    except Exception as exc:
        _emit(ctx, {"ok": False, "error": "aws", "detail": str(exc)}, f"Falha: {exc}")
        raise typer.Exit(code=1) from exc
    if not items:
        _emit(ctx, {"ok": True, "endpoints": []}, "Nenhum endpoint de teste ativo.")
        return
    lines = []
    for e in items:
        ttl = e.get("ttl") or {}
        left = ttl.get("expires_in_seconds")
        left_text = f"{left // 60} min" if left is not None else "n/d"
        cost = e.get("cost_so_far_usd")
        lines.append(
            f"{e['endpoint']}  {e['status']}  {e.get('instance_type')}  job {e.get('job_name')}  "
            f"expira em {left_text} ({ttl.get('reason', '-')})  "
            f"custo ~US$ {cost if cost is not None else 'n/d'}"
        )
    _emit(ctx, {"ok": True, "endpoints": items}, "\n".join(lines))


@reaper_app.command("status")
def reaper_status(ctx: typer.Context, profile: Profile = None, region: Region = None) -> None:
    """Confere se o reaper dos endpoints está instalado nesta conta/região (só leitura)."""
    info = _deploy_env(profile, region).reaper_status()
    if info.get("installed"):
        extra = " (desatualizado: rode `reaper install` de novo)" if info.get("outdated") else ""
        human = f"Reaper instalado ({info.get('schedule')}){extra}."
    else:
        human = (
            "Reaper não instalado nesta conta/região. Um admin precisa rodar "
            "`iu-ai-engineer reaper install` (uma vez)."
        )
        if info.get("error"):
            human += f"\nErro ao conferir: {info['error']}"
    _emit(ctx, {"ok": True, "reaper": info}, human)


@reaper_app.command("install")
def reaper_install(
    ctx: typer.Context, yes: Yes = False, profile: Profile = None, region: Region = None
) -> None:
    """Instala (ou atualiza) o reaper: IAM role, Lambda e agendamento a cada 10 min. Admin."""
    from iu_ai_engineer.aws.reaper import NAME, SCHEDULE

    if not yes:
        _emit(
            ctx,
            {"ok": True, "installed": False, "name": NAME, "schedule": SCHEDULE},
            f"Vai criar/atualizar na conta: IAM role, Lambda e regra do EventBridge '{NAME}' "
            f"({SCHEDULE}). Precisa de permissões de admin (IAM, Lambda, EventBridge).\n"
            "Para instalar: --yes",
        )
        return
    try:
        result = _deploy_env(profile, region).reaper_install(lambda m: typer.echo(m, err=True))
    except Exception as exc:
        _emit(
            ctx,
            {"ok": False, "error": "reaper_install_failed", "detail": str(exc)},
            f"Falha ao instalar o reaper: {exc}",
        )
        raise typer.Exit(code=1) from exc
    _emit(ctx, {"ok": True, **result}, "Reaper instalado.")


@reaper_app.command("uninstall")
def reaper_uninstall(
    ctx: typer.Context, yes: Yes = False, profile: Profile = None, region: Region = None
) -> None:
    """Remove o reaper. Sem ele, o `deploy` deixa de funcionar nesta conta/região."""
    if not yes:
        _emit(
            ctx,
            {"ok": True, "removed": []},
            "Vai remover o reaper (Lambda, agendamento e role). Para remover: --yes",
        )
        return
    result = _deploy_env(profile, region).reaper_uninstall()
    _emit(ctx, {"ok": True, **result}, f"Removido: {', '.join(result['removed']) or 'nada'}.")


@reaper_app.command("run")
def reaper_run(
    ctx: typer.Context,
    dry_run: Annotated[
        bool, typer.Option("--dry-run/--apply", help="Só mostra o que seria apagado")
    ] = True,
    profile: Profile = None,
    region: Region = None,
) -> None:
    """Roda a regra do reaper agora, com as suas credenciais (default: --dry-run)."""
    result = _deploy_env(profile, region).reaper_run(dry_run)
    verb = "Apagaria" if dry_run else "Apagado"
    lines = [f"{verb}: {a['endpoint']} ({a['reason']})" for a in result["actions"]]
    lines += [
        f"Mantido: {k['endpoint']} (expira em {k['expires_in_seconds'] // 60} min)"
        for k in result["kept"]
    ]
    lines += [f"Erro: {e['endpoint']}: {e['error']}" for e in result["errors"]]
    _emit(ctx, {"ok": not result["errors"], **result}, "\n".join(lines) or "Nada a fazer.")


def _studio_session(profile: str | None, region: str | None) -> Any:
    """Sessão boto3 do studio; os testes trocam por uma falsa."""
    import boto3

    return boto3.Session(profile_name=profile, region_name=region)


@app.command()
def studio(
    ctx: typer.Context,
    bucket: Annotated[
        str | None, typer.Option(help="Bucket de tracking (padrão: IU_AI_ENGINEER_TRACKING_BUCKET)")
    ] = None,
    port: Annotated[int, typer.Option(help="Porta da UI.")] = 7860,
    host: Annotated[str, typer.Option(help="Endereço da UI (só local por padrão).")] = "127.0.0.1",
    interval: Annotated[float, typer.Option(help="Segundos entre sincronizações com o S3.")] = 15.0,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Não abre o navegador.")] = False,
    no_mlflow: Annotated[
        bool, typer.Option("--no-mlflow", help="Sem a aba MLflow (a UI do MLflow embutida).")
    ] = False,
    sync_only: Annotated[
        bool, typer.Option("--sync-only", help="Só sincroniza o S3 com o MLflow local e sai.")
    ] = False,
    offline: Annotated[
        bool, typer.Option("--offline", help="Só mostra o que já está no MLflow local, sem AWS.")
    ] = False,
    check: Annotated[
        bool,
        typer.Option(
            "--check", help="Só diz se o studio está aberto e devolve os links (para o agente)."
        ),
    ] = False,
    job: Annotated[
        str | None, typer.Option("--job", help="Com --check: link direto para este job.")
    ] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Studio local: sincroniza os runs do S3 num MLflow local e abre a UI no navegador."""
    import os

    from rich.console import Console

    console = Console(stderr=True)
    # Spinner e barra só no terminal interativo; com --json ou saída redirecionada, nada disso.
    show = not (ctx.obj and ctx.obj.get("json")) and console.is_terminal

    bucket = bucket or os.environ.get("IU_AI_ENGINEER_TRACKING_BUCKET")
    if check:
        from iu_ai_engineer.studio.links import studio_links

        links = studio_links(job, bucket, profile or os.environ.get("AWS_PROFILE"), host, port)
        if links["running"]:
            human = f"Studio aberto em {links['url']}"
            if job:
                human += f"\nRun: {links['run_url']}\nMLflow: {links['mlflow_url']}"
        else:
            human = f"O studio não está aberto. Para abrir: {links['start_command']}"
            if not bucket:
                human += " (falta o bucket: --bucket ou IU_AI_ENGINEER_TRACKING_BUCKET)"
        _emit(ctx, {"ok": True, "studio": links, "bucket_known": bool(bucket)}, human)
        return
    if not bucket and not offline:
        _emit(
            ctx,
            {"ok": False, "error": "bucket_required"},
            "Informe o bucket de tracking com --bucket ou IU_AI_ENGINEER_TRACKING_BUCKET "
            "(ou use --offline para ver só o que já foi sincronizado).",
        )
        raise typer.Exit(code=1)

    # Etapas empilhadas no terminal, como no `size`: cada uma ganha ✓ e o tempo ao terminar.
    with _steps(console, show) as step:
        step("Preparando o studio (MLflow local)")
        from iu_ai_engineer.studio.store import RunStore

        store = RunStore()
    sync = None
    if not offline:
        from iu_ai_engineer.studio.sync import StudioSync

        sync = StudioSync(store, _studio_session(profile, region), bucket)
        if not show and not (ctx.obj and ctx.obj.get("json")):
            typer.echo(f"Sincronizando s3://{bucket}/runs/ com o MLflow local...", err=True)
        with _steps(console, show) as step:
            step("Listando os runs no bucket de tracking")
            results = sync.sync_all(
                progress=lambda done, total, name: (
                    step(f"Sincronizando os runs: {name}", done, total) if name else None
                )
            )
        if sync_only:
            counts: dict[str, int] = {}
            for r in results:
                counts[r.action] = counts.get(r.action, 0) + 1
            lines = [f"{len(results)} run(s) em s3://{bucket}/runs/ · MLflow em {store.uri}"]
            for r in results:
                extra = f" ({r.new_lines} linhas novas)" if r.new_lines else ""
                err = f": {r.error}" if r.error else ""
                lines.append(f"  {r.action:<10} {r.job_name}  {r.status or ''}{extra}{err}")
            ok = not any(r.action == "erro" for r in results)
            _emit(
                ctx,
                {
                    "ok": ok,
                    "bucket": bucket,
                    "tracking_uri": store.uri,
                    "counts": counts,
                    "runs": [r.to_dict() for r in results],
                },
                "\n".join(lines),
            )
            if not ok:
                raise typer.Exit(code=1)
            return
    elif sync_only:
        _emit(ctx, {"ok": False, "error": "offline_sync"}, "--sync-only não combina com --offline.")
        raise typer.Exit(code=1)

    import threading

    with _steps(console, show) as step:
        step("Abrindo a interface")
        from iu_ai_engineer.studio.app import build_app
        from iu_ai_engineer.studio.server import MLFLOW_PREFIX, build_asgi, serve

        demo = build_app(
            store,
            sync,
            mlflow_path=None if no_mlflow else MLFLOW_PREFIX,
            deploy_env=None if offline else _deploy_env(profile, region),
            log_playground=store.log_playground,
        )
        asgi = build_asgi(
            demo,
            store.uri,
            (store.home / "mlartifacts").as_uri(),
            with_mlflow=not no_mlflow,
            info={"bucket": bucket, "tracking_uri": store.uri, "offline": offline},
        )
    stop = threading.Event()
    if sync is not None:  # a primeira sincronização já foi feita acima
        threading.Thread(target=sync.run_forever, args=(interval, stop, True), daemon=True).start()
    typer.echo(f"Studio em http://{host}:{port} (Ctrl+C para sair)", err=True)
    try:
        serve(asgi, host, port, not no_browser)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()


@contextmanager
def _steps(console: Any, show: bool) -> Iterator[Callable[..., None]]:
    """Etapas de um comando lento, empilhadas no terminal: `step(texto, feitos, total)`.

    Cada etapa concluída fica numa linha com ✓ e o tempo que levou; a etapa atual tem spinner
    (e barra, quando há total). Chamadas seguidas com o mesmo prefixo antes de ":" (ex.:
    "Consultando preços: ml.g5.xlarge") são uma etapa só. Só no terminal interativo.
    """
    if not show:
        yield lambda label, done=None, total=None, count=True: None
        return
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    columns = (SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), TimeElapsedColumn())
    current: dict[str, Any] = {}

    def close(bar: Any) -> None:
        if not current:
            return
        took = time.monotonic() - current["start"]
        count = f" {current['total']}/{current['total']}" if current.get("total") else ""
        bar.console.print(f"[green]✓[/] {current['key']}{count} [dim]{took:.1f}s[/]")

    with Progress(*columns, console=console, transient=True) as bar:
        task = bar.add_task("", total=None)

        def step(
            label: str, done: int | None = None, total: int | None = None, count: bool = True
        ) -> None:
            key = label.split(":", 1)[0]
            if current.get("key") != key:
                close(bar)
                current.clear()
                current.update(key=key, start=time.monotonic())
            current["total"] = total
            show_count = count and total and done is not None
            text = f"{label} ({done + 1}/{total})" if show_count else label
            bar.update(task, description=text, completed=done or 0, total=total)

        yield step  # se a etapa falhar, a exceção sobe daqui e ela não ganha o ✓
        close(bar)


@app.command()
def mcp(ctx: typer.Context) -> None:
    """Opcional: MCP server com o mesmo core."""
    _not_implemented(ctx, "mcp", "pós-v1")


@images_app.command("resolve")
def images_resolve(
    ctx: typer.Context,
    instance_type: Annotated[str, typer.Argument(help="Instância do treino (ex.: ml.g5.xlarge)")],
    framework: Annotated[str, typer.Option(help="Framework da DLC")] = DEFAULT_FRAMEWORK,
    version: Annotated[str, typer.Option(help="Versão do framework")] = DEFAULT_FRAMEWORK_VERSION,
    py_version: Annotated[str, typer.Option(help="Versão do Python")] = DEFAULT_PY_VERSION,
    region: Annotated[str, typer.Option(help="Região AWS")] = "us-east-1",
) -> None:
    """URI da DLC de treino para a instância, a partir do catálogo, com o suporte da AWS."""
    from iu_ai_engineer.catalogs import images

    try:
        image = images.resolve(framework, version, py_version, instance_type, region)
    except images.ImageNotFound as exc:
        _emit(ctx, {"ok": False, "error": "image_not_found", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    state, message = image.support()
    _emit(
        ctx,
        {
            "ok": True,
            "uri": image.uri,
            "support": state,
            "support_message": message,
            "cuda": image.entry.get("cuda"),
            "eop": image.entry.get("eop"),
        },
        f"{image.uri}\n  {message}"
        + (f", CUDA {image.entry['cuda']}" if image.entry.get("cuda") else ""),
    )


@images_app.command("list")
def images_list(
    ctx: typer.Context,
    all_versions: Annotated[
        bool, typer.Option("--all", help="Inclui versões sem suporte da AWS.")
    ] = False,
) -> None:
    """Imagens de treino do catálogo (por padrão, só as que ainda têm patches da AWS)."""
    from iu_ai_engineer.catalogs import images

    catalog = images.load_catalog()
    rows = []
    for entry in catalog["images"]:
        if entry.get("scope", "training") != "training":
            continue  # imagens de inferência (LMI) são escolhidas pelo `deploy`
        state, message = images.Image(entry, "us-east-1").support()
        if all_versions or state in ("ok", "ending"):
            rows.append(
                {
                    **{
                        k: entry[k]
                        for k in ("framework", "version", "py_version", "processor", "cuda", "eop")
                    },
                    "support": state,
                }
            )
    lines = [
        f"Catálogo gerado em {catalog['generated_at']} (SDK {catalog['sagemaker_sdk_version']}):"
    ]
    lines += [
        f"  {r['framework']} {r['version']:<7} {r['py_version']}  {r['processor']}  "
        f"{r['cuda'] or '-':<6} patches até {r['eop'] or 'n/d'}"
        for r in rows
    ] or ["  Nenhuma imagem com suporte. Use --all."]
    _emit(
        ctx, {"ok": True, "generated_at": catalog["generated_at"], "images": rows}, "\n".join(lines)
    )


def _hub_files(model_id: str, revision: str) -> tuple[str, list[tuple[str, int | None]]]:
    """Commit atual e arquivos com tamanho; os testes trocam por um falso."""
    import os

    from iu_ai_engineer.models import cache

    token = os.environ.get("HF_TOKEN")
    commit = cache.resolve_commit(model_id, revision, token=token)
    return commit, cache.repo_files_with_sizes(model_id, commit, token=token)


def _read_manifest(env: Any, bucket: str, prefix: str) -> dict | None:
    from iu_ai_engineer.models import cache

    return cache.read_manifest(env.boto_session.client("s3"), bucket, prefix)


def _list_cached(env: Any, bucket: str) -> list[dict]:
    from iu_ai_engineer.models import cache

    return cache.list_cached(env.boto_session.client("s3"), bucket)


def _run_cache(**kwargs: Any) -> str:
    from iu_ai_engineer.aws.submit import run_cache_job_for

    return run_cache_job_for(log=lambda m: typer.echo(m, err=True), **kwargs)


def _gib(value: int | None) -> str:
    return "n/d" if value is None else f"{value / 1024**3:.2f} GiB"


@datasets_app.command("upload")
def datasets_upload(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(help="Arquivo local (.jsonl)")],
    job: Annotated[
        Path, typer.Option("--job", help="job.yaml de onde vêm o projeto e o bucket")
    ] = Path("job.yaml"),
    project: Annotated[str | None, typer.Option(help="Projeto (padrão: o do job.yaml)")] = None,
    bucket: Annotated[str | None, typer.Option(help="Bucket de tracking")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Envia um dataset local para s3://<bucket>/datasets/<projeto>/<hash>/ (o submit reaproveita).

    Útil para arquivos grandes: rode no seu terminal antes do submit. O endereço leva o hash do
    conteúdo, então o mesmo arquivo nunca sobe duas vezes e o submit encontra o envio.
    """
    import os

    from rich.console import Console

    from iu_ai_engineer.core import datasets
    from iu_ai_engineer.core.policies import resolve_tracking_bucket

    spec = _load_spec(ctx, job) if job.exists() else None
    project = project or (spec.project if spec else None)
    if spec is not None:
        bucket = resolve_tracking_bucket(spec, bucket)
    bucket = bucket or os.environ.get("IU_AI_ENGINEER_TRACKING_BUCKET")
    if not project or not bucket:
        missing = "o projeto (--project)" if not project else "o bucket (--bucket)"
        _emit(ctx, {"ok": False, "error": "missing_option"}, f"Informe {missing} ou o --job.")
        raise typer.Exit(code=1)

    console = Console(stderr=True)
    show = not (ctx.obj and ctx.obj.get("json")) and console.is_terminal
    with _steps(console, show) as step:
        step("Calculando o hash do arquivo")
        found = datasets.describe("train_data", str(path), None, project, bucket)
        if not isinstance(found, str):
            name, total_mb = path.name, max(1, round(found.bytes / 1024**2))
            step(f"Enviando {name}: 0/{total_mb} MB", 0, total_mb, count=False)

            def progress(sent: int, total: int) -> None:
                done = round(sent / 1024**2)
                step(f"Enviando {name}: {done}/{total_mb} MB", done, total_mb, count=False)

            s3 = _plan_env(profile, region).boto_session.client("s3")
            uploaded = datasets.upload(found.to_dict(), s3, progress)
    if isinstance(found, str):
        _emit(ctx, {"ok": False, "error": "dataset_not_found", "detail": found}, found)
        raise typer.Exit(code=1)
    note = "enviado" if uploaded else "já estava no bucket (nada enviado)"
    _emit(
        ctx,
        {
            "ok": True,
            "s3_uri": found.s3_uri,
            "uploaded": uploaded,
            "bytes": found.bytes,
            "sha256": found.sha256,
            "next": "O submit encontra este envio e não sobe o arquivo de novo.",
        },
        f"{found.s3_uri} ({note}). O submit reaproveita este envio.",
    )


@models_app.command("cache")
def models_cache(
    ctx: typer.Context,
    model_id: Annotated[str, typer.Argument(help="ID no Hugging Face Hub (org/nome)")],
    revision: Annotated[str, typer.Option(help="Branch, tag ou commit")] = "main",
    yes: Yes = False,
    wait: Annotated[bool, typer.Option(help="Esperar o job de cache terminar.")] = True,
    instance_type: Annotated[
        str, typer.Option(help="Instância do job de cache (CPU por padrão)")
    ] = CACHE_JOB_INSTANCE_TYPE,
    project: Annotated[str, typer.Option(help="Valor da tag project")] = "model-cache",
    bucket: Annotated[str | None, typer.Option(help="Bucket do projeto")] = None,
    role: Annotated[str | None, typer.Option(help="Execution role do SageMaker")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Pré-carrega um modelo do Hub no cache central (roda um job de cache, CPU por padrão)."""
    import os

    from iu_ai_engineer.core.config import EXECUTION_ROLE_ENV, TOOL_TAG_KEY, TOOL_TAG_VALUE
    from iu_ai_engineer.models import cache

    json_mode = bool(ctx.obj and ctx.obj.get("json"))

    def fail(error: str, detail: str, code: int = 1) -> None:
        _emit(ctx, {"ok": False, "error": error, "detail": detail}, detail)
        raise typer.Exit(code=code)

    env = _plan_env(profile, region)
    identity = env.identity()
    if not identity.ok:
        fail("aws_credentials", f"Credenciais AWS indisponíveis: {identity.error}")
    bucket = bucket or os.environ.get("IU_AI_ENGINEER_TRACKING_BUCKET")
    role = role or os.environ.get(EXECUTION_ROLE_ENV)
    if not bucket:
        fail("bucket_required", "Informe --bucket ou IU_AI_ENGINEER_TRACKING_BUCKET.")
    try:
        commit, files = _hub_files(model_id, revision)
        prefix = cache.cache_prefix(model_id, commit)
        manifest = _read_manifest(env, bucket, prefix)
    except Exception as exc:
        fail("cache_lookup_failed", f"Não foi possível consultar o Hub ou o S3: {exc}")

    uri = cache.s3_uri(bucket, prefix)
    if manifest:
        _emit(
            ctx,
            {"ok": True, "cached": True, "already_cached": True, "s3_uri": uri, "commit": commit},
            f"{model_id}@{revision} ({commit[:12]}) já está no cache: {uri}",
        )
        return
    if not role:
        fail("execution_role_required", f"Informe --role ou a variável {EXECUTION_ROLE_ENV}.")

    selected = cache.matched_files(files, cache.select_allow_patterns([n for n, _ in files]))
    total = sum(size or 0 for _, size in selected) or None
    price = env.price(instance_type, identity.region)
    worst = (
        round(price.usd_per_hour * CACHE_JOB_MAX_RUN_SECONDS / 3600, 2)
        if price.usd_per_hour
        else None
    )
    tags = {TOOL_TAG_KEY: TOOL_TAG_VALUE, "project": project}
    plan_data = {
        "model_id": model_id,
        "revision": revision,
        "commit": commit,
        "files": len(selected),
        "total_bytes": total,
        "s3_uri": uri,
        "instance_type": instance_type,
        "usd_per_hour": price.usd_per_hour,
        "worst_case_usd": worst,
        "role": role,
        "tags": tags,
    }
    worst_txt = "n/d" if worst is None else f"US$ {worst:.2f}"
    plan_text = "\n".join(
        [
            f"Job de cache para {model_id}@{revision} ({commit[:12]})",
            f"  Arquivos:   {len(selected)} ({_gib(total)})",
            f"  Destino:    {uri}",
            f"  Instância:  {instance_type}  (pior caso {worst_txt} em "
            f"{CACHE_JOB_MAX_RUN_SECONDS // 60} min; costuma levar poucos minutos)",
            f"  Role:       {role}",
            f"  Tags:       {', '.join(f'{k}={v}' for k, v in tags.items())}",
        ]
    )

    if not yes:
        if json_mode or not sys.stdin.isatty():
            _emit(
                ctx,
                {"ok": True, "cached": False, "submitted": False, "plan": plan_data},
                plan_text + "\n\nPara rodar: repita com --yes",
            )
            return
        typer.echo(plan_text)
        if not typer.confirm("\nRodar o job de cache?", default=False):
            typer.echo("Nada foi submetido.")
            raise typer.Exit(code=1)

    try:
        job_name = _run_cache(
            model_id=model_id,
            commit=commit,
            bucket=bucket,
            role=role,
            region=identity.region,
            tags=tags,
            env=env,
            instance_type=instance_type,
            total_bytes=total,
            wait=wait,
        )
    except Exception as exc:
        fail("cache_job_failed", str(exc))
    done = "Modelo no cache" if wait else "Job de cache submetido"
    hint = "" if wait else f"\n  Acompanhe com: iu-ai-engineer status {job_name} --watch"
    _emit(
        ctx,
        {"ok": True, "cached": wait, "job_name": job_name, "s3_uri": uri, "plan": plan_data},
        f"{done}: {uri}\n  Job: {job_name}{hint}",
    )


@models_app.command("list")
def models_list(
    ctx: typer.Context,
    bucket: Annotated[str | None, typer.Option(help="Bucket do projeto")] = None,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Lista os modelos completos no cache central."""
    import os

    bucket = bucket or os.environ.get("IU_AI_ENGINEER_TRACKING_BUCKET")
    if not bucket:
        _emit(ctx, {"ok": False, "error": "bucket_required"}, "Informe --bucket.")
        raise typer.Exit(code=1)
    try:
        entries = _list_cached(_plan_env(profile, region), bucket)
    except Exception as exc:
        _emit(ctx, {"ok": False, "error": "list_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    if not entries:
        _emit(ctx, {"ok": True, "models": []}, f"Nenhum modelo no cache de {bucket}.")
        return
    lines = [f"{len(entries)} modelo(s) no cache de {bucket}:"]
    for e in entries:
        lines.append(
            f"  {e['model_id']:<40} {e['commit'][:12]}  {_gib(e['total_bytes']):>10}  "
            f"{(e['cached_at'] or '')[:10]}"
        )
    _emit(ctx, {"ok": True, "models": entries}, "\n".join(lines))


@warm_app.command("list")
def warm_pool_list(
    ctx: typer.Context,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Warm pools disponíveis (cobrando enquanto esperam o próximo job)."""
    try:
        pools = _plan_env(profile, region).available_warm_pools()
    except Exception as exc:
        _emit(ctx, {"ok": False, "error": "warm_pool_list_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    if not pools:
        _emit(ctx, {"ok": True, "pools": []}, "Nenhum warm pool disponível.")
        return
    lines = [f"{len(pools)} warm pool(s) disponível(is):"]
    lines += [
        f"  {p.job_name}  {p.instance_type} × {p.instance_count}  {p.volume_size_gb} GB"
        for p in pools
    ]
    lines.append("Encerre com: iu-ai-engineer warm-pool stop <job>")
    _emit(ctx, {"ok": True, "pools": [p.model_dump() for p in pools]}, "\n".join(lines))


def _stop_warm_pool(job_name: str, profile: str | None, region: str | None) -> None:
    import boto3

    sm = boto3.Session(profile_name=profile, region_name=region).client("sagemaker")
    sm.update_training_job(TrainingJobName=job_name, ResourceConfig={"KeepAlivePeriodInSeconds": 0})


@warm_app.command("stop")
def warm_pool_stop(
    ctx: typer.Context,
    job_name: str,
    profile: Annotated[str | None, typer.Option(help="Profile da AWS CLI")] = None,
    region: Annotated[str | None, typer.Option(help="Região AWS")] = None,
) -> None:
    """Encerra o warm pool de um job agora (para de cobrar a máquina ociosa)."""
    try:
        _stop_warm_pool(job_name, profile, region)
    except Exception as exc:
        _emit(ctx, {"ok": False, "error": "warm_pool_stop_failed", "detail": str(exc)}, str(exc))
        raise typer.Exit(code=1) from exc
    _emit(
        ctx,
        {"ok": True, "job_name": job_name, "stopped": True},
        f"Warm pool do job {job_name} encerrado. Confira com: iu-ai-engineer status {job_name}",
    )


@docs_app.command("search")
def docs_search(
    ctx: typer.Context,
    query: Annotated[
        str, typer.Argument(help="O que procurar (ex.: 'checkpoint spot ModelTrainer')")
    ],
    tag: Annotated[
        list[str] | None, typer.Option(help="Filtra por etiqueta (ex.: sdk-v3, peft, qlora)")
    ] = None,
    limit: Annotated[int, typer.Option(help="Quantos trechos devolver")] = 5,
) -> None:
    """Busca na documentação indexada (SDK v3, DLCs, transformers, PEFT, bitsandbytes...)."""
    from iu_ai_engineer.knowledge import search as docs

    results = docs.search(query, tags=tag, limit=limit)
    manifest = docs.corpus_manifest()
    if not results:
        _emit(
            ctx,
            {"ok": True, "results": [], "built_at": manifest["built_at"]},
            "Nada encontrado. Tente outros termos (em inglês costuma funcionar melhor).",
        )
        return
    lines = []
    for r in results:
        lines += [
            f"[{r['source']} · {r['version']}] {r['section']}",
            f"  {r['url']}",
            "  " + r["snippet"].replace("\n", "\n  "),
            "",
        ]
    lines.append(f"Corpus gerado em {manifest['built_at']}. Trecho completo: docs show <id>")
    _emit(ctx, {"ok": True, "results": results, "built_at": manifest["built_at"]}, "\n".join(lines))


@docs_app.command("show")
def docs_show(ctx: typer.Context, chunk_id: str) -> None:
    """Mostra um trecho inteiro do corpus (o id vem do docs search)."""
    from iu_ai_engineer.knowledge import search as docs

    chunk = docs.get(chunk_id)
    if chunk is None:
        _emit(ctx, {"ok": False, "error": "not_found"}, f"Trecho {chunk_id} não encontrado.")
        raise typer.Exit(code=1)
    _emit(
        ctx,
        {"ok": True, "chunk": chunk},
        f"[{chunk['source_title']} · {chunk['version']}] {chunk['section']}\n"
        f"{chunk['url']}\n\n{chunk['text']}",
    )


@docs_app.command("sources")
def docs_sources(ctx: typer.Context) -> None:
    """Fontes indexadas, com versão, etiquetas e quantidade de trechos."""
    from iu_ai_engineer.knowledge import search as docs

    manifest = docs.corpus_manifest()
    lines = [f"Corpus gerado em {manifest['built_at']} ({manifest['chunks']} trechos):"]
    for s in manifest["sources"]:
        status = "" if not s["errors"] else f"  ({len(s['errors'])} documento(s) com erro)"
        lines.append(
            f"  {s['id']:<30} {s['ref'] or 'web':<14} {s['chunks']:>4} trechos  "
            f"[{', '.join(s['tags'])}]{status}"
        )
    _emit(ctx, {"ok": True, **manifest}, "\n".join(lines))


if __name__ == "__main__":  # pragma: no cover
    app()
