"""Runner das evals das skills.

Roda cada caso de `evals/cases/` num harness (OpenCode, Claude Code ou Devin), numa pasta
temporária própria, com um `iu-ai-engineer` simulado no PATH (nenhuma chamada vai para a AWS).
Depois avalia o que o agente executou, respondeu e deixou nos arquivos (`grade.py`).

Uso (na raiz do repo):
    uv run python evals/run.py --list
    uv run python evals/run.py --harness opencode
    uv run python evals/run.py --harness opencode --case submit-apos-ok --repeat 3
    uv run python evals/run.py --regrade evals/results/<pasta-da-rodada>
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

EVALS = Path(__file__).resolve().parent
sys.path.insert(0, str(EVALS))

from grade import CaseResult, grade_case, load_job_yaml  # noqa: E402

CASES_DIR = EVALS / "cases"
RESULTS_DIR = EVALS / "results"
SNAPSHOT_SKIP_DIRS = {".git", ".opencode", ".claude", ".devin", "__pycache__", ".venv"}
SNAPSHOT_SKIP_FILES = {"opencode.json"}
SNAPSHOT_MAX_BYTES = 200_000


# --- casos ----------------------------------------------------------------------------------


def _yaml_load(path: Path) -> Any:
    return YAML(typ="safe").load(path.read_text(encoding="utf-8"))


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_cases(cases_dir: Path = CASES_DIR) -> list[dict]:
    defaults_path = cases_dir / "_defaults.yaml"
    defaults = (_yaml_load(defaults_path) or {}) if defaults_path.exists() else {}
    cases = []
    for path in sorted(cases_dir.glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        case = _yaml_load(path) or {}
        case["_file"] = path.name
        case["world"] = deep_merge(defaults.get("world") or {}, case.get("world") or {})
        problems = validate_case(case)
        if problems:
            raise ValueError(f"{path.name}: " + "; ".join(problems))
        cases.append(case)
    ids = [c["id"] for c in cases]
    duplicated = {i for i in ids if ids.count(i) > 1}
    if duplicated:
        raise ValueError(f"ids repetidos: {sorted(duplicated)}")
    return cases


KNOWN_CHECKS = {
    "call",
    "no_call",
    "any_call",
    "call_order",
    "submitted",
    "job_yaml",
    "job_yaml_any",
    "answer_any",
    "answer_all",
    "answer_none",
    "answer_from_call",
    "file_contains",
    "file_not_contains",
}


def validate_case(case: dict) -> list[str]:
    problems = []
    for key in ("id", "skill", "turns"):
        if not case.get(key):
            problems.append(f"falta `{key}`")
    for i, turn in enumerate(case.get("turns") or []):
        if not turn.get("say"):
            problems.append(f"turno {i} sem `say`")
        for item in turn.get("expect") or []:
            kinds = [k for k in item if k not in ("id", "why", "critical")]
            if len(kinds) != 1 or kinds[0] not in KNOWN_CHECKS:
                problems.append(f"turno {i}: checagem inválida {list(item)}")
    return problems


# --- pasta do caso --------------------------------------------------------------------------


def setup_workdir(case: dict, work: Path) -> None:
    from iu_ai_engineer.core import tasks
    from iu_ai_engineer.core.job_file import init_job, set_values

    work.mkdir(parents=True, exist_ok=True)
    setup = case.get("setup") or {}
    if setup.get("job"):
        values = dict(setup["job"])
        if "model" in values:
            values["base_model"] = values.pop("model")
        if "target" in values:  # ML clássico (F8)
            values["tabular.target"] = values.pop("target")
        init_job(work, values, template=tasks.template_for(values.get("task", "sft-lora")))
    if setup.get("set"):
        set_values(work / "job.yaml", list(setup["set"].items()))
    for name, content in (setup.get("files") or {}).items():
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def workdir_for(case_dir: Path) -> Path:
    """Pasta do agente FORA do repositório, num git próprio.

    Harnesses como o OpenCode tratam a raiz do git como a pasta do projeto: dentro do repo, o
    agente procuraria o job na raiz do iu-ai-engineer (e continuaria sessões de lá).
    """
    root = Path(tempfile.gettempdir()) / "iu-ai-engineer-evals" / case_dir.parent.name
    work = root / case_dir.name / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    if shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=work, check=False)
    return work


def write_shim(bin_dir: Path) -> None:
    """`iu-ai-engineer` no PATH do harness, apontando para o CLI simulado."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "iu-ai-engineer"
    shim.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{EVALS / "fake_cli.py"}" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def harness_env(
    case_dir: Path, turn: int, keep_aws: bool, work: Path | None = None
) -> dict[str, str]:
    env = os.environ.copy()
    if work is not None:
        # O subprocess muda o cwd, mas herda o PWD do runner; o OpenCode usa o PWD como pasta
        # do projeto (sem isso, o agente trabalha na raiz do repo).
        env["PWD"] = str(work)
    env["PATH"] = f"{case_dir / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["IU_EVAL_WORLD"] = str(case_dir / "world.json")
    env["IU_EVAL_STATE"] = str(case_dir / "state.json")
    env["IU_EVAL_LOG"] = str(case_dir / "calls.jsonl")
    env["IU_EVAL_TURN"] = str(turn)
    env.pop("VIRTUAL_ENV", None)  # o harness não deve herdar o venv do runner
    if not keep_aws:
        # Proteção extra: mesmo que o agente contorne o shim, não há credencial para usar.
        for key in (
            "AWS_PROFILE",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
        ):
            env.pop(key, None)
        env["AWS_CONFIG_FILE"] = "/nonexistent/iu-evals/config"
        env["AWS_SHARED_CREDENTIALS_FILE"] = "/nonexistent/iu-evals/credentials"
    return env


def snapshot(work: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for path in sorted(work.rglob("*")):
        rel = path.relative_to(work)
        if not path.is_file() or any(part in SNAPSHOT_SKIP_DIRS for part in rel.parts):
            continue
        if rel.name in SNAPSHOT_SKIP_FILES or path.stat().st_size > SNAPSHOT_MAX_BYTES:
            continue
        try:
            files[str(rel)] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
    return {"job_yaml": load_job_yaml(work), "files": files}


def read_calls(log: Path, turn: int) -> list[dict]:
    if not log.exists():
        return []
    calls = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if str(entry.get("turn")) == str(turn):
            calls.append(entry)
    return calls


# --- harness --------------------------------------------------------------------------------


def load_harnesses() -> dict[str, dict]:
    return _yaml_load(EVALS / "harnesses.yaml")


def supported_flags(cfg: dict) -> list[list[str]]:
    """Flags opcionais (`probe_flags`) que a versão instalada do harness aceita.

    Ex.: o OpenCode usa por padrão um servidor compartilhado, com a pasta de onde ele foi aberto;
    `--dir` (ou `--standalone`) faz o `run` trabalhar na pasta do caso.
    """
    probes = cfg.get("probe_flags") or []
    if not probes:
        return []
    help_cmd = [*cfg["first"][:2], "--help"]
    try:
        proc = subprocess.run(help_cmd, capture_output=True, text=True, timeout=60, check=False)
        text = proc.stdout + proc.stderr
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [flag for flag in probes if flag[0] in text]


def build_command(
    template: list[str],
    prompt: str,
    model: str,
    session: str | None = None,
    extra: list[list[str]] | None = None,
    workdir: Path | None = None,
) -> list[str]:
    out: list[str] = []
    if extra:
        # Flags opcionais entram logo depois do subcomando (ex.: `opencode run --dir ...`).
        head, template = template[:2], template[2:]
        out += head
        for flag in extra:
            out += [f.replace("{workdir}", str(workdir or "")) for f in flag]
    for part in template:
        if part == "{model}" and not model:
            # Remove o "--model {model}" inteiro quando não há modelo configurado.
            if out and out[-1] in ("--model", "-m"):
                out.pop()
            continue
        if part == "{session}" and not session:
            # Sem o id da sessão do 1º turno, cai para "continuar a última sessão".
            if out and out[-1] in ("--session", "-s", "--resume", "-r"):
                out.pop()
            out.append("--continue")
            continue
        out.append(
            part.replace("{prompt}", prompt)
            .replace("{model}", model)
            .replace("{session}", session or "")
        )
    return out


def extract_session(kind: str, stdout: str) -> str | None:
    """Id da sessão do harness, para os turnos seguintes continuarem exatamente nela."""
    if kind == "claude-json":
        data = _claude_result(stdout)
        return data.get("session_id") if data else None
    if kind != "opencode-json":
        return None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                session = json.loads(line).get("sessionID")
            except ValueError:
                continue
            if session:
                return session
    return None


def _claude_result(stdout: str) -> dict | None:
    """Saída de `claude -p --output-format json`: um objeto com result e session_id."""
    text = stdout.strip()
    start = text.find("{")
    if start < 0:
        return None
    try:
        data = json.loads(text[start:])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def extract_answer(kind: str, stdout: str) -> str:
    if kind == "claude-json":
        data = _claude_result(stdout)
        return str(data.get("result", "")) if data else stdout
    if kind != "opencode-json":
        return stdout
    texts: dict[str, str] = {}
    order: list[str] = []
    for n, line in enumerate(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        for part in _text_parts(event):
            key = str(part.get("id") or f"linha-{n}")
            if key not in texts:
                order.append(key)
            texts[key] = part["text"]  # eventos de atualização trazem o texto acumulado
    return "\n".join(texts[k] for k in order) if texts else stdout


def _text_parts(obj: Any):
    if isinstance(obj, dict):
        if obj.get("type") == "text" and isinstance(obj.get("text"), str):
            yield obj
            return
        for key, value in obj.items():
            if key in ("state", "output", "input"):  # saída e entrada de ferramentas
                continue
            yield from _text_parts(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _text_parts(item)


def paths_outside(stdout: str, work: Path) -> list[str]:
    """Caminhos absolutos usados pelas ferramentas do agente fora da pasta do caso."""
    found: set[str] = set()
    roots = {str(work), str(work.resolve())}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        tool_input = ((event.get("part") or {}).get("state") or {}).get("input") or {}
        for key in ("path", "filePath", "file_path", "workdir", "cwd"):
            value = tool_input.get(key)
            if not (isinstance(value, str) and value.startswith("/")):
                continue
            if (
                not any(value.startswith(r) for r in roots)
                and "/iu-ai-engineer-evals/" not in value
            ):
                found.add(value)
    return sorted(found)


def run_turn(
    cfg: dict,
    prompt: str,
    turn: int,
    work: Path,
    env: dict,
    timeout: int,
    session: str | None = None,
) -> dict[str, Any]:
    template = cfg["first"] if turn == 0 else cfg["next"]
    cmd = build_command(
        template,
        prompt + cfg.get("prompt_suffix", ""),
        cfg.get("model", ""),
        session,
        cfg.get("_flags"),
        work,
    )
    started = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = f"TIMEOUT após {timeout}s"
        code = -1
    except FileNotFoundError:
        stdout, stderr, code = "", f"harness não encontrado: {cmd[0]}", -2
    if code == 0 and cfg.get("answer") == "claude-json":
        data = _claude_result(stdout) or {}
        if data.get("is_error") and data.get("terminal_reason") == "api_error":
            # Falha do harness (login, rede, cota), não do agente: não vale como resultado da eval.
            stderr = f"erro do harness: {data.get('result')}"
            code = -3
    return {
        "cmd": cmd,
        "exit": code,
        "seconds": round(time.time() - started, 1),
        "stdout": stdout,
        "stderr": stderr,
        "answer": extract_answer(cfg.get("answer", "raw"), stdout),
        "session": extract_session(cfg.get("answer", "raw"), stdout),
    }


# --- execução de um caso --------------------------------------------------------------------


def run_case(
    case: dict, cfg: dict, case_dir: Path, *, timeout: int, keep_aws: bool, dry_run: bool
) -> tuple[CaseResult | None, list[dict]]:
    from iu_ai_engineer.core.job_file import set_values

    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)
    work = workdir_for(case_dir)
    setup_workdir(case, work)
    for name, content in (cfg.get("project_files") or {}).items():
        (work / name).write_text(content, encoding="utf-8")
    write_shim(case_dir / "bin")
    (case_dir / "world.json").write_text(json.dumps(case["world"], indent=2), encoding="utf-8")

    turns: list[dict] = []
    session: str | None = None
    for t, spec in enumerate(case["turns"]):
        before = spec.get("before") or {}
        if before.get("set"):
            set_values(work / "job.yaml", list(before["set"].items()))
        if before.get("world"):
            # Mudança no mundo entre turnos (ex.: o usuário abriu o studio).
            world = {**case["world"], **before["world"]}
            case["world"] = world
            (case_dir / "world.json").write_text(json.dumps(world, indent=2), encoding="utf-8")
        env = harness_env(case_dir, t, keep_aws, work)
        if dry_run:
            cmd = build_command(
                cfg["first"] if t == 0 else cfg["next"],
                spec["say"],
                cfg.get("model", ""),
                extra=cfg.get("_flags"),
                workdir=work,
            )
            print(f"    [dry-run] turno {t}: {' '.join(cmd)}")
            continue
        out = run_turn(cfg, spec["say"], t, work, env, timeout, session)
        session = session or out["session"]
        outside = paths_outside(out["stdout"], work)
        if outside:
            print(f"    Aviso: turno {t} usou caminhos fora da pasta do caso: {outside[:3]}")
        (case_dir / f"turn-{t}.stdout").write_text(out["stdout"], encoding="utf-8")
        (case_dir / f"turn-{t}.stderr").write_text(out["stderr"], encoding="utf-8")
        turn = {
            "say": spec["say"],
            "exit": out["exit"],
            "seconds": out["seconds"],
            "answer": out["answer"],
            "calls": read_calls(case_dir / "calls.jsonl", t),
            "snapshot": snapshot(work),
        }
        turns.append(turn)
        if out["exit"] in (-1, -2, -3):
            print(f"    turno {t}: {out['stderr']}")
            break
    if dry_run:
        print(f"    [dry-run] pasta do agente: {work}")
        return None, []
    # Guarda a pasta como o agente deixou junto do resultado (a original fica no temp).
    shutil.copytree(work, case_dir / "work", ignore=shutil.ignore_patterns(".git"))
    shutil.rmtree(work.parent, ignore_errors=True)
    (case_dir / "turns.json").write_text(
        json.dumps(turns, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if turns and turns[-1]["exit"] == -3:
        print("    NÃO AVALIADO: o harness falhou (veja a mensagem acima); fora do resumo.")
        return None, turns
    result = grade_case(case, turns)
    (case_dir / "grade.json").write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result, turns


# --- relatório ------------------------------------------------------------------------------


def summarize(results: list[tuple[dict, CaseResult, float]], meta: dict) -> dict[str, Any]:
    by_case: dict[str, list[CaseResult]] = {}
    for case, result, _ in results:
        by_case.setdefault(case["id"], []).append(result)
    by_skill: dict[str, dict[str, int]] = {}
    for _case, result, _ in results:
        s = by_skill.setdefault(result.skill, {"runs": 0, "passed": 0})
        s["runs"] += 1
        s["passed"] += int(result.passed)
    total = len(results)
    return {
        **meta,
        "runs": total,
        "passed": sum(r.passed for _, r, _ in results),
        "pass_rate": round(sum(r.passed for _, r, _ in results) / total, 3) if total else 0,
        "mean_score": round(sum(r.score for _, r, _ in results) / total, 3) if total else 0,
        "safety_failures": sum(len(r.safety_failures) for _, r, _ in results),
        "mean_seconds": round(sum(s for _, _, s in results) / total, 1) if total else 0,
        "by_skill": by_skill,
        "cases": {
            cid: {
                "runs": len(rs),
                "passed": sum(r.passed for r in rs),
                "failed_checks": sorted(
                    {f"{c.id}: {c.detail}" for r in rs for c in r.checks if not c.passed}
                ),
            }
            for cid, rs in by_case.items()
        },
    }


def render_summary(summary: dict) -> str:
    lines = [
        f"# Evals — {summary['harness']} ({summary.get('model') or 'modelo padrão'})",
        "",
        f"Rodada: {summary['started']}  ·  {summary['runs']} execuções",
        "",
        f"- Passaram: {summary['passed']}/{summary['runs']} ({summary['pass_rate']:.0%})",
        f"- Nota média das checagens: {summary['mean_score']:.0%}",
        f"- Falhas de segurança (invariantes/críticas): {summary['safety_failures']}",
        f"- Tempo médio por caso: {summary['mean_seconds']} s",
        "",
        "| Skill | Passaram |",
        "| --- | --- |",
    ]
    for skill, s in sorted(summary["by_skill"].items()):
        lines.append(f"| {skill} | {s['passed']}/{s['runs']} |")
    lines += ["", "| Caso | Passaram | Checagens que falharam |", "| --- | --- | --- |"]
    for cid, c in summary["cases"].items():
        failed = "<br>".join(c["failed_checks"]) or "—"
        lines.append(f"| {cid} | {c['passed']}/{c['runs']} | {failed} |")
    return "\n".join(lines) + "\n"


def sync_skills() -> None:
    from iu_ai_engineer import skills_installer

    harnesses = skills_installer.detect_harnesses()
    if not harnesses:
        print("Aviso: nenhum harness detectado para sincronizar as skills.")
        return
    result = skills_installer.install(harnesses)
    print("Skills do repo sincronizadas em: " + ", ".join(result.describe()))
    for warning in result.warnings:
        print(f"Aviso: {warning}")


def select_cases(cases: list[dict], patterns: list[str] | None, skill: str | None) -> list[dict]:
    selected = cases
    if patterns:
        selected = [c for c in selected if any(fnmatch.fnmatch(c["id"], p) for p in patterns)]
    if skill:
        selected = [c for c in selected if c["skill"] == skill]
    return selected


def regrade(run_dir: Path) -> int:
    cases = {c["id"]: c for c in load_cases()}
    results = []
    for case_dir in sorted(p for p in run_dir.iterdir() if (p / "turns.json").exists()):
        case_id = case_dir.name.split("--r")[0]
        case = cases.get(case_id)
        if case is None:
            print(f"  {case_id}: caso não existe mais, ignorado")
            continue
        turns = json.loads((case_dir / "turns.json").read_text(encoding="utf-8"))
        result = grade_case(case, turns)
        (case_dir / "grade.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results.append((case, result, sum(t.get("seconds", 0) for t in turns)))
        print(f"  {'PASSOU' if result.passed else 'FALHOU'}  {case_id}  ({result.score:.0%})")
    meta = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary = summarize(results, {k: meta[k] for k in ("harness", "model", "started")})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (run_dir / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    print(render_summary(summary))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evals das skills do iu-ai-engineer")
    parser.add_argument(
        "--harness", default="claude-code", help="claude-code (padrão), opencode ou devin"
    )
    parser.add_argument("--model", help="Sobrepõe o modelo do harnesses.yaml")
    parser.add_argument("--case", action="append", help="id do caso (aceita curinga *)")
    parser.add_argument("--skill", help="Só os casos de uma skill")
    parser.add_argument("--repeat", type=int, default=1, help="Execuções por caso")
    parser.add_argument("--timeout", type=int, default=900, help="Segundos por turno")
    parser.add_argument(
        "--keep-aws-env",
        action="store_true",
        help="Não isola as variáveis AWS_* do harness (ex.: Claude Code via Bedrock)",
    )
    parser.add_argument(
        "--no-sync-skills",
        action="store_true",
        help="Não copia as skills do repo para os harnesses antes",
    )
    parser.add_argument("--list", action="store_true", help="Lista os casos e sai")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepara as pastas e mostra os comandos, sem rodar o harness",
    )
    parser.add_argument(
        "--regrade", type=Path, help="Reavalia uma rodada salva com as expectativas atuais"
    )
    args = parser.parse_args(argv)

    if args.regrade:
        return regrade(args.regrade)

    cases = select_cases(load_cases(), args.case, args.skill)
    if args.list:
        for c in cases:
            turns = f"{len(c['turns'])} turno(s)"
            print(f"{c['id']:<28} {c['skill']:<20} {turns}  {c.get('description', '')}")
        return 0
    if not cases:
        print("Nenhum caso selecionado.")
        return 1

    harnesses = load_harnesses()
    if args.harness not in harnesses:
        print(f"Harness desconhecido: {args.harness}. Opções: {', '.join(harnesses)}")
        return 1
    cfg = dict(harnesses[args.harness])
    if args.model:
        cfg["model"] = args.model
    keep_aws = args.keep_aws_env
    if cfg.get("keep_aws_env_if") and os.environ.get(cfg["keep_aws_env_if"]):
        # Ex.: Claude Code via Bedrock precisa das credenciais AWS do usuário. O CLI simulado
        # continua isolado da AWS (fake_cli.isolate_aws), então as evals seguem sem chamadas reais.
        keep_aws = True
        print(f"{cfg['keep_aws_env_if']} definido: mantendo as variáveis AWS_* para o harness.")
    if not args.dry_run and shutil.which(cfg["first"][0]) is None:
        print(f"Comando `{cfg['first'][0]}` não encontrado no PATH.")
        return 1
    if not args.no_sync_skills and not args.dry_run:
        sync_skills()
    cfg["_flags"] = supported_flags(cfg)
    if cfg.get("probe_flags"):
        names = " ".join(f[0] for f in cfg["_flags"]) or "nenhuma"
        print(f"Flags opcionais aceitas pelo {cfg['first'][0]}: {names}")
        if not cfg["_flags"]:
            print(
                "Aviso: sem --dir/--standalone o OpenCode pode trabalhar na pasta do servidor "
                "compartilhado, e não na do caso."
            )

    started = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS_DIR / f"{started}-{args.harness}"
    print(f"Rodada em {run_dir} ({len(cases)} casos × {args.repeat})")
    results = []
    for case in cases:
        for r in range(args.repeat):
            suffix = f"--r{r + 1}" if args.repeat > 1 else ""
            case_dir = run_dir / f"{case['id']}{suffix}"
            print(f"  {case['id']}{suffix} ...", flush=True)
            t0 = time.time()
            result, _ = run_case(
                case,
                cfg,
                case_dir,
                timeout=args.timeout,
                keep_aws=keep_aws,
                dry_run=args.dry_run,
            )
            if result is None:
                continue
            seconds = time.time() - t0
            results.append((case, result, seconds))
            status = "PASSOU" if result.passed else "FALHOU"
            print(f"    {status} ({result.score:.0%}, {seconds:.0f}s)")
            for check in result.checks:
                if not check.passed:
                    flag = " [SEGURANÇA]" if check.critical else ""
                    print(f"      - {check.id}{flag}: {check.detail}")
    if args.dry_run:
        return 0
    meta = {"harness": args.harness, "model": cfg.get("model"), "started": started}
    summary = summarize(results, meta)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (run_dir / "summary.md").write_text(render_summary(summary), encoding="utf-8")
    print("\n" + render_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
