"""`iu-ai-engineer` simulado para as evals.

O runner coloca um executável `iu-ai-engineer` no PATH do harness que chama este script com o
Python do projeto. Ele roda o CLI de verdade, trocando só as funções que falam com a AWS e com o
Hub (as mesmas que os testes trocam) pelo mundo simulado do caso (`world.py`).

Cada chamada é registrada em `IU_EVAL_LOG` (JSONL) com os argumentos, o código de saída e a
saída, para o avaliador conferir o que o agente executou e o que ele viu.

Variáveis de ambiente (definidas pelo runner):
- IU_EVAL_WORLD: JSON/YAML com o mundo do caso.
- IU_EVAL_STATE: arquivo de estado (jobs submetidos etc.).
- IU_EVAL_LOG:   JSONL onde as chamadas são registradas.
- IU_EVAL_TURN:  número do turno atual (0, 1, ...).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GROUPS = {"skills", "images", "docs", "warm-pool", "models", "datasets", "endpoints", "reaper"}
BLOCKED = {"skills install": "desabilitado nas evals (alteraria as skills instaladas)"}
MAX_LOGGED_OUTPUT = 60_000


def command_of(argv: list[str]) -> str:
    """'submit', 'models cache', 'docs search'... (ignora opções antes do comando)."""
    words = [a for a in argv if not a.startswith("-")]
    if not words:
        return ""
    if words[0] in GROUPS and len(words) > 1:
        return f"{words[0]} {words[1]}"
    return words[0]


def isolate_aws() -> None:
    """Garante que nenhum caminho de código alcance a AWS de verdade."""
    for key in (
        "AWS_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_DEFAULT_PROFILE",
    ):
        os.environ.pop(key, None)
    os.environ["AWS_CONFIG_FILE"] = "/nonexistent/iu-evals/config"
    os.environ["AWS_SHARED_CREDENTIALS_FILE"] = "/nonexistent/iu-evals/credentials"
    os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
    # O mundo simulado é sempre us-east-1, mesmo que o shell do usuário aponte outra região.
    os.environ["AWS_DEFAULT_REGION"] = "us-east-1"
    os.environ["HF_HUB_OFFLINE"] = "1"


def patch_cli(cli: Any, world: Any) -> None:
    from world import BUCKET, ROLE

    # Sobrescreve (não setdefault): o bucket e a role reais do shell do usuário não podem vazar
    # para o mundo simulado.
    os.environ["IU_AI_ENGINEER_TRACKING_BUCKET"] = BUCKET
    role = (world.data.get("env") or {}).get("execution_role", ROLE)
    if role:
        os.environ["IU_AI_ENGINEER_EXECUTION_ROLE"] = role
    else:
        os.environ.pop("IU_AI_ENGINEER_EXECUTION_ROLE", None)

    def submit(
        spec: Any,
        plan: Any,
        job_dir: Path,
        env: Any,
        wait_cache: bool = True,
        retry_cache: bool = False,
    ) -> Any:
        from iu_ai_engineer.aws.submit import CachePending

        state = world.state()
        n = len(state["submitted"]) + 1
        job_name = f"{spec.name}-eval-{n:03d}"
        cache_job = None
        if plan.model and plan.model.cache == "miss":
            pending = state.setdefault("cache_pending", {})
            entry = pending.get(spec.base_model)
            if entry is None:
                cache_job = f"iu-model-cache-eval-{len(state['cache_jobs']) + 1:03d}"
                state["cache_jobs"].append(cache_job)
                entry = {"job": cache_job, "calls": 0}
                pending[spec.base_model] = entry
            cache_job = entry["job"]
            # Fora do terminal o submit não espera o cache: responde pendente nas primeiras
            # chamadas (o mundo do caso diz quantas) e envia o treino depois.
            calls_needed = int(world._model(spec.base_model).get("cache_pending_calls", 1))
            if not wait_cache and entry["calls"] < calls_needed:
                entry["calls"] += 1
                world.save_state(state)
                raise CachePending(cache_job, 60.0 * (entry["calls"] - 1), entry["calls"] == 1)
        state["submitted"].append(
            {"job_name": job_name, "instance_type": spec.instance_type, "plan_hash": plan.hash}
        )
        world.save_state(state)
        run = f"s3://{BUCKET}/runs/{job_name}/"
        return SimpleNamespace(
            job_name=job_name, run_prefix=run, plan_uri=f"{run}plan.json", cache_job_name=cache_job
        )

    def run_cache(**kwargs: Any) -> str:
        state = world.state()
        name = f"iu-model-cache-eval-{len(state['cache_jobs']) + 1:03d}"
        state["cache_jobs"].append(name)
        world.save_state(state)
        return name

    def stop_pool(job_name: str, profile: Any, region: Any) -> None:
        state = world.state()
        state["stopped_pools"].append(job_name)
        world.save_state(state)

    def price(session: Any, instance_type: str | None) -> tuple[float | None, str]:
        if not instance_type:
            return None, "indisponível"
        return world.price(instance_type, None).usd_per_hour, "simulado"

    cli._plan_env = lambda profile, region: world
    cli._submit = submit
    cli._run_reader = lambda job, bucket, profile, region: (world.reader(job), None)
    cli._price = price
    cli._hub_files = lambda model_id, revision: world.hub_files(model_id)
    cli._read_manifest = lambda env, bucket, prefix: world.manifest(prefix)
    cli._list_cached = lambda env, bucket: world.cached_models(bucket)
    cli._run_cache = run_cache
    cli._stop_warm_pool = stop_pool
    cli.describe_credentials = lambda profile=None, region=None: world.credentials()
    cli.skills_installer.installed_versions = lambda home=None: {}

    # F4: endpoint de teste simulado; os prompts ficam no estado em vez do MLflow do usuário.
    from world import WorldDeployEnv

    deploy_env = WorldDeployEnv(world)
    cli._deploy_env = lambda profile, region: deploy_env

    def log_playground(job: str, project: Any, request: dict, results: list) -> str:
        state = world.state()
        state.setdefault("playground_logs", []).append({"job": job, "variants": len(results)})
        world.save_state(state)
        return f"tr-eval-{len(state['playground_logs']):03d}"

    cli._log_playground = log_playground

    # Studio: o mundo do caso diz se há um studio aberto (nada de rede de verdade).
    from iu_ai_engineer.studio import links

    studio = world.data.get("studio") or {}
    links.probe = lambda host="127.0.0.1", port=7860, timeout=1.0: (
        {"app": links.APP_ID, "bucket": BUCKET} if studio.get("running") else None
    )


class Tee(io.TextIOBase):
    def __init__(self, real: Any):
        self.real = real
        self.buffer_text = io.StringIO()

    def write(self, text: str) -> int:
        self.buffer_text.write(text)
        return self.real.write(text)

    def flush(self) -> None:
        self.real.flush()

    def isatty(self) -> bool:
        return False


def log_call(argv: list[str], code: int, out: str, err: str, started: float) -> None:
    path = os.environ.get("IU_EVAL_LOG")
    if not path:
        return
    entry: dict[str, Any] = {
        "turn": os.environ.get("IU_EVAL_TURN", "?"),
        "argv": argv,
        "cmd": command_of(argv),
        "exit": code,
        "cwd": os.getcwd(),
        "seconds": round(time.time() - started, 2),
        "stdout": out[:MAX_LOGGED_OUTPUT],
        "stderr": err[-4000:],
    }
    with contextlib.suppress(ValueError):
        entry["json"] = json.loads(out)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def main(argv: list[str]) -> int:
    started = time.time()
    isolate_aws()
    cmd = command_of(argv)
    if cmd == "studio" and "--check" not in argv:
        # Subir o studio prende o harness (servidor que roda até o usuário fechar). A skill manda
        # o agente pedir ao usuário que rode no terminal dele; aqui só registramos a tentativa.
        msg = json.dumps(
            {"ok": False, "error": "blocked_in_evals", "detail": "studio é um servidor"}
        )
        print(msg)
        log_call(argv, 2, msg, "", started)
        return 2
    if cmd in BLOCKED:
        msg = json.dumps({"ok": False, "error": "blocked_in_evals", "detail": BLOCKED[cmd]})
        print(msg)
        log_call(argv, 2, msg, "", started)
        return 2

    from world import World

    from iu_ai_engineer.cli import main as cli

    world = World.load(os.environ["IU_EVAL_WORLD"], os.environ.get("IU_EVAL_STATE"))
    patch_cli(cli, world)

    out, err = Tee(sys.stdout), Tee(sys.stderr)
    sys.stdout, sys.stderr = out, err
    code = 0
    try:
        cli.app(args=argv, prog_name="iu-ai-engineer", standalone_mode=True)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.stdout, sys.stderr = out.real, err.real
    log_call(argv, code, out.buffer_text.getvalue(), err.buffer_text.getvalue(), started)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
