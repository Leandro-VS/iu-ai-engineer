"""Submete o spike F0: LoRA com tracking via S3 e cache central de modelos.

Uso (na raiz do repo):
    uv run --group spike python spikes/f0_lora_tracking/launch.py --profile iu-ds

O que o script faz:
1. Gera um dataset sintético pequeno (contas simples) e envia para datasets/ no bucket.
2. Resolve a origem do modelo:
   - cache (default): descobre o commit atual no Hub e procura o modelo em models/.
     Se não estiver lá, roda antes um job de cache em CPU que baixa do Hub e grava em models/.
   - hub: o próprio treino baixa do Hub (sem cache).
   - --model-s3-uri: usa um modelo que já está no S3.
3. Monta o source_dir do treino: train.py + requirements.txt + iu_tracking.
4. Submete o treino com o ModelTrainer do SDK v3, sem esperar.
5. Imprime o comando do poll.py.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
import time
from pathlib import Path

import boto3

from iu_ai_engineer.core.config import (
    CACHE_JOB_INSTANCE_TYPE,
    PROJECT_TAG_KEY,
    TOOL_TAG_KEY,
    TOOL_TAG_VALUE,
)
from iu_ai_engineer.models import cache

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TRACKING_PKG = REPO / "src" / "iu_ai_engineer" / "tracking"
FILL_JOB_SCRIPT = REPO / "src" / "iu_ai_engineer" / "models" / "fill_job.py"
DATASET_KEY = "datasets/spike-f0/train.jsonl"


def build_dataset(n: int = 600, seed: int = 42) -> str:
    rng = random.Random(seed)
    lines = []
    for _ in range(n):
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        op = rng.choice(["+", "-", "x"])
        result = a + b if op == "+" else a - b if op == "-" else a * b
        lines.append(
            json.dumps(
                {"prompt": f"Quanto é {a} {op} {b}?", "completion": f"{a} {op} {b} = {result}."},
                ensure_ascii=False,
            )
        )
    return "\n".join(lines) + "\n"


def build_source_dir(target: Path) -> None:
    shutil.copy2(HERE / "train.py", target / "train.py")
    shutil.copy2(HERE / "requirements.txt", target / "requirements.txt")
    shutil.copytree(
        TRACKING_PKG, target / "iu_tracking", ignore=shutil.ignore_patterns("__pycache__")
    )


def build_cache_source_dir(target: Path) -> None:
    shutil.copy2(FILL_JOB_SCRIPT, target / "fill_job.py")
    (target / "requirements.txt").write_text("huggingface_hub>=0.25\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--profile", default="iu-ds", help="Profile da AWS CLI (default: iu-ds)")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--bucket", help="Bucket do projeto (default: iu-ai-engineer-tracking-<conta>)")
    p.add_argument("--role-name", default="iu-ai-engineer-sagemaker-exec")
    p.add_argument("--instance-type", default="ml.g6.xlarge")
    p.add_argument("--pytorch-version", default="2.8.0")
    p.add_argument("--py-version", default="py312")
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--max-run-seconds", type=int, default=3600)
    p.add_argument("--spot", action="store_true", help="Usa managed spot training")
    p.add_argument("--project", default="spike-f0")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--model-revision", default="main")
    p.add_argument(
        "--model-source",
        choices=["cache", "hub"],
        default="cache",
        help="cache: usa models/ e cacheia se faltar (default). hub: treino baixa do Hub.",
    )
    p.add_argument("--model-s3-uri", help="Usa um modelo que já está no S3 (ignora --model-*)")
    p.add_argument("--cache-instance-type", default=CACHE_JOB_INSTANCE_TYPE)
    p.add_argument("--cache-max-run-seconds", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true", help="Mostra o plano e não submete nada")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Imports do SDK v3 aqui para o --help funcionar sem ele instalado.
    from sagemaker.core import image_uris
    from sagemaker.core.helper.session_helper import Session
    from sagemaker.train import ModelTrainer
    from sagemaker.train.configs import (
        CheckpointConfig,
        Compute,
        InputData,
        SourceCode,
        StoppingCondition,
        Tag,
    )

    boto_session = boto3.Session(profile_name=args.profile, region_name=args.region)
    identity = boto_session.client("sts").get_caller_identity()
    account = identity["Account"]
    bucket = args.bucket or f"iu-ai-engineer-tracking-{account}"
    role_arn = f"arn:aws:iam::{account}:role/{args.role_name}"
    s3 = boto_session.client("s3")
    tags = {TOOL_TAG_KEY: TOOL_TAG_VALUE, PROJECT_TAG_KEY: args.project}

    def image_for(instance_type: str) -> str:
        return image_uris.retrieve(
            "pytorch",
            region=args.region,
            version=args.pytorch_version,
            py_version=args.py_version,
            instance_type=instance_type,
            image_scope="training",
        )

    # --- Origem do modelo ---------------------------------------------------
    model_plan: dict = {"model_id": args.model_id}
    model_s3_uri = args.model_s3_uri
    cache_prefix = None
    if model_s3_uri:
        model_plan.update(source="s3", uri=model_s3_uri)
    elif args.model_source == "cache":
        commit = cache.resolve_commit(args.model_id, args.model_revision)
        cache_prefix = cache.cache_prefix(args.model_id, commit)
        hit = cache.read_manifest(s3, bucket, cache_prefix)
        model_s3_uri = cache.s3_uri(bucket, cache_prefix)
        model_plan.update(
            source="cache",
            revision=args.model_revision,
            commit=commit,
            uri=model_s3_uri,
            cache="hit" if hit else "miss (vai rodar o job de cache antes do treino)",
        )
        if not hit:
            model_plan["cache_job_instance"] = args.cache_instance_type
    else:
        model_plan.update(source="hub", revision=args.model_revision)

    config = {
        "identity": identity["Arn"],
        "bucket": bucket,
        "role": role_arn,
        "image": image_for(args.instance_type),
        "instance_type": args.instance_type,
        "spot": args.spot,
        "max_steps": args.max_steps,
        "max_run_seconds": args.max_run_seconds,
        "model": model_plan,
        "tags": tags,
    }
    print(json.dumps(config, indent=2, ensure_ascii=False))
    if args.dry_run:
        print("--dry-run: nada foi submetido.")
        return

    # Bucket default do SDK = bucket do projeto, para não criar o sagemaker-<região>-<conta>.
    session = Session(
        boto_session=boto_session, default_bucket=bucket, default_bucket_prefix="sagemaker"
    )
    tag_list = [Tag(key=k, value=v) for k, v in tags.items()]

    # --- Job de cache (só em cache miss) -------------------------------------
    if cache_prefix and model_plan["cache"] != "hit":
        commit = model_plan["commit"]
        files = cache.list_repo_files(args.model_id, commit)
        patterns = cache.select_allow_patterns(files)
        print(f"\nCache miss: rodando o job de cache em {args.cache_instance_type}...")
        started = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            build_cache_source_dir(Path(tmp))
            cache_trainer = ModelTrainer(
                sagemaker_session=session,
                role=role_arn,
                base_job_name="iu-model-cache",
                training_image=image_for(args.cache_instance_type),
                source_code=SourceCode(
                    source_dir=tmp, entry_script="fill_job.py", requirements="requirements.txt"
                ),
                compute=Compute(
                    instance_type=args.cache_instance_type,
                    instance_count=1,
                    volume_size_in_gb=50,  # TODO: dimensionar pelo tamanho do modelo
                ),
                stopping_condition=StoppingCondition(
                    max_runtime_in_seconds=args.cache_max_run_seconds
                ),
                environment={
                    "IU_MODEL_ID": args.model_id,
                    "IU_MODEL_COMMIT": commit,
                    "IU_CACHE_BUCKET": bucket,
                    "IU_CACHE_PREFIX": cache_prefix,
                    "IU_ALLOW_PATTERNS": json.dumps(patterns),
                    "HF_HUB_DISABLE_TELEMETRY": "1",
                },
                tags=tag_list,
            )
            cache_trainer.train(wait=True, logs=False)
        if not cache.read_manifest(s3, bucket, cache_prefix):
            job = cache_trainer._latest_training_job.training_job_name
            raise SystemExit(f"O job de cache {job} terminou sem gravar o _COMPLETE.")
        print(f"Modelo cacheado em {model_s3_uri} ({time.time() - started:.0f} s)")

    # --- Treino ----------------------------------------------------------------
    s3.put_object(Bucket=bucket, Key=DATASET_KEY, Body=build_dataset().encode("utf-8"))
    print(f"Dataset enviado para s3://{bucket}/{DATASET_KEY}")

    stopping = StoppingCondition(max_runtime_in_seconds=args.max_run_seconds)
    checkpoint = None
    if args.spot:
        stopping = StoppingCondition(
            max_runtime_in_seconds=args.max_run_seconds,
            max_wait_time_in_seconds=args.max_run_seconds * 2,
        )
        checkpoint = CheckpointConfig(s3_uri=f"s3://{bucket}/sagemaker/checkpoints/{args.project}/")

    inputs = [InputData(channel_name="train", data_source=f"s3://{bucket}/{DATASET_KEY}")]
    if model_s3_uri:
        # TODO(F1): modo FastFile para modelos grandes, em vez de copiar tudo antes do treino.
        inputs.append(InputData(channel_name="model", data_source=model_s3_uri))

    with tempfile.TemporaryDirectory() as tmp:
        build_source_dir(Path(tmp))
        trainer = ModelTrainer(
            sagemaker_session=session,
            role=role_arn,
            base_job_name="iu-spike-f0",
            training_image=config["image"],
            source_code=SourceCode(
                source_dir=tmp, entry_script="train.py", requirements="requirements.txt"
            ),
            compute=Compute(
                instance_type=args.instance_type,
                instance_count=1,
                volume_size_in_gb=50,
                enable_managed_spot_training=args.spot,
            ),
            stopping_condition=stopping,
            checkpoint_config=checkpoint,
            environment={
                "IU_AI_ENGINEER_TRACKING_BUCKET": bucket,
                "SPIKE_MODEL_ID": args.model_id,
                "SPIKE_MAX_STEPS": str(args.max_steps),
                "HF_HUB_DISABLE_TELEMETRY": "1",
            },
            tags=tag_list,
        )
        trainer.train(input_data_config=inputs, wait=False, logs=False)

    job_name = trainer._latest_training_job.training_job_name
    print(f"\nJob submetido: {job_name}")
    print("Acompanhe com:")
    print(
        f"  uv run python spikes/f0_lora_tracking/poll.py {job_name} "
        f"--profile {args.profile} --bucket {bucket}"
    )


if __name__ == "__main__":
    main()
