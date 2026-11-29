"""Acompanha um job lendo os chunks de métricas no S3 (como o studio fará na F3).

Uso:
    uv run python spikes/f0_lora_tracking/poll.py <job-name> --profile iu-ds --bucket <bucket>

Lê só os chunks novos (ListObjectsV2 + StartAfter) enquanto o job roda. No fim, espera o job
chegar a um estado final e mostra: quebra do tempo (infraestrutura × treino), tempo faturado e
custo estimado. Funciona também para o job de cache (que não grava métricas).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime

import boto3
from botocore.exceptions import ClientError

from iu_ai_engineer.aws.job_timing import breakdown, format_seconds
from iu_ai_engineer.aws.pricing import estimate_cost, training_price

TERMINAL = {"Completed", "Failed", "Stopped"}
SHOWN = ("loss", "learning_rate", "grad_norm")


def read_json(s3, bucket: str, key: str) -> dict | None:
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
            return None
        raise


def format_line(line: dict) -> str:
    metrics = line["metrics"]
    keys = [k for k in SHOWN if k in metrics] or sorted(metrics)  # ex.: log final do Trainer
    shown = "  ".join(f"{k}={metrics[k]:.4g}" for k in keys)
    epoch = line.get("epoch")
    epoch_txt = f"epoch {epoch:.2f}" if epoch is not None else ""
    return f"  step {line['step']:>4}  {epoch_txt}  {shown}"


def wait_terminal(sm, job_name: str, timeout: float, interval: float) -> dict:
    deadline = time.time() + timeout
    while True:
        job = sm.describe_training_job(TrainingJobName=job_name)
        if job["TrainingJobStatus"] in TERMINAL or time.time() > deadline:
            return job
        time.sleep(interval)


def print_report(job: dict, timings: dict | None, cost: dict) -> None:
    report = breakdown(job, timings)
    print("\n=== Tempo ===")
    print(f"  {'Total do job (criação → fim)':<52} {format_seconds(report['total_seconds']):>10}")
    for i, seg in enumerate(report["segments"], 1):
        mark = "  <- treino" if seg["key"] == "train" else ""
        print(f"    {i}. {seg['label']:<47} {format_seconds(seg['seconds']):>10}{mark}")
    print(f"  {'Faturado pela AWS':<52} {format_seconds(report['billable_seconds']):>10}")
    if report["train_seconds"] and report["total_seconds"]:
        share = 100 * report["train_seconds"] / report["total_seconds"]
        print(f"  Treino de fato: {share:.0f}% do tempo total do job")

    print("\n=== Custo estimado ===")
    price = cost["price"]
    if cost["usd"] is None:
        print(f"  Indisponível (preço: {price['source']}, faturado: {cost['billable_seconds']})")
    else:
        print(
            f"  {price['instance_type']}: US$ {price['usd_per_hour']:.4f}/h × "
            f"{cost['billable_seconds']} s × {cost['instance_count']} instância(s) = "
            f"US$ {cost['usd']:.4f}"
        )
        print(f"  Origem do preço: {price['source']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job_name")
    p.add_argument("--profile", default="iu-ds")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--bucket", required=True)
    p.add_argument("--interval", type=float, default=10.0)
    p.add_argument("--final-timeout", type=float, default=900, help="Espera máx. após o _DONE (s)")
    args = p.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3, sm = session.client("s3"), session.client("sagemaker")
    base = f"runs/{args.job_name}"
    cursor = f"{base}/metrics/"
    last_status = None

    while True:
        job = sm.describe_training_job(TrainingJobName=args.job_name)
        status = f"{job['TrainingJobStatus']} / {job['SecondaryStatus']}"
        if status != last_status:
            print(f"[{datetime.now(UTC):%H:%M:%S}] Job: {status}")
            last_status = status

        resp = s3.list_objects_v2(Bucket=args.bucket, Prefix=f"{base}/metrics/", StartAfter=cursor)
        for obj in resp.get("Contents", []):
            body = s3.get_object(Bucket=args.bucket, Key=obj["Key"])["Body"].read().decode()
            for raw in body.splitlines():
                print(format_line(json.loads(raw)))
            cursor = obj["Key"]

        done = read_json(s3, args.bucket, f"{base}/_DONE")
        if done or job["TrainingJobStatus"] in TERMINAL:
            break
        time.sleep(args.interval)

    if job["TrainingJobStatus"] not in TERMINAL:
        print("\nScript terminou; aguardando o SageMaker enviar o modelo e encerrar o job...")
        job = wait_terminal(sm, args.job_name, args.final_timeout, args.interval)

    env = read_json(s3, args.bucket, f"{base}/environment.json")
    summary = read_json(s3, args.bucket, f"{base}/eval/summary.json")
    if done:
        print("\n_DONE:", json.dumps(done, ensure_ascii=False))
    if env:
        print("Ambiente:", json.dumps(env, ensure_ascii=False, indent=2))
    if summary:
        printable = {k: v for k, v in summary.items() if k != "timings"}
        print("Resumo:", json.dumps(printable, ensure_ascii=False, indent=2))
    print(f"\nStatus final: {job['TrainingJobStatus']}")
    if job["TrainingJobStatus"] == "Failed":
        print("Falha:", job.get("FailureReason"))

    resources = job["ResourceConfig"]
    price = training_price(session, resources["InstanceType"], args.region)
    cost = estimate_cost(price, job.get("BillableTimeInSeconds"), resources["InstanceCount"])
    print_report(job, (summary or {}).get("timings"), cost)


if __name__ == "__main__":
    main()
