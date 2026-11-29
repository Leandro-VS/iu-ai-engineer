"""Job de cache: baixa um modelo do Hugging Face Hub e grava no cache central do S3.

Roda num training job em CPU. Só depende de boto3 e huggingface_hub, porque é copiado
sozinho para o source_dir do job. Configuração por variáveis de ambiente:

    IU_MODEL_ID          org/nome do modelo no Hub
    IU_MODEL_COMMIT      commit (sha) já resolvido pelo laptop
    IU_CACHE_BUCKET      bucket do projeto
    IU_CACHE_PREFIX      models/huggingface/<org>/<modelo>/<commit>
    IU_ALLOW_PATTERNS    lista JSON de padrões de arquivo a baixar
    HF_TOKEN             opcional, para modelos gated
                         TODO(adiado): ler do Secrets Manager em vez de variável de ambiente

O `_COMPLETE` (com o manifesto) é gravado por último: sem ele, o prefixo é cache miss.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from huggingface_hub import snapshot_download

# Fica no volume de ML (/opt/ml), fora de /opt/ml/model e /opt/ml/output,
# para o SageMaker não reenviar os arquivos como saída do job.
DOWNLOAD_DIR = Path("/opt/ml/iu-model-download")
COMPLETE_MARKER = "_COMPLETE"


def main() -> None:
    model_id = os.environ["IU_MODEL_ID"]
    commit = os.environ["IU_MODEL_COMMIT"]
    bucket = os.environ["IU_CACHE_BUCKET"]
    prefix = os.environ["IU_CACHE_PREFIX"].rstrip("/")
    patterns = json.loads(os.environ["IU_ALLOW_PATTERNS"])

    started = time.time()
    print(f"Baixando {model_id}@{commit} com padrões {patterns}")
    local = Path(
        snapshot_download(
            repo_id=model_id,
            revision=commit,
            allow_patterns=patterns,
            local_dir=DOWNLOAD_DIR,
            token=os.environ.get("HF_TOKEN"),
        )
    )
    download_seconds = round(time.time() - started, 1)

    s3 = boto3.client("s3")
    transfer = TransferConfig(multipart_threshold=64 * 1024**2, max_concurrency=16)
    files = []
    for path in sorted(p for p in local.rglob("*") if p.is_file()):
        rel = path.relative_to(local).as_posix()
        if rel.startswith(".cache/"):  # metadados do huggingface_hub
            continue
        s3.upload_file(str(path), bucket, f"{prefix}/{rel}", Config=transfer)
        files.append({"name": rel, "bytes": path.stat().st_size})
        print(f"  enviado {rel} ({path.stat().st_size / 1024**2:.1f} MiB)")

    manifest = {
        "source": "huggingface",
        "model_id": model_id,
        "commit": commit,
        "allow_patterns": patterns,
        "files": files,
        "total_bytes": sum(f["bytes"] for f in files),
        "download_seconds": download_seconds,
        "total_seconds": round(time.time() - started, 1),
        "cached_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
        "training_job": os.environ.get("TRAINING_JOB_NAME"),
    }
    s3.put_object(
        Bucket=bucket,
        Key=f"{prefix}/{COMPLETE_MARKER}",
        Body=json.dumps(manifest, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    print(f"Cache completo: s3://{bucket}/{prefix}/ ({manifest['total_bytes'] / 1024**3:.2f} GiB)")


if __name__ == "__main__":
    main()
