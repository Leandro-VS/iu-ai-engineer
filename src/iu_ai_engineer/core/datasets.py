"""Datasets locais: o `job.yaml` pode apontar para um arquivo na máquina do usuário.

O submit envia o arquivo para `s3://<bucket>/datasets/<projeto>/<hash>/<arquivo>`. A chave leva o
hash do conteúdo: o mesmo arquivo nunca sobe duas vezes, um arquivo alterado vira outra chave
(nada é sobrescrito) e o hash entra no plano, então cada run aponta para o dado exato que usou.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

from iu_ai_engineer.core.config import DATASETS_PREFIX

SCHEMES = ("s3://", "http://", "https://", "gs://", "file://")
# Acima disto o agente não envia pelo submit (o upload sai da máquina do usuário e pode passar do
# tempo máximo de um comando no harness): o usuário roda `datasets upload` no terminal.
AGENT_UPLOAD_LIMIT_BYTES = 1024**3
HASH_CHARS = 16
SAMPLE_BYTES = 2 * 1024**2  # amostra para o dimensionamento (o mesmo tamanho lido do S3)


def is_local(uri: str | None) -> bool:
    return bool(uri) and not uri.startswith(SCHEMES)


def resolve(uri: str, job_dir: Path | None) -> Path:
    path = Path(uri).expanduser()
    if not path.is_absolute() and job_dir is not None:
        path = job_dir / path
    return path.resolve()


def sha256_of(path: Path, chunk: int = 8 * 1024**2) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def s3_key(project: str, sha256: str, filename: str) -> str:
    return f"{DATASETS_PREFIX}/{project}/{sha256[:HASH_CHARS]}/{filename}"


@dataclass
class LocalDataset:
    field: str  # train_data ou validation_data
    path: str  # caminho como está no job.yaml
    local_path: str  # caminho absoluto resolvido
    bytes: int
    sha256: str
    s3_uri: str | None  # destino no bucket (None sem bucket)
    uploaded: bool = False  # já existe no bucket: o submit não envia de novo

    def to_dict(self) -> dict:
        return asdict(self)


def describe(
    field: str, uri: str, job_dir: Path | None, project: str, bucket: str | None
) -> LocalDataset | str:
    """Dados do arquivo local, ou a mensagem do problema (não existe, é pasta, vazio)."""
    path = resolve(uri, job_dir)
    if not path.exists():
        return f"arquivo local não encontrado: {path}"
    if path.is_dir():
        return "é uma pasta: aponte para o arquivo .jsonl"
    size = path.stat().st_size
    if size == 0:
        return "arquivo vazio"
    sha = sha256_of(path)
    uri_s3 = f"s3://{bucket}/{s3_key(project, sha, path.name)}" if bucket else None
    return LocalDataset(field, uri, str(path), size, sha, uri_s3)


def upload(
    item: dict,
    s3: object,
    progress: object = None,
) -> bool:
    """Envia o arquivo para o destino do plano; False se ele já estava lá (nada a fazer).

    `progress(enviados, total)` em bytes. O hash vai nos metadados do objeto.
    """
    bucket, _, key = item["s3_uri"].removeprefix("s3://").partition("/")
    try:
        s3.head_object(Bucket=bucket, Key=key)  # type: ignore[attr-defined]
        return False
    except Exception as exc:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        if code not in ("404", "NoSuchKey", "NotFound"):
            raise
    sent = [0]

    def callback(chunk: int) -> None:
        sent[0] += chunk
        if progress:
            progress(sent[0], item["bytes"])  # type: ignore[operator]

    s3.upload_file(  # type: ignore[attr-defined]
        item["local_path"],
        bucket,
        key,
        ExtraArgs={"Metadata": {"sha256": item["sha256"]}},
        Callback=callback,
    )
    return True


def sample(path: Path, limit: int) -> tuple[str, int, int]:
    """Primeiros `limit` bytes do arquivo local e o tamanho total (mesmo formato do S3)."""
    total = path.stat().st_size
    with path.open("rb") as fh:
        data = fh.read(limit)
    return data.decode("utf-8", errors="ignore"), len(data), total
