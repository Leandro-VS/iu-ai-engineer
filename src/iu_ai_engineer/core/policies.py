"""Políticas aplicadas em todo submit e deploy, venha do agente, do CLI ou do studio.

As skills orientam o agente, mas a barreira de verdade fica aqui e no IAM.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

from iu_ai_engineer.core.config import DEFAULT_TRACKING_BUCKET
from iu_ai_engineer.core.job_spec import JobSpec


@dataclass(frozen=True)
class Violation:
    rule: str
    message: str
    fix: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def resolve_tracking_bucket(spec: JobSpec, cli_bucket: str | None = None) -> str | None:
    """Ordem: flag --bucket, job.yaml, variável de ambiente, default do projeto."""
    return (
        cli_bucket
        or spec.tracking_bucket
        or os.environ.get("IU_AI_ENGINEER_TRACKING_BUCKET")
        or DEFAULT_TRACKING_BUCKET
    )


def validate_job(spec: JobSpec, *, cli_bucket: str | None = None) -> list[Violation]:
    violations: list[Violation] = []

    if spec.instance_count != 1:
        violations.append(
            Violation(
                rule="single-instance-v1",
                message="O treino roda em uma instância (várias GPUs na mesma instância são "
                "suportadas; várias instâncias ainda não).",
                fix="Use instance_count: 1 e, se precisar de mais GPUs, uma instância maior "
                "(ex.: ml.g5.12xlarge com 4 GPUs).",
            )
        )

    if resolve_tracking_bucket(spec, cli_bucket) is None:
        violations.append(
            Violation(
                rule="tracking-bucket-required",
                message="Nenhum bucket de tracking definido.",
                fix="Informe --bucket, tracking_bucket no job.yaml "
                "ou IU_AI_ENGINEER_TRACKING_BUCKET.",
            )
        )

    if spec.limits.use_spot and spec.limits.max_run_seconds < 600:
        violations.append(
            Violation(
                rule="spot-min-runtime",
                message="Spot com duração máxima muito curta tende a ser interrompido.",
                fix="Aumente max_run_seconds ou desative use_spot.",
            )
        )

    # TODO(F1): só aceitar image_uri que esteja no catálogo gerado (catalogs/image_catalog.json).
    # TODO(F1): checar se a instância existe na região default e se há quota livre
    #           (Service Quotas), já que as instâncias permitidas são as disponíveis na conta.
    return violations
