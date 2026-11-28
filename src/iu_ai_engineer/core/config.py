"""Defaults e constantes decididos no design (docs/design.md)."""

from __future__ import annotations

from dataclasses import dataclass

# Tags obrigatórias em todo recurso criado pela ferramenta.
TOOL_TAG_KEY = "iu-ai-engineer"
TOOL_TAG_VALUE = "true"
PROJECT_TAG_KEY = "project"

# Prefixo dos runs no bucket de tracking (ver contrato em docs/design.md).
RUNS_PREFIX = "runs"

# TODO(adiado): nome do bucket default de tracking. Por enquanto o usuário
# informa o bucket com --bucket, no job.yaml ou em IU_AI_ENGINEER_TRACKING_BUCKET.
DEFAULT_TRACKING_BUCKET: str | None = None

# TODO(adiado): retenção dos runs no bucket de tracking (lifecycle do S3).

# Limite do próprio SageMaker para MaxRuntimeInSeconds: 28 dias.
SAGEMAKER_MAX_RUN_SECONDS = 28 * 24 * 3600


@dataclass(frozen=True)
class JobLimitDefaults:
    """Limites default de cada run.

    São só ponto de partida: aparecem na confirmação do submit, e o usuário
    pode aprovar ou editar antes de cada run.
    TODO(validar): calibrar os valores depois dos primeiros jobs reais.
    """

    max_run_seconds: int = 4 * 3600
    max_cost_usd: float = 50.0
    use_spot: bool = True


@dataclass(frozen=True)
class EndpointTTL:
    """TTL dos endpoints de teste: 1 h sem invocações ou 8 h de vida, o que vier primeiro."""

    idle_seconds: int = 3600
    max_seconds: int = 8 * 3600


JOB_LIMIT_DEFAULTS = JobLimitDefaults()
ENDPOINT_TTL = EndpointTTL()
