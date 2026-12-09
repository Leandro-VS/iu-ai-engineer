"""Defaults e constantes decididos no design (docs/design.md)."""

from __future__ import annotations

from dataclasses import dataclass

from iu_ai_engineer import __version__

# Tags obrigatórias em todo recurso criado pela ferramenta:
# iu-ai-engineer=<versão do pacote que criou o recurso> e project=<nome do projeto>.
TOOL_TAG_KEY = "iu-ai-engineer"
TOOL_TAG_VALUE = __version__
PROJECT_TAG_KEY = "project"

# Prefixos no bucket único do projeto (ver docs/design.md).
RUNS_PREFIX = "runs"  # tracking dos jobs
DATASETS_PREFIX = "datasets"
MODELS_PREFIX = "models"  # cache central de modelos; só a execution role escreve aqui
SAGEMAKER_PREFIX = "sagemaker"  # código e saídas enviados pelo SDK

# Job de cache de modelos: training job em CPU que baixa do Hub e grava em models/.
CACHE_JOB_INSTANCE_TYPE = "ml.m5.xlarge"
CACHE_JOB_MAX_RUN_SECONDS = 3600

# Modelos acima disso entram no job em FastFile (streaming) em vez de File (cópia antes do treino).
FASTFILE_THRESHOLD_BYTES = 10 * 1024**3

# Execution role do training job quando o job.yaml não define `execution_role`.
# TODO(validar): usar a role do permission set (AWSReservedSSO) como default, se ela puder
# ser passada ao SageMaker; teste adiado na F0.
EXECUTION_ROLE_ENV = "IU_AI_ENGINEER_EXECUTION_ROLE"

# Framework default para resolver a imagem DLC quando o job.yaml não traz image_uri.
DEFAULT_FRAMEWORK = "pytorch"
DEFAULT_FRAMEWORK_VERSION = "2.10.0"  # com patches da AWS até 2027-01-21
DEFAULT_PY_VERSION = "py313"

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


# Endpoint de teste (F4): container LMI (djl-inference, vLLM) e tamanho máximo de contexto.
# TODO(validar): confirmar a versão no primeiro deploy real com adapter (>= 0.31.0 é o mínimo
# para inference component adapters; versões novas trazem vLLM mais recente).
DEPLOY_LMI_VERSION = "0.33.0"
DEPLOY_MAX_MODEL_LEN = 4096

JOB_LIMIT_DEFAULTS = JobLimitDefaults()
ENDPOINT_TTL = EndpointTTL()
