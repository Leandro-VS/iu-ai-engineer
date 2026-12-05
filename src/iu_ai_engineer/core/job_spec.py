"""Schema do job.yaml, a fonte de verdade de cada job no repo do cientista."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from iu_ai_engineer.core.config import (
    DEFAULT_FRAMEWORK,
    DEFAULT_FRAMEWORK_VERSION,
    DEFAULT_PY_VERSION,
    JOB_LIMIT_DEFAULTS,
    PROJECT_TAG_KEY,
    SAGEMAKER_MAX_RUN_SECONDS,
    TOOL_TAG_KEY,
    TOOL_TAG_VALUE,
)

# Tarefas da v1. TODO(pós-v1): "dpo" e "full-ft".
Task = Literal["sft-lora", "sft-qlora"]

JOB_NAME_PATTERN = r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$"


class Limits(BaseModel):
    """Limites da run. Os defaults vêm de core.config e podem ser editados pelo usuário."""

    model_config = ConfigDict(extra="forbid")

    max_run_seconds: int = Field(
        default=JOB_LIMIT_DEFAULTS.max_run_seconds, gt=0, le=SAGEMAKER_MAX_RUN_SECONDS
    )
    max_cost_usd: float = Field(default=JOB_LIMIT_DEFAULTS.max_cost_usd, gt=0)
    use_spot: bool = JOB_LIMIT_DEFAULTS.use_spot


class Checkpoints(BaseModel):
    """Checkpoints do treino no S3. Desligados por padrão; o agente recomenda quando ligar."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    save_steps: int = Field(default=200, gt=0, description="Salva a cada N passos")
    keep_last: int = Field(default=2, ge=1, description="Quantos checkpoints manter")


class WarmPool(BaseModel):
    """Warm pool: mantém a máquina ligada após o job para o próximo job compatível reaproveitar.

    Desligado por padrão (0). A AWS cobra a instância e o disco durante o tempo de espera e não
    suporta warm pool com spot.
    """

    model_config = ConfigDict(extra="forbid")

    keep_alive_minutes: int = Field(default=0, ge=0, le=60, description="0 = desligado")

    @property
    def enabled(self) -> bool:
        return self.keep_alive_minutes > 0


class Framework(BaseModel):
    """Framework da DLC; usado para resolver a imagem quando image_uri não é informado."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["pytorch"] = DEFAULT_FRAMEWORK
    version: str = DEFAULT_FRAMEWORK_VERSION
    py_version: str = DEFAULT_PY_VERSION


class JobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=JOB_NAME_PATTERN, description="Nome do training job")
    project: str = Field(min_length=1, description="Nome do projeto, vira tag obrigatória")
    task: Task
    base_model: str = Field(
        min_length=1,
        description="ID do modelo no Hugging Face Hub (org/nome) ou URI s3:// de um modelo",
    )
    base_model_revision: str = Field(
        default="main", description="Branch, tag ou commit do Hub; ignorado para s3://"
    )
    use_model_cache: bool = Field(
        default=True, description="Para modelos do Hub, usar o cache central em models/"
    )
    train_data: str = Field(
        description="Dataset de treino: URI s3:// ou arquivo local (o submit envia para o bucket)"
    )
    validation_data: str | None = None
    instance_type: str
    instance_count: int = Field(default=1, ge=1)
    framework: Framework = Field(default_factory=Framework)
    image_uri: str | None = Field(
        default=None, description="URI da DLC; se vazio, é resolvido a partir de `framework`"
    )
    execution_role: str | None = Field(
        default=None, description="ARN da execution role do SageMaker"
    )
    source_dir: str = Field(default=".", description="Pasta do código, relativa ao job.yaml")
    entry_point: str = Field(default="train.py", description="Script de treino em source_dir")
    tracking_bucket: str | None = None
    hyperparameters: dict[str, str | int | float | bool] = Field(default_factory=dict)
    limits: Limits = Field(default_factory=Limits)
    checkpoints: Checkpoints = Field(default_factory=Checkpoints)
    warm_pool: WarmPool = Field(default_factory=WarmPool)

    @field_validator("train_data", "validation_data")
    @classmethod
    def _s3_or_local(cls, value: str | None) -> str | None:
        if value is None or value.startswith("s3://"):
            return value
        if "://" in value:
            raise ValueError("use uma URI s3:// ou o caminho de um arquivo local")
        if not value.strip():
            raise ValueError("caminho vazio")
        return value

    @field_validator("base_model")
    @classmethod
    def _hub_id_or_s3(cls, value: str) -> str:
        if value.startswith("s3://"):
            return value
        from iu_ai_engineer.models.cache import validate_model_id

        return validate_model_id(value)

    @property
    def model_from_s3(self) -> bool:
        return self.base_model.startswith("s3://")

    @field_validator("execution_role")
    @classmethod
    def _must_be_role_arn(cls, value: str | None) -> str | None:
        if value is not None and not (value.startswith("arn:aws") and ":role/" in value):
            raise ValueError("precisa ser o ARN de uma role (arn:aws:iam::<conta>:role/<nome>)")
        return value

    @field_validator("instance_type")
    @classmethod
    def _must_be_sagemaker_instance(cls, value: str) -> str:
        if not value.startswith("ml."):
            raise ValueError("instância do SageMaker começa com 'ml.' (ex.: ml.g5.2xlarge)")
        return value

    def tags(self) -> dict[str, str]:
        """Tags obrigatórias aplicadas em todo recurso criado para este job."""
        return {TOOL_TAG_KEY: TOOL_TAG_VALUE, PROJECT_TAG_KEY: self.project}


def load_job_spec(path: str | Path) -> JobSpec:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return JobSpec.model_validate(data)
