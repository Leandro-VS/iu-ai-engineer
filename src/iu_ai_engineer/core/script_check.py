"""Checagem leve do script de treino (o `train.py` do usuário) antes do submit (F6).

O script pode ser customizado à vontade (o template marca as zonas ✏️ ⚠️ 🚫), mas algumas coisas
fazem o training job e as ferramentas funcionarem. A checagem procura essas peças no texto do
`entry_point` e vira aviso no plano; não bloqueia, porque um script próprio pode fazer o mesmo de
outro jeito (o aviso diz o que acontece se faltar).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Rule:
    code: str
    needles: tuple[str, ...]  # basta um aparecer no script
    message: str


RULES: tuple[Rule, ...] = (
    Rule(
        "model-dir",
        ("SM_MODEL_DIR", "/opt/ml/model"),
        "não parece salvar o resultado em SM_MODEL_DIR (/opt/ml/model): só o que estiver nessa "
        "pasta vira o model.tar.gz no S3 no fim do job",
    ),
    Rule(
        "tracking",
        ("iu_tracking",),
        "não usa o tracking do iu-ai-engineer (iu_tracking): o status e o studio vão mostrar só "
        "o estado do SageMaker, sem métricas, passos nem erros explicados",
    ),
    Rule(
        "hyperparameters",
        ("SM_HPS", "SM_HP_", "argparse", "sys.argv"),
        "não lê os hiperparâmetros do job.yaml (SM_HPS): mudar o job.yaml não muda o treino, e o "
        "plano e o dimensionamento podem não bater com o que roda",
    ),
    Rule(
        "data-channels",
        ("SM_CHANNEL_", "/opt/ml/input/data"),
        "não lê os dados dos canais do SageMaker (SM_CHANNEL_TRAIN): o dataset do job.yaml não "
        "chega ao script",
    ),
)
CHECKPOINT_RULE = Rule(
    "checkpoints",
    ("IU_CHECKPOINT_DIR", "/opt/ml/checkpoints"),
    "checkpoints estão ligados no job.yaml, mas o script não usa IU_CHECKPOINT_DIR: nada é salvo "
    "para retomar (um job spot interrompido recomeça do zero)",
)


def check_script(job_dir: Path | None, spec: Any) -> dict[str, Any] | None:
    """Resultado da checagem (None se não der para ler o script)."""
    if job_dir is None:
        return None
    path = (Path(job_dir) / spec.source_dir / spec.entry_point).resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    rules = list(RULES)
    if spec.checkpoints.enabled:
        rules.append(CHECKPOINT_RULE)
    missing = [r for r in rules if not any(n in text for n in r.needles)]
    return {
        "entry_point": spec.entry_point,
        "custom": spec.task == "custom",
        "from_template": "COMO LER ESTE ARQUIVO" in text,
        "missing": [r.code for r in missing],
        "warnings": [f"O {spec.entry_point} {r.message}." for r in missing],
    }
