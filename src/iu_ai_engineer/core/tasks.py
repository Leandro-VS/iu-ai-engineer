"""Técnicas de treino suportadas e o que muda entre elas (F6).

Uma tarefa do `job.yaml` é `<técnica>-<adapter>` (ex.: `dpo-qlora`), `custom` (script próprio de
LLM) ou uma família de ML clássico (F8): `xgboost`, `sklearn` ou `lightgbm`.

- Técnica: o que o treino otimiza e o formato do dataset (`sft`, `dpo`, `orpo`, `kto`, `cpt`).
- Adapter: `lora` (pesos do modelo base em 16 bits), `qlora` (pesos em 4 bits, bitsandbytes) ou
  `full` (full fine-tuning, F7: todos os pesos são treinados; com várias GPUs, FSDP divide pesos,
  gradientes e otimizador entre elas).
- `custom`: o `train.py` é do usuário. A ferramenta cuida do plano, do custo, da submissão e do
  acompanhamento, mas não confere o formato do dataset e só aproxima a memória (como se fosse SFT).

Os fatores de memória e de computação são em relação ao SFT com o mesmo batch e sequência:
- DPO: duas sequências por exemplo (resposta escolhida e rejeitada) e o modelo de referência
  (com LoRA, é o próprio base com o adapter desligado: sem pesos extras), que só faz forward.
- ORPO: duas sequências, sem modelo de referência.
- KTO: uma sequência por exemplo, mais o forward do modelo de referência.
- CPT (pré-treino continuado): texto puro, como o SFT sem chat template.
"""

from __future__ import annotations

from dataclasses import dataclass

from iu_ai_engineer.core.config import SKLEARN_VERSION, XGBOOST_VERSION


@dataclass(frozen=True)
class Technique:
    name: str
    label: str
    fields: tuple[str, ...]  # campos obrigatórios de cada linha do JSONL
    alt_fields: tuple[str, ...] = ()  # formato alternativo aceito (ex.: messages no SFT)
    activation_factor: float = 1.0
    compute_factor: float = 1.0
    sequences_per_example: int = 1
    uses_chat_template: bool = True
    needs_trl: bool = False
    needs_reference: bool = False  # DPO e KTO: no full FT, o modelo de referência é uma cópia


TECHNIQUES: dict[str, Technique] = {
    "sft": Technique(
        "sft",
        "SFT (ajuste supervisionado: pergunta → resposta)",
        ("prompt", "completion"),
        alt_fields=("messages",),
    ),
    "dpo": Technique(
        "dpo",
        "DPO (preferência: resposta escolhida × rejeitada)",
        ("prompt", "chosen", "rejected"),
        activation_factor=2.0,
        compute_factor=3.0,
        sequences_per_example=2,
        needs_trl=True,
        needs_reference=True,
    ),
    "orpo": Technique(
        "orpo",
        "ORPO (preferência sem modelo de referência)",
        ("prompt", "chosen", "rejected"),
        activation_factor=2.0,
        compute_factor=2.0,
        sequences_per_example=2,
        needs_trl=True,
    ),
    "kto": Technique(
        "kto",
        "KTO (preferência com rótulo bom/ruim por resposta)",
        ("prompt", "completion", "label"),
        compute_factor=1.5,
        needs_trl=True,
        needs_reference=True,
    ),
    "cpt": Technique(
        "cpt",
        "Pré-treino continuado (texto puro do domínio)",
        ("text",),
        uses_chat_template=False,
    ),
}
ADAPTERS = ("lora", "qlora", "full")
CUSTOM = "custom"
# ML clássico (F8): família → (framework do container, versão, py_version). O LightGBM usa o
# container do scikit-learn e instala o lightgbm pelo requirements.
TABULAR: dict[str, tuple[str, str, str]] = {
    "xgboost": ("xgboost", XGBOOST_VERSION, "py3"),
    "sklearn": ("sklearn", SKLEARN_VERSION, "py3"),
    "lightgbm": ("sklearn", SKLEARN_VERSION, "py3"),
}
TASKS: tuple[str, ...] = (
    tuple(f"{t}-{a}" for t in TECHNIQUES for a in ADAPTERS) + (CUSTOM,) + tuple(TABULAR)
)


def split(task: str) -> tuple[str, str | None]:
    """'dpo-qlora' → ('dpo', 'qlora'); 'custom' e 'xgboost' → (tarefa, None)."""
    if task == CUSTOM or task in TABULAR:
        return task, None
    technique, _, adapter = task.rpartition("-")
    return technique, adapter


def technique(task: str) -> Technique:
    """Técnica da tarefa. Script próprio usa o SFT como aproximação (memória e tempo)."""
    name, _ = split(task)
    return TECHNIQUES.get(name, TECHNIQUES["sft"])


def is_qlora(task: str) -> bool:
    return split(task)[1] == "qlora"


def is_full(task: str) -> bool:
    """Full fine-tuning: todos os pesos treinados; o resultado é o modelo inteiro."""
    return split(task)[1] == "full"


def is_tabular(task: str) -> bool:
    """ML clássico (XGBoost, scikit-learn, LightGBM): dados tabulares, sem modelo base."""
    return task in TABULAR


def is_llm(task: str) -> bool:
    return not is_tabular(task)


def template_for(task: str) -> str:
    """Template do `init` para a tarefa."""
    return "tabular" if is_tabular(task) else "lora-sft"


def default_framework(task: str) -> tuple[str, str, str] | None:
    """(framework, versão, py_version) da imagem nativa de ML clássico; None para LLM."""
    return TABULAR.get(task)


def is_custom(task: str) -> bool:
    return task == CUSTOM


def with_adapter(task: str, adapter: str) -> str:
    """A mesma técnica com outro adapter (ex.: sugerir QLoRA quando o LoRA não cabe)."""
    name, current = split(task)
    return task if current is None else f"{name}-{adapter}"


def dataset_format(task: str) -> str:
    """Texto curto com os campos esperados, para mensagens e para a skill."""
    if is_custom(task):
        return "definido pelo seu train.py"
    if is_tabular(task):
        return "CSV ou Parquet com cabeçalho e a coluna alvo (tabular.target)"
    tech = technique(task)
    main = ", ".join(tech.fields)
    if tech.alt_fields:
        return f"{main} (ou {', '.join(tech.alt_fields)})"
    return main
