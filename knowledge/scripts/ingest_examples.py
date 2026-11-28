"""Extrai a matriz de receitas do amazon-sagemaker-examples (só exemplos SDK v3).

Plano (TODO(F2)):
1. Ler o snapshot em knowledge/sources/amazon-sagemaker-examples/.
2. Descartar notebooks com imports do SDK v2 (sagemaker.estimator, sagemaker.pytorch, ...).
3. Para cada exemplo de treino/fine-tuning de LLM, extrair: tarefa, framework, imagem,
   instância, distribuição, input mode e hiperparâmetros.
4. Gravar knowledge/recipes.csv para revisão humana antes de virar skill.
"""

from __future__ import annotations


def main() -> None:
    raise SystemExit("TODO(F2): ingest_examples.py ainda não implementado.")


if __name__ == "__main__":
    main()
