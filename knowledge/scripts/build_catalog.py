"""Gera src/iu_ai_engineer/catalogs/image_catalog.json.

Plano (TODO(F2)):
1. Ler os JSONs de configuração de imagens do SageMaker Python SDK v3
   (os mesmos usados por `image_uris.retrieve`).
2. Cruzar com available_images.md do repo aws/deep-learning-containers e com a
   tabela de suporte das DLCs, mantendo só versões com suporte ativo.
3. Para cada imagem, registrar: framework, versão, Python, CUDA, escopo
   (treino/inferência), famílias de instância, regiões e as versões de
   torch/transformers/peft/trl/vLLM embarcadas.
4. Gravar o JSON ordenado e com `generated_at` + versão do SDK.
"""

from __future__ import annotations


def main() -> None:
    raise SystemExit("TODO(F2): build_catalog.py ainda não implementado.")


if __name__ == "__main__":
    main()
