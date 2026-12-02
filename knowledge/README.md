# knowledge/

Insumos das skills e dos catálogos. Nada aqui é instalado com o pacote; o que for
gerado vira skill (`src/iu_ai_engineer/skills/`), catálogo (`src/iu_ai_engineer/catalogs/`) ou corpus
(`src/iu_ai_engineer/knowledge/`).

| Pasta | Conteúdo |
| --- | --- |
| `sources/` | `manifest.yaml`: fontes do corpus do `docs search`, com versão fixada e etiquetas |
| `scripts/` | `build_catalog.py` (catálogo de imagens), `build_corpus.py` (corpus de docs) e `ingest_examples.py` |
| `evals/` | Pedidos reais + `job.yaml` esperado, rodados a cada mudança de skill ou catálogo |

## Fontes públicas

- SageMaker Python SDK v3: https://sagemaker.readthedocs.io/
- Guia de migração v2 → v3: https://github.com/aws/sagemaker-python-sdk/blob/master/migration.md
- amazon-sagemaker-examples (e o AGENTS.md): https://github.com/aws/amazon-sagemaker-examples
- DLCs disponíveis: https://github.com/aws/deep-learning-containers/blob/master/available_images.md
- Tabela de suporte das DLCs: https://docs.aws.amazon.com/deep-learning-containers/latest/devguide/dlc-framework-support-policy.html
- Skills no Devin CLI: https://docs.devin.ai/cli/extensibility/skills
- Skills no OpenCode: https://opencode.ai/docs/skills

## Fontes internas

TODO(adiado): por enquanto o projeto segue sem fontes internas. Preencher depois:
política de uso da AWS, procedimento oficial de login, catálogo de contas/roles,
jobs que já rodaram, logs de falhas e pedidos reais dos cientistas.
