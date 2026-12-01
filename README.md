# iu-ai-engineer

Agente MLOps (skills + CLI) e studio local para cientistas de dados e engenheiros de machine
learning criarem, acompanharem e testarem fine-tunings de LLM no SageMaker Training Job, sem
passar pelo console da AWS.

O design completo está em [`docs/design.md`](docs/design.md). Pendências e itens adiados
estão em [`TODO.md`](TODO.md). Para montar uma conta AWS de teste, veja
[`docs/setup-conta-aws-teste.md`](docs/setup-conta-aws-teste.md).

## Como o pacote é usado

```bash
uv tool install iu-ai-engineer     # instala o CLI
iu-ai-engineer skills install      # copia as skills para Claude Code / Devin CLI / OpenCode
iu-ai-engineer doctor              # confere credenciais, região e versão das skills
```

Depois disso o cientista conversa com o agente do próprio harness. As skills orientam o
agente, que roda o CLI no terminal com `--json`. O `iu-ai-engineer studio` (F3) serve para
acompanhar métricas e testar o modelo.

## Estado atual (F0)

| Comando | Estado |
| --- | --- |
| `doctor` | Funciona: origem da credencial, conta, identidade, região, expiração e versão das skills |
| `skills install` | Funciona: detecta Claude Code, OpenCode e Devin CLI e grava sem duplicar skills num mesmo harness |
| `validate` | Funciona: schema do `job.yaml` + políticas básicas |
| `init`, `estimate`, `submit`, `status`, `logs`, `metrics`, `models cache`, `models list` | F1 |
| `images resolve`, `docs search` | F2 |
| `studio` | F3 |
| `deploy`, `invoke`, `teardown` | F4 |

O módulo de tracking (`src/iu_ai_engineer/tracking/`) já grava métricas no S3 seguindo o
contrato do design e tem um callback para o Hugging Face Trainer. O cache central de modelos
(`src/iu_ai_engineer/models/`) já tem a lógica de chave, verificação e o script do job de cache,
usados pelo spike em `spikes/f0_lora_tracking/`.

## Desenvolvimento

```bash
uv sync                              # cria o .venv com as dependências de dev
uv run pytest                        # testes
uv run ruff check . && uv run ruff format --check .
uv run pre-commit install            # ruff + detect-secrets em cada commit
uv run iu-ai-engineer --help
```

Para testar as skills localmente sem publicar o pacote:

```bash
uv tool install --editable .
iu-ai-engineer skills install --dry-run
```

## Estrutura

```
src/iu_ai_engineer/
  core/        schema do job.yaml, políticas, defaults
  aws/         credenciais e clients AWS
  cli/         comandos do iu-ai-engineer
  tracking/    writer S3 + callback HF (copiado para o job no submit)
  studio/      UI local (F3)
  mcp/         opcional (pós-v1)
  models/      cache central de modelos (chave, verificação, job de cache)
  catalogs/    catálogo de imagens gerado (F2)
  templates/   template do `init` (job.yaml, train.py, requirements.txt)
  skills/      skills instaladas pelo `skills install`
knowledge/     fontes, scripts de catálogo/receitas e evals
infra/         Terraform (bucket, reaper, role)
spikes/        experimentos descartáveis (ex.: spike F0 de tracking)
docs/          design do projeto
```
