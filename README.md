# iu-ai-engineer

Agente MLOps (skills + CLI) e studio local para cientistas de dados criarem, acompanharem
e testarem fine-tunings de LLM no SageMaker Training Job, sem passar pelo console da AWS.

O design completo está em [`docs/design.md`](docs/design.md). Pendências e itens adiados
estão em [`TODO.md`](TODO.md).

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
| `skills install` | Funciona: grava em `~/.claude/skills` e/ou `~/.agents/skills` |
| `validate` | Funciona: schema do `job.yaml` + políticas básicas |
| `init`, `estimate`, `submit`, `status`, `logs`, `metrics` | F1 |
| `images resolve`, `docs search` | F2 |
| `studio` | F3 |
| `deploy`, `invoke`, `teardown` | F4 |

O módulo de tracking (`src/iu_ai_engineer/tracking/`) já grava métricas no S3 seguindo o
contrato do design e tem um callback para o Hugging Face Trainer.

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
  catalogs/    catálogo de imagens gerado (F2)
  skills/      skills instaladas pelo `skills install`
knowledge/     fontes, scripts de catálogo/receitas e evals
infra/         Terraform (bucket, reaper, role)
examples/      job.yaml de exemplo
docs/          design do projeto
```
