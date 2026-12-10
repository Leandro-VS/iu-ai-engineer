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
agente, que roda o CLI no terminal com `--json`. O `iu-ai-engineer studio` abre a UI local
para acompanhar os treinos, ver os logs e comparar runs.

## Studio

```bash
export IU_AI_ENGINEER_TRACKING_BUCKET=<bucket de tracking>
iu-ai-engineer studio                 # sincroniza os runs do S3 e abre http://127.0.0.1:7860
iu-ai-engineer studio --sync-only     # só sincroniza o S3 com o MLflow local (útil em scripts)
iu-ai-engineer studio --offline       # só mostra o que já foi sincronizado, sem AWS
iu-ai-engineer studio --check --job <job>   # está aberto? devolve o link direto (para o agente)
iu-ai-engineer studio --workdir <pasta>     # pasta onde a aba Submeter procura job.yaml
```

Links diretos: `http://127.0.0.1:7860/?run=<job>` abre o run e `&tab=mlflow` abre os gráficos.

O studio lê o contrato de tracking em `s3://<bucket>/runs/` e o estado dos jobs no SageMaker e
grava num MLflow local (SQLite em `~/.iu-ai-engineer`, um experimento por projeto e um run por
job). Antes de abrir a UI, mostra as etapas no terminal (cada uma com ✓ e o tempo) e faz a
primeira sincronização com uma barra (um passo por run); depois, a cada 15 s, busca só os chunks
novos de métricas. A UI tem três abas, tudo no mesmo
endereço:

- **Runs:** todos os jobs numa tabela (estado, fase, progresso, loss, instância, início, duração
  e custo), com um resumo no topo (quantos rodando, com falha e o custo total) e filtro por
  projeto e estado. Clicar numa linha abre o run.
- **Run:** o training job num relatório de uma coluna: uma frase-resumo (fase, passo, loss,
  custo), a linha do tempo (progresso dos passos e as fases do SageMaker, com a fase em curso
  crescendo ao vivo), memória da GPU real × estimada, uso da instância, custo e tempo de treino,
  o erro classificado com a correção, a configuração do job com o endereço do modelo treinado no
  S3, e os logs do CloudWatch. Ao lado do nome do job, "MLflow" abre o run na aba MLflow e
  "↻ Atualizar" força a sincronização só daquele run (um run finalizado é relido do zero).
- **MLflow:** a UI do MLflow embutida, com os mesmos runs, já no modo *Model training*: gráficos
  das métricas, hiperparâmetros, comparação de runs e artefatos. Os gráficos de cada run vêm em
  três seções: treino (numeradas, começando por epoch, loss e grad_norm), memória e uso da
  instância, custo e tempo. Quando o job conclui, o modelo treinado aparece como *Logged model*
  apontando para o `model.tar.gz` no S3, e `model/location.json` (nos artefatos do run) traz o
  endereço e o comando de download. O modelo fica só no S3: o studio nunca o baixa.
  `--no-mlflow` tira essa aba.

Usa as permissões do `status` e do `logs` e, para o uso da instância, `cloudwatch:GetMetricData`
(sem ela, o card de uso da instância mostra o que falta e o resto funciona; o studio tenta de novo
a cada 5 min).

Em cache miss, o job de cache do modelo aparece no studio desde o início; quando o treino sai, o
cache vira a primeira fase da linha do tempo do run e o custo dele entra no custo do run.

## Dataset local e cache do modelo

- `train_data` pode ser um arquivo local (`train_data: data/train.jsonl`, relativo ao `job.yaml`).
  O plano mostra o destino `s3://<bucket>/datasets/<projeto>/<hash>/` e o submit envia depois do
  ok. O mesmo arquivo nunca sobe duas vezes; mudar o conteúdo muda o hash do plano. Para arquivos
  grandes, envie antes: `iu-ai-engineer datasets upload data/train.jsonl --job job.yaml`.
- Em cache miss, o `submit` no terminal espera o job de cache. Com `--json` (o agente), ele inicia
  o job de cache e responde `cache_pending` na hora; repetir o mesmo comando envia o treino quando
  o cache termina, sem criar outro job de cache.

O MLflow é o armazenamento local dos runs e roda dentro do próprio studio (em `/mlflow`, mesma
porta), sem servidor à parte.

O studio e o MLflow abrem no tema claro. Para o escuro, use `http://127.0.0.1:7860/?__theme=dark`;
no MLflow, o botão de tema da própria UI (a escolha fica salva no navegador).

O assistente de IA do MLflow (chat que roda comandos na máquina) fica desligado no studio: a API
dele responde 404 e o botão e o painel não aparecem.

## Submeter pelo studio (F5)

Abra o studio **na pasta do projeto** (ou use `--workdir <pasta>`): a aba **Submeter** lista os
`job.yaml` da pasta. Edite os campos, clique em **Salvar e revisar o plano** (grava só o que mudou,
com os comentários) e, com o plano pronto, confirme e submeta. A aba acompanha o envio até
"Treino enviado" e abre o run. Na aba Run, **Novo run a partir deste** abre o `job.yaml` daquele
run para ajustar e submeter de novo.

## Estado atual (F5 implementada; F4 adiada)

| Comando | Estado |
| --- | --- |
| `doctor` | Funciona: origem da credencial, conta, identidade, região, expiração e versão das skills |
| `skills install` | Funciona: detecta Claude Code, OpenCode e Devin CLI e grava sem duplicar skills num mesmo harness |
| `validate` | Funciona: schema do `job.yaml` + políticas básicas |
| `init`, `set`, `estimate`, `submit`, `status`, `logs`, `metrics`, `models cache`, `models list`, `warm-pool` | Funciona (F1) |
| `size`, `images resolve`, `images list`, `docs search`, `docs show`, `docs sources` | Funciona (F2) |
| `studio`, `datasets upload` | Funciona (F3, validada na conta de teste) |
| `studio` → aba Submeter | Implementado (F5); falta validar na conta de teste |
| `deploy`, `invoke`, `teardown` | Adiado: a F4 será feita na conta da empresa (implementação de referência no branch `f4-playground-conta-teste`) |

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
  studio/      studio local: MLflow (SQLite) + sync do S3 + UI em Gradio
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
