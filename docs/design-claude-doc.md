# iu-ai-engineer — Design do Projeto (v2)

Nov 26, 2026 · @Leandro Vieira

## Visão geral

O `iu-ai-engineer` é um único pacote Python que leva um agente MLOps (como skills para o harness que o cientista já usa) e um app local, o `iu-ai-engineer studio`. Com ele, cientistas de dados criam, acompanham e testam fine-tunings de LLM no SageMaker Training Job sem passar pelo console da AWS.

**Problema.** Configurar um training job tem opções demais e é manual. Acompanhar o treino pela AWS é ruim. Testar o modelo exige montar um endpoint à mão.

**Público.** Cientistas de dados e engenheiros de machine learning, inclusive quem tem pouca familiaridade com AWS, inclusive com o login por credenciais.

**Princípios de design**

1. O repo do cientista é a fonte de verdade: `job.yaml` + scripts versionados em git.
2. Toda ação na AWS passa por um core determinístico. O agente, o CLI e o studio são só interfaces.
3. A política de verdade fica no core e no IAM, não no prompt. As skills orientam, mas não são a barreira.
4. Na v1, só imagens nativas da AWS (DLCs). Versões vêm de um catálogo gerado, nunca da memória do modelo.
5. O tracking é local: o job grava métricas no S3, e o studio ingere num MLflow local com SQLite. O MLflow gerenciado do SageMaker não é usado.
6. O setup do usuário é instalar um pacote e adicionar as skills ao harness. Docker e configuração de MCP não são obrigatórios.

## Status no fim da F1 (30/11/2026)

A F1 está concluída e validada na conta pessoal de teste (jobs reais em g4dn.xlarge, \~US$ 0,07 cada). A versão detalhada deste design, atualizada, fica no repositório em `docs/design.md`; pendências e o que validar na conta da empresa ficam em `TODO.md`.

**O que existe hoje no CLI**

| Comando | O que faz |
| --- | --- |
| `init` | Cria `job.yaml`, `train.py` e `requirements.txt` a partir do template (wizard no terminal) |
| `set chave=valor` | Edita o `job.yaml`, valida pelo schema antes de gravar e preserva os comentários |
| `estimate` | Monta o plano: identidade, bucket, role, imagem, modelo e cache, custo de pior caso, limites, checkpoints, warm pool, tags, hiperparâmetros, diffs com o template e o último run, avisos, bloqueios e hash |
| `submit` | Confirma no terminal ou com `--yes --plan-hash`; roda o job de cache em cache miss; grava `runs/<job>/plan.json` |
| `status [--watch]` | Painel ao vivo com fase, barra de passos, métricas e custo até agora; no fim, relatório de tempo e custo |
| `metrics`, `logs` | Métricas do S3 e fim dos logs do CloudWatch |
| `models cache`, `models list` | Pré-carrega um modelo no cache central e lista o que já está lá |
| `warm-pool list`, `warm-pool stop` | Lista e encerra warm pools |
| `doctor`, `validate`, `skills install` | Diagnóstico, validação e instalação das skills sem duplicar |

**Decisões tomadas na F1**

- Plano com hash: o agente só submete com `--plan-hash` do plano que o usuário aprovou.
- Toda edição vai para o `job.yaml` (`init`, `set`, agente e, na F5, o studio).
- Custo pela Price List API × tempo faturado; sem cost allocation tags. A espera por capacidade não foi faturada nos testes; o download é a maior parte do tempo cobrado.
- Checkpoints e warm pool desligados por padrão, configuráveis no `job.yaml`; a skill recomenda quando ligar e explica o motivo. Warm pool é cobrado durante a espera e não funciona com spot.
- Execution role vem do `job.yaml` ou de `IU_AI_ENGINEER_EXECUTION_ROLE` até o teste com a role do permission set.
- O teste na conta da empresa fica para o fim; cada fase registra o que pode quebrar lá (SCPs, KMS, VPC, proxy, Hub bloqueado, quotas).
- Tratamento de erros da AWS num formato único, a consolidar com os erros reais da conta da empresa.

## Status da F2 · Skills do agente (concluída em 02/12/2026)

A F2 está concluída. Detalhes técnicos em `docs/design.md` (seção "Catálogos, dimensionamento e documentação"); pendências em `TODO.md`.

| Entrega | O que faz | Validação |
| --- | --- | --- |
| Catálogo de imagens | DLCs do SDK + dados das DLCs no GitHub; default PyTorch 2.10.0/py313; bloqueia imagem fora do catálogo | QLoRA real na 2.10 |
| Compatibilidade imagem × GPU × tarefa | Bloqueia CUDA 13 em GPU antiga e QLoRA sem GPU; `error.json` com causa e correção | Job com erro classificado (`bitsandbytes-unavailable`) |
| QLoRA (`sft-qlora`) | 4 bits com bitsandbytes ≥ 0.49 pelo `requirements-qlora.txt` | Job real; a DLC não traz o bitsandbytes |
| Dimensionamento (`size`) | Memória, tempo, custo e quota por instância; recomenda por objetivo e explica o porquê | Memória estimada 3,9 GiB × 3,9 GiB real (Qwen 1,5B, T4, sequências curtas) |
| Corpus de documentação | 864 trechos com versões fixadas, BM25 offline; inclui conteúdo das skills da AWS | Busca pelo agente nas evals |
| Skills | 7 skills, incluindo a nova `sagemaker-docs` | Evals |
| Evals | 21 casos com CLI simulado e invariantes de segurança | Claude Code + Sonnet: 63/63, zero falhas de segurança |
| Troubleshooting | Tabela de falhas ampliada, coleta só de leitura, "Não verificado" | Três jobs reais que falham de propósito, diagnosticados pelo agente |

**Decisões da F2**

- Evals só no Claude Code + Sonnet por enquanto; OpenCode e Devin adiados. Modelo local pequeno (qwen3:8b) não é suportado: 6% e falhas de segurança.
- Skills da AWS: reaproveitar conteúdo (corpus e trechos adaptados, com atribuição Apache-2.0), sem instalar as skills e sem o MCP server da AWS.
- Dimensionamento com estimativas teóricas, sem calibração por runs anteriores; a decisão é do usuário.
- A mensagem do `submit` já indica `status <job> --watch`.

**Pendente para depois:** validar a estimativa de ativações com sequências longas; rodar as evals no harness e no modelo usados na empresa (ex.: Claude Code via Bedrock).

## Status da F3 · Studio (concluída em 05/12/2026)

A F3 está concluída e validada na conta de teste. Detalhes técnicos em `docs/design.md` (seções "Studio (F3)", "Cache miss com o agente" e "Dataset local"); pendências em `TODO.md`.

| Entrega | O que faz | Validação |
| --- | --- | --- |
| Studio (`iu-ai-engineer studio`) | Um processo e uma porta: sincroniza `runs/` do S3 num MLflow local (SQLite) e mostra a UI em Gradio | Runs da F1, F2 e de erro sincronizados; job novo acompanhado ao vivo |
| Aba Runs | Tabela com estado, fase, progresso, loss, instância, duração e custo, resumo no topo e filtros; clique abre o run | Validado |
| Aba Run | Frase-resumo, linha do tempo das fases ao vivo, memória da GPU real × estimada, uso da instância, custo, erro com a correção, modelo treinado e logs; botões MLflow e ↻ Atualizar | Job com erro, job ao vivo e uso da instância validados |
| MLflow embutido | UI do MLflow em `/mlflow`, modo *Model training*, gráficos em seções numeradas, *Logged model* apontando para o S3; assistente de IA do MLflow desligado | Comparação de runs e modelo treinado validados |
| Studio para o agente | Link direto `/?run=<job>&tab=mlflow`, `studio --check` e o bloco `studio` no `status` e no `submit`; a skill passa o link e nunca sobe o studio | Eval 22 |
| Cache miss sem travar | `submit --json` responde `cache_pending` e retoma sem duplicar; o job de cache aparece no studio e soma tempo e custo ao run | Job real pelo agente + eval 23 |
| Dataset local | Caminho local no `job.yaml`; envio no submit para `datasets/<projeto>/<hash>/`; `datasets upload` para arquivos grandes | Job real pelo agente + eval 24 |
| Terminal | Etapas empilhadas (✓ e tempo) no `studio`, no `size` e no `datasets upload` | Validado |
| Evals novas | Casos 22 a 24 | Claude Code + Sonnet: 3/3, zero falhas de segurança |

**Decisões da F3**

- Uma interface só: a UI do MLflow fica embutida no studio, na mesma origem, em vez de duas UIs separadas.
- O studio mostra o que é do SageMaker (fases, custo, logs, memória); o MLflow mostra o que é do treino (gráficos, hiperparâmetros, comparação).
- O modelo treinado fica só no S3: o studio guarda o endereço e nunca baixa o modelo.
- O agente nunca fica preso num comando longo: o cache miss responde na hora e o mesmo `submit` retoma; o estado do cache saiu do hash do plano.
- Dataset local com endereço pelo hash do conteúdo: o mesmo arquivo nunca sobe duas vezes e cada run aponta para o dado exato que usou.
- As skills explicam de forma didática, para quem não conhece a AWS (ex.: o que é um cache miss e por que o treino começa depois).
- Permissão nova: só `cloudwatch:GetMetricData`, para o uso da instância.

**Pendente para depois:** várias contas AWS (conta fixada no `job.yaml`, confirmação pelo agente, conta por run no studio); proteção para pedidos de ML clássico até a F6; recalibrar a estimativa de tempo de treino.

## Arquitetura

&#91;embedded content: arquitetura · máquina do cientista e conta AWS\]

O agente e o studio nunca chamam a AWS diretamente: tudo passa pelo pacote `iu-ai-engineer`. O job só escreve no S3, os logs vêm do CloudWatch, e o reaper apaga endpoints vencidos mesmo com o laptop fechado.

## Como o pacote é usado

O cientista instala um pacote, adiciona as skills ao harness que já usa e passa a pedir as coisas ao agente. O agente executa tudo pelo CLI `iu-ai-engineer`, e o studio serve para acompanhar e testar.

**Setup (uma vez por máquina)**

```
uv tool install iu-ai-engineer     # a partir do índice interno
iu-ai-engineer skills install      # copia as skills para o(s) harness(es) detectado(s)
iu-ai-engineer doctor              # confere credenciais, região e permissões
```

**Três formas de uso**

| Modo | Quem usa | Como | Para quê |
| --- | --- | --- | --- |
| Agente no harness (principal) | Todo cientista | Conversa com o agente; as skills orientam e o agente roda o CLI no terminal | Criar, validar, submeter e depurar jobs |
| CLI direto | Quem já domina o fluxo, ou CI | `iu-ai-engineer validate`, `submit`, `status`... | Repetir jobs, automatizar |
| Studio | Todo cientista | `iu-ai-engineer studio` abre a UI local no navegador | Acompanhar métricas, comparar runs, testar o modelo |

**Por que as skills chamam o CLI e não um MCP server**

- **Setup menor.** Qualquer harness com acesso ao shell consegue rodar o CLI, então não há MCP para configurar em cada um.
- **Uma versão só.** As skills vêm dentro do pacote. O `skills install` copia e, rodado de novo, atualiza, então todo comando que uma skill manda rodar existe na versão instalada.
- **Saída pensada para o agente.** Todo comando aceita `--json`, com resultado e erros estruturados que o agente consegue interpretar.
- **MCP continua disponível.** O `iu-ai-engineer mcp` expõe o mesmo core como tools para quem preferir.

**Segurança sem hooks**

- O core valida a política em todo `submit` e `deploy`, venha do agente, do CLI ou do studio. IAM/SCP são a última barreira.
- Sem `--yes`, os comandos com custo só mostram o plano, o custo estimado e os limites default (duração máxima, teto de custo, spot), que o cientista pode aprovar ou editar. A skill instrui o agente a pedir o ok do cientista antes de repetir com `--yes`.
- A permissão de shell do próprio harness também pede aprovação antes de rodar comandos.
- O que se perde em relação a um plugin com MCP e hooks: tools estruturadas e bloqueio automático antes da execução. Os dois ficam como opcionais.

**Plano antes de executar**

Todo comando com custo gera primeiro um plano (o que hoje é o `--dry-run` do spike): identidade, bucket, role, imagem, instância, custo estimado, limites, tags, origem do modelo e status do cache. Ele também traz a configuração completa do treino (dataset, tarefa, todos os hiperparâmetros), destaca o que mudou em relação ao template e ao último run e tem um hash: o submit --yes só executa se o job.yaml ainda bate com o plano revisado. Toda edição vai para o job.yaml (agente, CLI com --set ou studio). O mesmo plano alimenta a pré-confirmação no CLI, o resumo que o agente mostra antes de pedir o ok e a tela de revisão do studio.

**O job não instala nada**

No `submit`, o core copia o módulo de tracking para o `source_dir` do job. Assim o container não precisa acessar o índice interno de pacotes. O módulo depende só da stdlib e do boto3; falta confirmar na F0 que o boto3 vem nas DLCs de treino escolhidas.

**Atualização**

```
uv tool upgrade iu-ai-engineer
iu-ai-engineer skills install      # sobrescreve as skills com a versão nova
```

O `doctor` avisa quando as skills instaladas estão numa versão diferente da do CLI.

## Fluxos principais

São quatro fluxos, e todos passam pelo mesmo core. A diferença está só na porta de entrada: agente, CLI ou studio.

**1. Onboarding e autenticação**

1. O cientista instala o pacote com `uv tool install iu-ai-engineer`.
2. Roda `iu-ai-engineer skills install`, que copia as skills para o harness.
3. Roda `iu-ai-engineer doctor` (ou o agente roda por ele). O comando mostra a origem da credencial (env ou profile), a conta, a role, a região e a expiração.
4. Se falhar, a skill `aws-auth` guia o passo a passo interno. O agente nunca pede chaves no chat.
5. O `doctor` também confere as permissões mínimas: bucket de tracking, SageMaker e ECR das DLCs.

**2. Criar e submeter um job**

1. O cientista descreve o objetivo ao agente, por exemplo: "LoRA no modelo X com o dataset Y".
2. A skill `sagemaker-training` conduz a árvore de decisão: tarefa, modelo, instância e estratégia, dados, custo, iteração.
3. O agente roda `iu-ai-engineer init` e ajusta `job.yaml` e `train.py`. A imagem vem de `iu-ai-engineer images resolve`.
4. `validate` e `estimate` rodam no core. Se algo violar a política, o job é bloqueado com a regra e a correção sugerida.
5. O agente mostra o plano, o custo estimado e os limites default (duração máxima, teto de custo, spot). O cientista aprova ou edita, e com o ok dele o agente roda `submit --yes`: o core copia o módulo de tracking para o `source_dir`, compila o `job.yaml` para o `ModelTrainer` (SDK v3) e submete.

**3. Acompanhar o treino**

1. O `iu-ai-engineer studio` sobe a UI local e lista os jobs via `ListTrainingJobs`, filtrando pelas tags do usuário.
2. O poller lê os chunks novos no S3 e ingere no MLflow local.
3. A UI mostra status, métricas ao vivo, logs do CloudWatch e o heartbeat do `status.json`.
4. Runs podem ser comparados no MLflow embutido.

**4. Testar o modelo treinado**

1. Na tela do job concluído, o cientista clica em "testar". O core sobe um endpoint com uma imagem de inferência nativa e uma tag de TTL (padrão: 1 h de inatividade; máximo: 8 h de vida).
2. O playground envia prompts com `invoke_endpoint` usando as credenciais do próprio usuário.
3. Cada prompt e resposta é registrado no run correspondente do MLflow local.
4. Ao terminar, o teardown é manual ou automático. O reaper na AWS apaga o endpoint após 1 h sem invocações (métrica do CloudWatch) ou 8 h de vida, mesmo com o laptop fechado.

## Contrato de tracking em S3

O job grava pedaços imutáveis e numerados num prefixo próprio, e o studio lê só o que é novo. Esse formato é um contrato do projeto, separado do tracker: o MLflow local pode ser trocado sem mexer nos jobs.

```
s3://<bucket-tracking>/runs/<training-job-name>/
  params.json               # config, hiperparâmetros, imagem, git sha
  status.json               # step, epoch, fase, último heartbeat (sobrescrito)
  metrics/00000001.jsonl    # chunks imutáveis, numerados com zero à esquerda
  metrics/00000002.jsonl
  eval/summary.json         # métricas finais de avaliação
  samples/generations.jsonl # exemplos de geração pós-treino
  _DONE                     # marcador de fim (sucesso ou falha)
```

O bucket é informado pelo usuário (flag `--bucket` ou configuração local) e tem um default, ainda a definir. Não há criptografia KMS na v1.

| Arquivo | Quem escreve | Quando | Observação |
| --- | --- | --- | --- |
| `params.json` | Módulo de tracking | Início do job | Uma vez |
| `status.json` | Módulo de tracking | A cada flush | Único arquivo sobrescrito |
| `metrics/*.jsonl` | Módulo de tracking | A cada N steps ou T segundos | Nunca reescrito: o S3 não tem append |
| `eval/`, `samples/` | Script de treino | Fim do job | Opcional na v1 |
| `_DONE` | Módulo de tracking | Fim do job | Inclui o status final |

**Formato de cada linha dos chunks**

```
{"step": 120, "epoch": 0.4, "ts": "2026-11-26T12:00:00Z", "metrics": {"train/loss": 1.23, "train/lr": 0.0002, "gpu/mem_gb": 61.2}}
```

**Polling e ingestão no studio**

- `ListObjectsV2` com `StartAfter` = último chunk lido. Como os chunks são numerados, só os novos são baixados.
- O estado do job vem de `DescribeTrainingJob`. O `status.json` complementa com o progresso fino e serve para detectar job travado (heartbeat parado).
- A ingestão grava no MLflow local (SQLite) via `log_batch`, guardando o cursor por run. Reabrir o studio retoma do ponto onde parou.
- O polling para quando aparece `_DONE` ou quando o job entra em estado terminal.

**Permissões**

- O job roda com a role do permission set do usuário, que precisa de escrita no prefixo `runs/` do bucket.
- O usuário só lê os prefixos dos próprios jobs ou do time, conforme a política interna.

## Origem do modelo e cache central

O `base_model` do `job.yaml` aceita um ID do Hugging Face Hub (`org/nome`) ou uma URI `s3://`. Para modelos do Hub, o padrão é o cache central em `models/`, no mesmo bucket do projeto, para não baixar o mesmo modelo a cada run.

```
s3://<bucket>/
  runs/        tracking dos jobs
  datasets/    datasets
  models/      cache central (só a execution role escreve)
    huggingface/<org>/<modelo>/<commit-sha>/
      config.json, *.safetensors, tokenizer...
      _COMPLETE   manifesto, gravado por último
  sagemaker/   código e saídas do SDK
```

**Fluxo do `submit` para um modelo do Hub**

1. Resolve a revision (default `main`) para o commit atual no Hub.
2. Procura `models/huggingface/<org>/<modelo>/<commit>/_COMPLETE`.
3. Cache hit: o modelo entra no treino como canal de entrada `model`.
4. Cache miss: roda antes um job de cache, um training job em CPU (`ml.m5.xlarge`) que baixa do Hub só os arquivos necessários e grava em `models/`, com o `_COMPLETE` por último. Depois segue como cache hit.

| Decisão | Valor | Status |
| --- | --- | --- |
| Origem do modelo | ID do Hub ou URI `s3://` | Decidido |
| Onde fica o cache | Prefixo `models/` no bucket único do projeto | Decidido |
| Chave do cache | Commit do repositório no Hub | Decidido |
| Quem preenche em cache miss | Job de cache dedicado na AWS (training job em CPU), nunca o laptop | Decidido |
| Escrita em `models/` | Só a execution role (restringir o `iu-ds` quando a política sair do modo de teste) | A implementar |
| Modelos gated | Token do Hugging Face via Secrets Manager | A implementar |

## Camada do agente

O agente é o próprio harness do cientista, guiado pelas skills do pacote. As skills ensinam o que perguntar, que decisões tomar e quais comandos do CLI rodar.

**Harnesses suportados**

| Harness | Onde ficam as skills globais | Status |
| --- | --- | --- |
| Claude Code | `~/.claude/skills/<nome>/SKILL.md` (no projeto: `.claude/skills/`) | Confirmado |
| [Devin CLI](https://docs.devin.ai/cli/extensibility/skills) | `~/.config/devin/skills/` ou `~/.agents/skills/` (Windows: `%APPDATA%\devin\skills\`) | Confirmado |
| [OpenCode](https://opencode.ai/docs/skills) | `~/.config/opencode/skills/`; também lê `~/.claude/skills/` e `~/.agents/skills/` | Confirmado |

O `skills install` detecta os harnesses instalados e grava no menor conjunto de pastas em que cada harness lê as skills exatamente uma vez. Como o OpenCode lê três pastas, gravar em todas faria ele ver cada skill em dobro. Exemplos: Claude Code + OpenCode → só `~/.claude/skills`; só OpenCode → `~/.config/opencode/skills`; Devin CLI (com ou sem OpenCode) → `~/.agents/skills`; os três → `~/.claude/skills` + `~/.config/devin/skills`. Cópias antigas fora do plano geram um aviso com o comando para remover. O harness de teste do projeto é o OpenCode, com um modelo local via Ollama.

**Skills (conhecimento e procedimentos)**

| Skill | O que cobre | Principais insumos |
| --- | --- | --- |
| `aws-auth` | Login interno por CLI profile ou variáveis de ambiente, precedência da cadeia de credenciais, expiração, região | Doc interna de acesso AWS + saída do `doctor` |
| `sagemaker-training` | Árvore de decisão (tarefa, modelo, instância, distribuição, dados, spot, warm pools) e templates de `job.yaml`/`train.py` | Doc do SDK v3, repo de exemplos, receitas internas |
| `sagemaker-images` | Como resolver a imagem e checar a compatibilidade do `requirements.txt` com ela | Catálogo de imagens gerado |
| `debug-training-job` | Diagnóstico de falhas: OOM, NCCL, quota, permissão, dados | Logs reais de falhas internas + doc AWS |
| `sagemaker-docs` | Perguntas de API (SDK v3, transformers, PEFT, bitsandbytes, DLCs, boto3) e de escolha de técnica, respondidas pelo docs search com fonte e versão | Corpus de documentação, incluindo referências das skills da AWS |
| `test-endpoint` | Endpoint temporário, TTL, payload de request, teardown | Doc de containers de inferência nativos |
| `org-aws-policies` | Referência das regras internas e o motivo de cada uma | Política interna de uso da AWS |

**Comandos que o agente usa**

| Comando | Faz | Pede confirmação |
| --- | --- | --- |
| `doctor` | Diagnóstico de credenciais e permissões | Não |
| `images resolve` | URI de DLC a partir do catálogo | Não |
| `validate` / `estimate` | Valida a política e estima o custo | Não |
| `submit` | Submete o training job | Sim: exige `--yes` |
| `status` / `logs` / `metrics` | Acompanhamento | Não |
| `deploy` / `invoke` / `teardown` | Teste do modelo | Sim (`deploy` exige `--yes`) |
| `docs search` | Busca no corpus para o que fica fora dos caminhos principais | Não |

**Quando evoluir para um agente próprio** (Claude Agent SDK ou LangGraph, reaproveitando as mesmas skills e o mesmo CLI):

- Chat dentro do studio, para quem não usa harness com agente.
- Execução sem humano: CI, Slack, retry automático.
- Exigência de auditoria centralizada ou restrição de modelo.

## Estrutura do repositório e empacotamento

Um repositório e um único pacote, `iu-ai-engineer`, com core, CLI, studio, módulo de tracking e as próprias skills.

```
iu-ai-engineer/
  src/iu_ai_engineer/
    core/        # schema job.yaml, policies, compilação para ModelTrainer
    aws/         # clients: sagemaker, s3, logs, sts
    cli/         # iu-ai-engineer doctor | validate | submit | status | deploy ...
    tracking/    # callback HF + writer S3; copiado para o job no submit
    studio/      # FastAPI + poller + MLflow local + UI
    mcp/         # opcional: o mesmo core exposto como tools
    catalogs/    # image_catalog.json, instances.json (gerados)
    skills/      # aws-auth, sagemaker-training, ... (usadas pelo skills install)
  knowledge/
    sources/     # snapshots da doc AWS e do repo de exemplos (v3)
    scripts/     # build_catalog.py, ingest_examples.py
    evals/       # pedidos reais + job.yaml esperado
  infra/         # Terraform: bucket, roles, reaper de endpoints
  pyproject.toml
```

**Comandos do pacote**

| Comando | Para que serve |
| --- | --- |
| `iu-ai-engineer doctor` | Diagnóstico de credenciais, região, permissões e versão das skills |
| `iu-ai-engineer skills install` | Copia ou atualiza as skills nos harnesses detectados (ou em `--target`) |
| `iu-ai-engineer init` | Cria `job.yaml` + `train.py` a partir de um template |
| `iu-ai-engineer validate` / `estimate` | Política e custo |
| `iu-ai-engineer submit` / `status` / `logs` / `metrics` | Ciclo de vida do job |
| `iu-ai-engineer deploy` / `invoke` / `teardown` | Endpoint temporário |
| `iu-ai-engineer images resolve` / `docs search` | Catálogo de imagens e busca no corpus |
| `iu-ai-engineer studio` | Sobe a UI local e abre o navegador |
| `iu-ai-engineer mcp` | Opcional: MCP server com o mesmo core |

**Decisões de empacotamento**

- Um pacote só, instalado com uv nos três sistemas. Docker não é obrigatório.
- Skills versionadas junto com o CLI.
- A cadeia de credenciais é a nativa do host, para que o `doctor` veja exatamente o que o usuário vê no terminal.
- MLflow local com `sqlite:///~/.iu-ai-engineer/mlflow.db` e artefatos em `~/.iu-ai-engineer/artifacts`.
- UI da v1 em Gradio ou Streamlit (decisão pendente), com link ou iframe para o MLflow.

* Telemetria instrumentada com OpenTelemetry no CLI e no studio, sem exporter configurado. Quando houver destino, basta definir as variáveis padrão `OTEL_EXPORTER_OTLP_*`.
* Publicação do pacote no índice interno é manual, fora do escopo do projeto.
* Proxy e certificados corporativos ficam para depois; a v1 segue sem essa configuração.

## Requisitos e decisões a definir

24 dos 25 itens estão decididos. Faltam o nome do bucket default e a retenção dos runs.

| Área | Decisão ou requisito | Opções e notas | Status |
| --- | --- | --- | --- |
| Escopo | Tarefas suportadas na v1 | Sugestão: SFT com LoRA/QLoRA; DPO e full FT depois | Decidido |
| Escopo | Modelos e tamanho máximo na v1 | Definir um limite inicial, ex.: modelos que cabem numa GPU; multi-GPU/FSDP na fase seguinte | Decidido |
| Escopo | Imagens de treino suportadas | PyTorch DLC e/ou HuggingFace DLC | Decidido |
| Escopo | Imagem de inferência para teste | Container LLM nativo (LMI/vLLM); merge do adapter LoRA ou carga do adapter no endpoint | Decidido |
| Escopo | Versão do SageMaker Python SDK | v3 (`ModelTrainer`), versão fixada no pacote | Decidido |
| Governança | Contas, regiões e VPC/subnets permitidas | Vem da política interna | Decidido |
| Governança | Instâncias de treino e inferência permitidas | As disponíveis na conta e na região default, com quota livre; `validate` e `doctor` checam a quota | Decidido |
| Governança | Tags obrigatórias | `iu-ai-engineer` = versão do pacote que criou o recurso, e project = nome do projeto | Decidido |
| Governança | Execution role | A role do permission set assumido no login da AWS CLI. Validar se o SageMaker consegue assumi-la (ver Riscos) | Decidido |
| Governança | Criptografia | Sem criptografia (KMS) na v1 | Decidido |
| Governança | Limites de custo e duração | Defaults: `max_run`, teto de custo por job e spot com checkpoint. Aparecem na confirmação, e o usuário aprova ou edita antes de cada run | Decidido |
| Auth | Métodos e passo a passo oficial | CLI profile e env vars; a doc interna vira a skill `aws-auth` | Decidido |
| Auth | Permissões mínimas do usuário | Lista que o `doctor` verifica | Decidido |
| Tracking | Bucket, layout e retenção dos runs | Bucket informado pelo usuário, com um default ainda a definir. Retenção dos runs a definir | Em discussão |
| Tracking | Intervalos de flush e polling | Ponto de partida a validar: flush a cada \~30 s, polling de 10 a 30 s | Decidido |
| Tracking | Métricas obrigatórias | loss, lr, grad\_norm, throughput, memória de GPU | Decidido |
| Tracking | boto3 disponível nas DLCs de treino | Necessário para o módulo de tracking copiado no `submit` | Decidido |
| Teste | TTL padrão e máximo do endpoint | 1 h de inatividade (padrão) e 8 h de vida no máximo | Decidido |
| Teste | Quem pode subir endpoints e quantos ao mesmo tempo | Qualquer usuário do projeto; o controle fica nas permissões da credencial da AWS CLI | Decidido |
| Distribuição | Nome do pacote | `iu-ai-engineer` (import `iu_ai_engineer`) | Decidido |
| Distribuição | Onde publicar o pacote | Publicação manual, feita fora do projeto | Decidido |
| Distribuição | Harnesses suportados | Claude Code, Devin CLI e OpenCode | Decidido |
| Distribuição | Proxy e certificados corporativos | Adiado: a v1 segue sem configuração de proxy, que entra depois | Decidido |
| UI | Gradio ou Streamlit na v1 | Gradio já tem chat pronto para o playground | Decidido |
| Telemetria | Coletar uso do CLI e do agente | Instrumentado com OpenTelemetry (OTEL), sem destino configurado por enquanto | Decidido |

## Insumos para as skills

As skills se alimentam de três grupos de fontes: doc pública da AWS, catálogos de imagens e conhecimento interno. O interno é o que diferencia o projeto e só vocês têm. Todo material público precisa ser normalizado para o SDK v3, porque o v3 tem breaking changes em relação ao v2 e parte da doc e dos blogs ainda usa `Estimator`.

**Fontes públicas**

| Fonte | O que extrair | Alimenta |
| --- | --- | --- |
| [SageMaker Python SDK v3 — docs](https://sagemaker.readthedocs.io/) | `ModelTrainer` e configs (`SourceCode`, `Compute`, `InputData`), distribuição, checkpoint | `sagemaker-training`, core |
| [Guia de migração v2 → v3](https://github.com/aws/sagemaker-python-sdk/blob/master/migration.md) | Mapa de APIs v2 → v3 para normalizar exemplos antigos | Pipeline de conhecimento, lint |
| [amazon-sagemaker-examples](https://github.com/aws/amazon-sagemaker-examples) e o [AGENTS.md](https://raw.githubusercontent.com/aws/amazon-sagemaker-examples/HEAD/AGENTS.md) do repo | Notebooks v3 de treino e fine-tuning de LLM; regras de geração de código v3 | Matriz de receitas, templates |
| [Available Deep Learning Containers Images](https://github.com/aws/deep-learning-containers/blob/master/available_images.md) | URIs, frameworks, versões, CUDA e Python por região | `image_catalog.json` |
| [DLC Framework Support Policy Table](https://docs.aws.amazon.com/deep-learning-containers/latest/devguide/dlc-framework-support-policy.html) | Versões com suporte e fim de patch | Filtro do catálogo |
| [Prebuilt SageMaker image support policy](https://docs.aws.amazon.com/sagemaker/latest/dg/pre-built-containers-support-policy.html) | Política de imagens, incluindo containers de hospedagem de LLM | `sagemaker-images`, `test-endpoint` |
| [Devin CLI — Skills](https://docs.devin.ai/cli/extensibility/skills) | Diretórios de skills, formato do `SKILL.md` e frontmatter | `skills install`, formato das skills |
| SageMaker Developer Guide (a coletar) | Treino distribuído, managed spot + checkpoints, warm pools, input modes (File/FastFile), VPC, variáveis de ambiente do container | References de `sagemaker-training` |
| Notas de release das DLCs PyTorch/HuggingFace e dos containers LLM de inferência (a coletar) | Versões de transformers, peft, trl e vLLM em cada imagem | Matriz de compatibilidade |
| Docs de PEFT e TRL (a coletar) | Hiperparâmetros e padrões de LoRA, QLoRA e SFT | Templates de `train.py` |

**Fontes internas**

Por enquanto seguimos sem as fontes internas; elas serão preenchidas depois. Até lá, as skills usam só as fontes públicas e deixam marcados os trechos que dependem de material interno.

| Fonte | O que extrair | Alimenta |
| --- | --- | --- |
| Política interna de uso da AWS | Regras objetivas: contas, regiões, instâncias, tags, KMS, VPC | Policies do core, `org-aws-policies` |
| Procedimento oficial de login (CLI e env vars) | Passo a passo por sistema operacional e erros comuns | `aws-auth`, `doctor` |
| Catálogo de contas, roles, VPC e subnets | Valores de configuração por time | Config do core |
| Jobs que já rodaram internamente (configs + logs) | O que funcionou: instância, imagem, hiperparâmetros | Templates, evals |
| Logs de jobs que falharam | Sintoma → causa → correção | `debug-training-job` |
| Pedidos reais dos cientistas | Como eles descrevem o que querem | Evals, árvore de decisão |

## Pipeline de conhecimento, catálogos e evals

O conhecimento é dividido em três níveis. As skills ficam curtas e curadas, os dados que mudam são gerados por script, e o resto vai para um corpus consultado sob demanda.

| Nível | Conteúdo | Como é mantido |
| --- | --- | --- |
| Skills curadas | Árvore de decisão, caminhos principais, templates | Revisão humana a cada release do pacote |
| Catálogos gerados | Imagens, versões de frameworks, instâncias e memória de GPU | Script agendado + PR automático |
| Corpus | Doc AWS e exemplos normalizados para v3 | Re-ingestão periódica; consultado via `iu-ai-engineer docs search` |

**Pipeline**

1. Fazer snapshot da doc e do repo de exemplos em `knowledge/sources/`, com a data e o commit registrados.
2. Normalizar para v3: descartar ou converter exemplos v2 usando o guia de migração. O lint rejeita qualquer import v2 restante.
3. Extrair de cada exemplo a matriz de receitas: tarefa, framework, imagem, instância, distribuição, input mode e hiperparâmetros.
4. Gerar rascunhos das references e dos templates com LLM a partir da matriz.
5. Revisão humana, cruzando com o que já rodou internamente.
6. Rodar os evals e publicar uma nova versão do pacote, com skills e catálogos atualizados juntos.

**Catálogo de imagens (`image_catalog.json`)**

- Origem: os JSONs de configuração do SDK v3 (os mesmos usados por `image_uris.retrieve`), cruzados com a lista de imagens disponíveis e a tabela de suporte das DLCs.
- Campos: framework, versão, Python, CUDA, escopo (treino ou inferência), famílias de instância, regiões, status de suporte, e versões de torch/transformers/peft/trl/vLLM embarcadas.
- Entram só versões com suporte ativo que também estejam na allow-list interna.
- Uso: `iu-ai-engineer images resolve` escolhe a versão mais recente compatível quando o usuário não especifica. O validador do core rejeita qualquer URI fora do catálogo.

**Evals**

- Um conjunto de \~30 pedidos reais, cada um com o `job.yaml` esperado e o motivo de cada escolha.
- Rodam a cada mudança de skill, template ou catálogo, e em cada harness suportado (Claude Code, Devin CLI e OpenCode). É o que pega regressões quando a AWS publica imagens novas.
- Métricas: job válido na primeira tentativa, imagem correta, instância adequada e zero violações de política.

## Roadmap

&#91;embedded content: roadmap · 5 fases e seus gates\]

O tracking via S3 vem antes da UI porque é o caminho mais arriscado. Depois da F4 entram DPO e full fine-tuning, multi-GPU, mais templates, outros harnesses e, se houver demanda, um agente próprio dentro do studio.

Depois da F4 entra a **F5 · Submissão pelo studio**: o cientista escolhe um job.yaml existente, edita na tela, as mudanças são gravadas de volta no arquivo, revisa o plano e submete. Canal model do cache: modo File até \~10 GB e FastFile acima, limite configurável e a medir na F1 com um modelo de 7B.

F0 a F3 estão concluídas (F3 em 05/12/2026). A última fase é a **F6 · ML clássico** (decidida em 04/12/2026): XGBoost primeiro, depois scikit-learn e LightGBM, reaproveitando plano, ok com hash, limites de custo, tracking, studio e dataset local; mudam o `task` (famílias por algoritmo), as imagens (containers nativos em CPU), o template e o dimensionamento. Até lá, pedidos de ML clássico recebem "ainda não suportado".

## Riscos e mitigações

Os riscos maiores estão fora do código: credenciais, quotas, custo de endpoints esquecidos e a variedade de harnesses.

| Risco | Impacto | Mitigação |
| --- | --- | --- |
| Usuários sem saber configurar credenciais | Adoção trava no primeiro passo | `doctor` + skill `aws-auth` + tela de onboarding no studio com o mesmo texto |
| Endpoint de teste esquecido ligado | Custo alto de GPU | TTL obrigatório + reaper na AWS, independente do laptop |
| Quota de GPU insuficiente para treino e teste | Jobs na fila ou falhando | `doctor` checa quotas; limite de endpoints simultâneos por usuário |
| Agente gerar código do SDK v2 ou versão de imagem inventada | Jobs quebrados, perda de confiança | Lint de imports v2, `images resolve` obrigatório, validador rejeita URI fora do catálogo |
| Skills se comportarem diferente entre harnesses | Fluxo funciona num harness e falha em outro | Skills no formato padrão de `SKILL.md`, sem recursos específicos de um harness; evals rodando nos três |
| Agente pular a confirmação antes de `--yes` | Job ou endpoint criado sem ok explícito | Política e teto de custo no core; aprovação de shell do harness; avaliar hooks onde o harness suportar |
| Catálogo desatualizado após novas DLCs | Sugestões com imagens antigas ou sem suporte | Geração agendada + evals no PR |
| Proxy e certificados corporativos | uv, boto3 ou downloads falham no desktop | Adiado na v1; testar nos três sistemas quando o proxy for configurado |
| Escopo explodir com a variedade de configurações | v1 nunca sai | Caminhos principais fechados; o resto recebe "ainda não suportado" |
| Role do permission set usada como execution role | O job não sobe se o SageMaker não conseguir assumir a role: roles de permission set do IAM Identity Center costumam confiar só no provedor SAML | Validar na F0; se não funcionar, usar uma execution role dedicada que o permission set possa passar (iam:PassRole) |
| Skills duplicadas no OpenCode | O agente vê duas cópias de cada skill | Validar no protótipo do skills install e ajustar os diretórios de destino |

## Próximos passos

As primeiras semanas servem para destravar as dependências externas e provar o caminho mais arriscado, o tracking via S3, antes de investir em UI.

- [ ] Levantar a política de uso da AWS e a região default de cada conta
- [ ] Obter o procedimento oficial de login e a lista de permissões mínimas, e validar se o SageMaker consegue assumir a role do permission set
- [ ] Definir o bucket default e a retenção dos runs
- [ ] Fechar o escopo da v1: tarefas, tamanho de modelo, imagens de treino e de inferência
- [ ] Fazer o snapshot do repo de exemplos e da doc do SDK v3 e montar a matriz de receitas
- [ ] Escrever o `build_catalog.py` e gerar a primeira versão do `image_catalog.json`
- [ ] Spike: job LoRA mínimo com `iu_ai_engineer.tracking` gravando chunks no S3 e um poller local ingerindo no MLflow SQLite
- [ ] Protótipo do `skills install` gravando no Claude Code, Devin CLI e OpenCode, sem duplicar skills
- [ ] Coletar de 20 a 30 pedidos reais de cientistas para os evals
- [ ] Escrever a primeira versão da skill `aws-auth` a partir da doc interna
