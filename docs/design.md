# iu-ai-engineer — Design do Projeto (v2)

> Cópia versionada do doc de design (27/11/2026). Itens adiados e pendentes estão em [`../TODO.md`](../TODO.md).

## Visão geral

O `iu-ai-engineer` é um único pacote Python que leva um agente MLOps (como skills para o harness que o cientista já usa) e um app local, o `iu-ai-engineer studio`. Com ele, cientistas de dados e engenheiros de machine learning criam, acompanham e testam fine-tunings de LLM no SageMaker Training Job sem passar pelo console da AWS.

**Problema.** Configurar um training job tem opções demais e é manual. Acompanhar o treino pela AWS é ruim. Testar o modelo exige montar um endpoint à mão.

**Público.** Cientistas de dados e engenheiros de machine learning, inclusive quem tem pouca familiaridade com AWS e com o login por credenciais.

**Princípios de design**

1. O repo do cientista é a fonte de verdade: `job.yaml` + scripts versionados em git.
2. Toda ação na AWS passa por um core determinístico. O agente, o CLI e o studio são só interfaces.
3. A política de verdade fica no core e no IAM, não no prompt. As skills orientam, mas não são a barreira.
4. Na v1, só imagens nativas da AWS (DLCs). Versões vêm de um catálogo gerado, nunca da memória do modelo.
5. O tracking é local: o job grava métricas no S3, e o studio ingere num MLflow local com SQLite. O MLflow gerenciado do SageMaker não é usado.
6. O setup do usuário é instalar um pacote e adicionar as skills ao harness. Docker e configuração de MCP não são obrigatórios.

## Arquitetura

```mermaid
flowchart TB
  subgraph Maquina["Máquina do cientista (macOS, Linux ou Windows)"]
    H["Harness + skills<br/>Claude Code, Devin CLI, OpenCode<br/>agente roda o CLI (--json)"]
    P["Pacote iu-ai-engineer<br/>core: valida, submete, testa<br/>CLI (+ MCP opcional)<br/>studio: UI e poller<br/>MLflow local (SQLite)"]
    R["Repo do cientista<br/>job.yaml + train.py"]
    H -->|CLI| P
    P -->|lê| R
  end
  subgraph AWS["Conta AWS"]
    J["Training Job<br/>DLC nativa + módulo de tracking"]
    S["S3 tracking<br/>runs/&lt;job&gt;/"]
    E["Endpoint de teste<br/>imagem LLM nativa, TTL"]
    RP["Reaper<br/>EventBridge + Lambda"]
    J -->|grava chunks| S
    RP -->|apaga após TTL| E
  end
  P -->|submete| J
  S -->|polling| P
  P -->|deploy e invoke| E
```

O agente e o studio nunca chamam a AWS diretamente: tudo passa pelo pacote. O job só escreve no S3, os logs vêm do CloudWatch, e o reaper apaga endpoints vencidos mesmo com o laptop fechado.

## Como o pacote é usado

**Setup (uma vez por máquina)**

```
uv tool install iu-ai-engineer     # instalação manual a partir do índice interno
iu-ai-engineer skills install      # copia as skills para o(s) harness(es) detectado(s)
iu-ai-engineer doctor              # confere credenciais, região e permissões
```

| Modo | Quem usa | Como | Para quê |
| --- | --- | --- | --- |
| Agente no harness (principal) | Todo cientista | Conversa com o agente; as skills orientam e o agente roda o CLI | Criar, validar, submeter e depurar jobs |
| CLI direto | Quem já domina o fluxo, ou CI | `iu-ai-engineer validate`, `submit`, `status`... | Repetir jobs, automatizar |
| Studio | Todo cientista | `iu-ai-engineer studio` abre a UI local | Acompanhar métricas, comparar runs, testar o modelo |

**Por que as skills chamam o CLI e não um MCP server**

- **Setup menor.** Qualquer harness com shell roda o CLI; não há MCP para configurar em cada um.
- **Uma versão só.** As skills vêm dentro do pacote; o `skills install` copia e atualiza.
- **Saída pensada para o agente.** Todo comando aceita `--json`.
- **MCP continua disponível** via `iu-ai-engineer mcp`, como opcional.

**Segurança sem hooks**

- O core valida a política em todo `submit` e `deploy`. IAM/SCP são a última barreira.
- Sem `--yes`, comandos com custo só mostram o plano, o custo estimado e os limites default (duração máxima, teto de custo, spot), que o cientista pode aprovar ou editar.
- A permissão de shell do harness também pede aprovação antes de rodar comandos.

**Plano antes de executar.** Todo comando com custo gera primeiro um *plano* (o que hoje é o
`--dry-run` do spike): identidade, bucket, role, imagem, instância, custo estimado, limites, tags,
origem do modelo e status do cache, além da **configuração completa do treino** (dataset, tarefa,
todos os hiperparâmetros). O mesmo plano alimenta a pré-confirmação no CLI, o resumo que o agente
mostra antes de pedir o ok e a tela de revisão do studio.

- Toda edição vai para o `job.yaml`: o agente edita o arquivo, o CLI aceita `--set chave=valor`
  (que grava no arquivo) e o studio grava de volta antes de submeter.
- O plano destaca o que mudou em relação ao default do template e ao último run do projeto.
- O plano tem um hash: o `submit --yes` só executa se o `job.yaml` ainda bate com o plano revisado.

**O job não instala nada.** No `submit`, o core copia o módulo de tracking para o `source_dir` do job (como `iu_tracking`). Ele depende só da stdlib e do boto3.

**Atualização:** `uv tool upgrade iu-ai-engineer` e `iu-ai-engineer skills install` de novo. O `doctor` avisa quando as skills estão numa versão diferente da do CLI.

## Fluxos principais

**1. Onboarding e autenticação**

1. Instalar o pacote e rodar `iu-ai-engineer skills install`.
2. Rodar `iu-ai-engineer doctor`: origem da credencial (env ou profile), conta, role, região e expiração.
3. Se falhar, a skill `aws-auth` guia o passo a passo. O agente nunca pede chaves no chat.

**2. Criar e submeter um job**

1. O cientista descreve o objetivo ao agente.
2. A skill `sagemaker-training` conduz a árvore de decisão: tarefa, modelo, instância, dados, custo.
3. O agente roda `iu-ai-engineer init`, ajusta `job.yaml` e `train.py`, e resolve a imagem com `images resolve`.
4. `validate` e `estimate` rodam no core.
5. O agente mostra plano, custo e limites default; o cientista aprova ou edita; o agente roda `submit --yes`.

**3. Acompanhar o treino**

1. `iu-ai-engineer studio` lista os jobs via `ListTrainingJobs`, filtrando pelas tags.
2. O poller lê os chunks novos no S3 e ingere no MLflow local.
3. A UI mostra status, métricas ao vivo, logs do CloudWatch e o heartbeat.

**4. Testar o modelo**

1. O core sobe um endpoint com imagem de inferência nativa e TTL (padrão: 1 h de inatividade; máximo: 8 h de vida).
2. O playground envia prompts com `invoke_endpoint`; cada prompt e resposta é registrado no run.
3. O reaper apaga o endpoint após 1 h sem invocações ou 8 h de vida.

## Contrato de tracking em S3

```
s3://<bucket-tracking>/runs/<training-job-name>/
  params.json               # config, hiperparâmetros, imagem, git sha
  status.json               # step, epoch, fase, último heartbeat (sobrescrito)
  metrics/00000001.jsonl    # chunks imutáveis, numerados com zero à esquerda
  eval/summary.json         # métricas finais de avaliação
  samples/generations.jsonl # exemplos de geração pós-treino
  _DONE                     # marcador de fim (sucesso ou falha)
```

O bucket é informado pelo usuário (`--bucket`, `job.yaml` ou `IU_AI_ENGINEER_TRACKING_BUCKET`) e terá um default (TODO). Sem criptografia KMS na v1.

Linha de cada chunk:

```
{"step": 120, "epoch": 0.4, "ts": "2026-11-26T12:00:00Z", "metrics": {"train/loss": 1.23}}
```

- Polling com `ListObjectsV2` + `StartAfter` = último chunk lido.
- Estado do job via `DescribeTrainingJob`; `status.json` detecta job travado.
- Ingestão no MLflow local via `log_batch`, com cursor por run.
- O job roda com a role do permission set do usuário, que precisa de escrita em `runs/`.

## Origem do modelo e cache central

O `base_model` do `job.yaml` aceita um ID do Hugging Face Hub (`org/nome`) ou uma URI `s3://`.
Para modelos do Hub, o padrão é usar o **cache central** em `models/`, no mesmo bucket do projeto,
para não baixar o mesmo modelo a cada run.

```
s3://<bucket>/
  runs/        tracking dos jobs
  datasets/    datasets
  models/      cache central de modelos (só a execution role escreve)
    huggingface/<org>/<modelo>/<commit-sha>/
      config.json, *.safetensors, tokenizer...
      _COMPLETE   manifesto, gravado por último
  sagemaker/   código e saídas do SDK
```

Fluxo do `submit` para um modelo do Hub:

1. Resolve a `base_model_revision` (default `main`) para o commit atual no Hub.
2. Procura `models/huggingface/<org>/<modelo>/<commit>/_COMPLETE`.
3. **Cache hit:** o modelo entra no treino como canal de entrada `model`; o script carrega de
   `/opt/ml/input/data/model`.
4. **Cache miss:** roda antes um **job de cache**: training job em CPU (`ml.m5.xlarge`) que baixa
   do Hub só os arquivos necessários (safetensors, config, tokenizer; `.bin` só se não houver
   safetensors), grava em `models/` e grava o `_COMPLETE` por último. Depois, segue como cache hit.

Regras do cache:

- A chave é o commit, não só o nome: um modelo atualizado no Hub nunca é confundido com a versão antiga.
- Prefixo sem `_COMPLETE` = cache miss (um job de cache que falhou no meio não é usado).
- O download acontece dentro da AWS, nunca no laptop.
- `iu-ai-engineer models cache <modelo>` pré-carrega modelos; `models list` lista o cache.
- Com `use_model_cache: false`, o treino baixa direto do Hub (útil para testes pontuais).
- Canal `model` em modo File até ~10 GB (modelos até ~3–5B em bf16) e FastFile acima, com o
  limite configurável. Regra prática a medir na F1 com um modelo de 7B.

## Camada do agente

| Harness | Onde ficam as skills globais | Status |
| --- | --- | --- |
| Claude Code | `~/.claude/skills/<nome>/SKILL.md` | Confirmado |
| Devin CLI | `~/.config/devin/skills/` ou `~/.agents/skills/` | Confirmado |
| OpenCode | `~/.config/opencode/skills/`; também lê `~/.claude/skills/` e `~/.agents/skills/` | Confirmado |

O `skills install` detecta os harnesses instalados e grava no menor conjunto de pastas em que **cada harness lê as skills exatamente uma vez**. Como o OpenCode lê três pastas, gravar em todas faria ele ver cada skill em dobro.

| Harnesses detectados | Onde o `skills install` grava |
| --- | --- |
| Claude Code + OpenCode | `~/.claude/skills` |
| Só OpenCode | `~/.config/opencode/skills` |
| Devin CLI (com ou sem OpenCode) | `~/.agents/skills` |
| Os três | `~/.claude/skills` + `~/.config/devin/skills` |

Se houver cópias antigas das skills numa pasta fora do plano, o comando avisa e mostra como remover. O harness de teste do projeto é o OpenCode, com um modelo local via Ollama.

| Skill | O que cobre |
| --- | --- |
| `aws-auth` | Login por profile da AWS CLI ou env vars, precedência, expiração, região |
| `sagemaker-training` | Árvore de decisão e templates de `job.yaml`/`train.py` |
| `sagemaker-images` | Resolver imagem e checar compatibilidade do `requirements.txt` |
| `debug-training-job` | OOM, NCCL, quota, permissão, dados |
| `test-endpoint` | Endpoint temporário, TTL, teardown |
| `org-aws-policies` | Regras aplicadas pelo core e o motivo de cada uma |

## Decisões

| Área | Decisão | Status |
| --- | --- | --- |
| Escopo | SFT com LoRA/QLoRA na v1; DPO e full FT depois | Decidido |
| Escopo | Modelos que cabem numa GPU; multi-GPU/FSDP depois | Decidido |
| Escopo | PyTorch DLC e/ou HuggingFace DLC para treino; container LLM nativo para inferência | Decidido |
| Escopo | SageMaker Python SDK v3 (`ModelTrainer`), versão fixada | Decidido |
| Governança | Instâncias: as disponíveis na conta e na região default, com quota livre | Decidido |
| Governança | Tags: `iu-ai-engineer=<versão do pacote>` e `project=<nome do projeto>` | Decidido |
| Governança | Execution role: a do permission set do login da AWS CLI (validar se o SageMaker consegue assumi-la) | Decidido |
| Governança | Sem criptografia (KMS) na v1 | Decidido |
| Governança | Limites default (`max_run`, teto de custo, spot), editáveis antes de cada run | Decidido |
| Tracking | Bucket informado pelo usuário; default e retenção a definir | Em discussão |
| Modelos | `base_model` aceita ID do Hub ou URI `s3://` | Decidido |
| Modelos | Cache central em `models/` no mesmo bucket, chaveado pelo commit; padrão para modelos do Hub | Decidido |
| Modelos | Cache miss resolvido por um job de cache dedicado (training job em CPU), nunca no laptop | Decidido |
| Tracking | Flush ~30 s, polling 10–30 s; métricas loss, lr, grad_norm, throughput, memória de GPU | Decidido |
| Teste | TTL 1 h de inatividade, 8 h no máximo | Decidido |
| Teste | Qualquer usuário do projeto; controle pelas permissões da AWS CLI | Decidido |
| Distribuição | Nome `iu-ai-engineer`; publicação manual | Decidido |
| Distribuição | Harnesses: Claude Code, Devin CLI e OpenCode | Decidido |
| Distribuição | Proxy e certificados: adiado | Decidido |
| UI | Gradio na v1 | Decidido |
| Telemetria | OpenTelemetry instrumentado, sem destino por enquanto | Decidido |

## Insumos para as skills

Fontes públicas: [SDK v3](https://sagemaker.readthedocs.io/), [migração v2 → v3](https://github.com/aws/sagemaker-python-sdk/blob/master/migration.md), [amazon-sagemaker-examples](https://github.com/aws/amazon-sagemaker-examples), [DLCs disponíveis](https://github.com/aws/deep-learning-containers/blob/master/available_images.md), [suporte das DLCs](https://docs.aws.amazon.com/deep-learning-containers/latest/devguide/dlc-framework-support-policy.html), [Devin CLI skills](https://docs.devin.ai/cli/extensibility/skills), [OpenCode skills](https://opencode.ai/docs/skills).

Fontes internas: por enquanto seguimos sem elas; serão preenchidas depois (TODO).

## Roadmap

```mermaid
flowchart TB
  F0["F0 · Fundações<br/>validar execution role, bucket default, snapshot de docs, spike de tracking"]
  G0{{"Gate: métricas aparecem ao vivo no spike"}}
  F1["F1 · Core + tracking<br/>schema, policies, ModelTrainer, submit/status/logs, doctor"]
  G1{{"Gate: job LoRA submetido pelo CLI e acompanhado via S3"}}
  F2["F2 · Skills do agente<br/>skills + skills install, catálogo de imagens, template LoRA, evals"]
  G2{{"Gate: evals nos três harnesses + piloto"}}
  F3["F3 · Studio (leitura)<br/>jobs, métricas ao vivo, logs, comparação de runs"]
  G3{{"Gate: treino acompanhado sem o console da AWS"}}
  F4["F4 · Playground<br/>endpoint com TTL, reaper, chat de teste"]
  G4{{"Gate: nenhum endpoint vivo após o TTL"}}
  F5["F5 · Submissão pelo studio<br/>edita um job.yaml existente, grava de volta, revisa o plano e submete"]
  F0 --> G0 --> F1 --> G1 --> F2 --> G2 --> F3 --> G3 --> F4 --> G4 --> F5
```

## Riscos

| Risco | Mitigação |
| --- | --- |
| Usuários sem saber configurar credenciais | `doctor` + skill `aws-auth` |
| Endpoint esquecido ligado | TTL obrigatório + reaper na AWS |
| Quota de GPU insuficiente | `doctor`/`validate` checam quota |
| Agente gerar código v2 ou imagem inventada | Lint de imports v2, `images resolve` obrigatório, catálogo no validate |
| Skills diferentes entre harnesses | `SKILL.md` padrão; evals nos três |
| Agente pular a confirmação antes de `--yes` | Política e teto de custo no core; aprovação de shell do harness |
| Role do permission set como execution role | Validar na F0; fallback: role dedicada + `iam:PassRole` |
| Skills duplicadas no OpenCode | `skills install` grava no menor conjunto de pastas sem duplicação |
| Conta da empresa diferente da conta de teste (SCPs, KMS, VPC, proxy) | Teste final na conta da empresa; riscos listados por fase em `TODO.md` |
