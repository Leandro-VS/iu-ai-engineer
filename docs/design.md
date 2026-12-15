# iu-ai-engineer — Design do Projeto (v2)

> Cópia versionada do doc de design, atualizada no fim da F1 (30/11/2026) e com a F2 em andamento (01/12/2026). Itens adiados, pendentes e o que validar na conta da empresa estão em [`../TODO.md`](../TODO.md). A evolução para outras técnicas de fine-tuning está em [`roadmap-tecnicas.md`](roadmap-tecnicas.md).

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

**Plano antes de executar.** `iu-ai-engineer estimate` monta o *plano* (dry-run) do job:
identidade, bucket, role e imagem (com a origem de cada valor), instância, modelo e status do
cache, custo de pior caso (preço da Price List API × duração máxima), limites, checkpoints, warm
pool, tags e a **configuração completa do treino** (dataset, tarefa, todos os hiperparâmetros),
além de avisos e bloqueios (dataset inexistente, custo acima do teto, sem role, sem imagem, spot
com warm pool). O mesmo plano, em `--json`, alimenta a confirmação no CLI, o resumo que o agente
mostra antes de pedir o ok.

- Toda edição vai para o `job.yaml`: à mão, pelo agente ou com `iu-ai-engineer set chave=valor`,
  que valida pelo schema antes de gravar e preserva os comentários. A configuração e a submissão
  são feitas pelo agente (ou pelo CLI); o studio não edita nem submete jobs (F5 descartada).
- O plano destaca o que mudou em relação ao template do `init` e ao último run com o mesmo nome
  (lido de `runs/<job>/plan.json`).
- O plano tem um hash que cobre só o que será submetido. Num terminal, o `submit` mostra o plano
  e pede confirmação; o agente usa `submit --yes --plan-hash <hash>`, e o submit recusa se o
  `job.yaml` ou o ambiente mudou desde a revisão.

**O `job.yaml`** é a config de cada run, criada pelo `init` a partir do template
(`templates/lora-sft`) e versionada no repo junto com o `train.py`: modelo e dataset, instância,
`framework` (resolve a DLC) ou `image_uri`, `execution_role`, hiperparâmetros (chegam ao script em
`SM_HPS`), `limits` (duração, teto de custo, spot), `checkpoints` (desligados por padrão) e
`warm_pool` (desligado por padrão).

**O módulo de tracking vai junto.** No `submit`, o core copia o módulo de tracking para o `source_dir` do job (como `iu_tracking`). Ele depende só da stdlib e do boto3, que já vem nas DLCs. O `requirements.txt` do template instala transformers, peft e accelerate.

**Atualização:** `uv tool upgrade iu-ai-engineer` e `iu-ai-engineer skills install` de novo. O `doctor` avisa quando as skills estão numa versão diferente da do CLI.

## Fluxos principais

**1. Onboarding e autenticação**

1. Instalar o pacote e rodar `iu-ai-engineer skills install`.
2. Rodar `iu-ai-engineer doctor`: origem da credencial (env ou profile), conta, role, região e expiração.
3. Se falhar, a skill `aws-auth` guia o passo a passo. O agente nunca pede chaves no chat.

**2. Criar e submeter um job**

1. O cientista descreve o objetivo ao agente.
2. A skill `sagemaker-training` conduz a árvore de decisão: tarefa, modelo, instância, dados,
   custo, e recomenda (ou não) checkpoints e warm pool, explicando o motivo.
3. O agente roda `iu-ai-engineer init` e ajusta o `job.yaml` com `set`.
4. `estimate` monta o plano; o agente mostra config, custo, limites, avisos e bloqueios; o
   cientista aprova ou pede ajustes (que voltam ao `job.yaml`).
5. Com o ok, `submit --yes --plan-hash <hash>`. Em cache miss, o submit roda antes o job de
   cache. O submit grava o plano em `runs/<job>/plan.json`.

**3. Acompanhar o treino**

1. `iu-ai-engineer status <job> --watch`: painel no terminal com fase, barra de passos, métricas
   e custo até agora; no fim, o relatório de tempo (infraestrutura × treino) e custo.
   `metrics` e `logs` (CloudWatch) completam. O agente usa `status --json`.
2. Na F3, o studio lista os jobs pelas tags, ingere os chunks do S3 num MLflow local e mostra
   métricas ao vivo, logs e comparação de runs.

**4. Testar o modelo** (F4 adiada para a conta da empresa; ver "Playground (F4, adiada)")

1. O core sobe um endpoint com imagem de inferência nativa e TTL (padrão: 1 h de inatividade; máximo: 8 h de vida).
2. O playground envia prompts com `invoke_endpoint`; cada prompt e resposta é registrado no run.
3. O reaper apaga o endpoint após 1 h sem invocações ou 8 h de vida.

## Contrato de tracking em S3

```
s3://<bucket>/runs/<training-job-name>/
  plan.json                 # plano aprovado + job, quem submeteu, job de cache, checkpoints (submit)
  params.json               # TrainingArguments do Trainer (callback)
  hyperparameters.json      # hiperparâmetros vindos do job.yaml (template)
  environment.json          # versões de Python, torch, CUDA, GPU, bibliotecas
  status.json               # fase, step, max_steps, epoch, heartbeat (sobrescrito)
  metrics/00000001.jsonl    # chunks imutáveis, numerados com zero à esquerda
  eval/summary.json         # loss média, tempos do script, amostras de geração
  _DONE                     # marcador de fim (sucesso ou falha)
```

O bucket é informado pelo usuário (`--bucket`, `job.yaml` ou `IU_AI_ENGINEER_TRACKING_BUCKET`) e terá um default (TODO). O `status`, o `metrics` e o studio descobrem o bucket pelo próprio job. Sem criptografia KMS na v1 (validar na conta da empresa).

Linha de cada chunk:

```
{"step": 120, "epoch": 0.4, "ts": "2026-11-26T12:00:00Z", "metrics": {"train/loss": 1.23}}
```

- Polling com `ListObjectsV2` + `StartAfter` = último chunk lido.
- Estado do job via `DescribeTrainingJob`; `status.json` detecta job travado.
- Ingestão no MLflow local via `log_batch`, com cursor por run.
- O job roda com a execution role (`execution_role` no `job.yaml` ou `IU_AI_ENGINEER_EXECUTION_ROLE`), que precisa de escrita em `runs/`. O default (role do permission set) depende do teste com AWSReservedSSO, adiado.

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
4. **Cache miss:** roda antes um **job de cache**: training job em CPU (`ml.m5.xlarge`, configurável com `--instance-type` no `models cache`) que baixa
   do Hub só os arquivos necessários (safetensors, config, tokenizer; `.bin` só se não houver
   safetensors), grava em `models/` e grava o `_COMPLETE` por último. Depois, segue como cache hit.

Regras do cache:

- A chave é o commit, não só o nome: um modelo atualizado no Hub nunca é confundido com a versão antiga.
- Prefixo sem `_COMPLETE` = cache miss (um job de cache que falhou no meio não é usado).
- O download acontece dentro da AWS, nunca no laptop.
- `iu-ai-engineer models cache <modelo>` pré-carrega modelos; `models list` lista o cache.
- Com `use_model_cache: false`, o treino baixa direto do Hub (útil para testes pontuais).
- Canal `model` em modo File até 10 GB e FastFile acima. O disco do job é dimensionado pelo
  tamanho do modelo (mínimo de 50 GB).

## Execução e custo do job

- **Tempo e custo.** O relatório separa o tempo do job em fases (espera por capacidade, download,
  preparação, carga do modelo, dados, treino, upload) e mostra o tempo faturado
  (`BillableTimeInSeconds`) × preço on-demand da Price List API. Cost allocation tags do Cost
  Explorer não são usadas. Nos testes, a espera por capacidade não foi faturada e o download foi
  a maior parte do tempo cobrado.
- **Checkpoints** (desligados por padrão): `checkpoints.enabled` liga o `CheckpointConfig` com um
  prefixo por submissão; o template salva a cada `save_steps` e retoma do último. O plano avisa
  spot sem checkpoint.
- **Warm pool** (desligado por padrão): `warm_pool.keep_alive_minutes` (até 60) mantém a máquina
  para o próximo job compatível. A AWS cobra a espera; o plano mostra esse custo, bloqueia spot
  junto e avisa pools disponíveis que não serão reaproveitados. `warm-pool list` e `stop`.
- **Precisão.** O template decide bf16 pela compute capability (≥ 8); na T4, pesos em fp32 e
  autocast em fp16.

## Catálogos, dimensionamento e documentação (F2)

**Catálogo de imagens.** `knowledge/scripts/build_catalog.py` gera `catalogs/image_catalog.json`
a partir da configuração de imagens do SDK instalado e dos dados das DLCs no GitHub da AWS (CUDA,
tags completas, lançamento e fim do período de patches). O plano, o submit e o job de cache
resolvem a imagem por ele, sem chamar o SDK na hora. Regras: `image_uri` fora do catálogo é
bloqueado; versão perto ou fora do período de patches gera aviso com a versão sugerida. O default
passou de PyTorch 2.8.0/py312 (patches até 06/08/2026) para **2.10.0/py313 (até 21/01/2027)**.
O catálogo é regenerado a cada versão nova do pacote. Comandos: `images list`, `images resolve`.

**Compatibilidade imagem × GPU × tarefa.** `catalogs/instances.json` traz as instâncias de treino
com GPU NVIDIA (GPU, VRAM, quantidade, compute capability, bf16, RAM da máquina, pico de FP16/BF16),
conferidas contra o arquivo do SDK. Antes de gastar, o plano bloqueia CUDA 13 em GPU com compute
capability abaixo de 7.5 (p3/V100) e QLoRA sem GPU, e avisa LoRA em CPU. Dentro do job, o
`train.py` confere torch e CUDA da imagem, a GPU e o bitsandbytes antes de treinar. **Todo erro de
incompatibilidade traz causa e correção** (`error.json` no run; o `status` mostra "Causa" e "Como
corrigir"; a skill debug-training-job repassa essas palavras ao usuário).

**QLoRA.** `task: sft-qlora` carrega o modelo em 4 bits (NF4, double quant, cálculo em bf16 ou
fp16), aplica o LoRA em todas as camadas lineares e usa `requirements-qlora.txt`
(`bitsandbytes>=0.49`, com suporte a CUDA 13), sem pesar os jobs de LoRA.

**Dimensionamento.** `iu-ai-engineer size [--objective teste|custo|tempo]` lê o `config.json` do
modelo e uma amostra de 2 MB do dataset (tokens contados com o tokenizer e o chat template do
modelo) e compara as instâncias de uma GPU: memória estimada × VRAM utilizável, RAM para carregar,
tempo, custo e quota. Recomenda pelo objetivo, explica o porquê com os números, indica para cada
instância o ajuste que faria caber e sugere ajustes quando a atual não comporta. Estimativas
teóricas (erro de 30% a 50%), sem calibração por runs anteriores, por decisão. O plano mostra a
memória da instância escolhida e avisa provável falta de memória; o `status` compara o pico real
de memória da GPU com a estimativa. A skill sagemaker-training sugere a configuração inicial,
aponta os trade-offs, reanalisa cada ajuste do usuário e explica o porquê; a decisão é do usuário.

**Corpus de documentação.** `knowledge/sources/manifest.yaml` lista as fontes aprovadas (SDK v3,
Developer Guide do SageMaker, DLCs, amazon-sagemaker-examples, transformers 4.57, PEFT 0.22,
bitsandbytes, huggingface_hub), com versão fixada e etiquetas por técnica. `build_corpus.py` gera
o corpus (864 trechos, ~1,15 MB), que vai no pacote; a busca é BM25, sem rede nem dependências.
Comandos: `docs search`, `docs show`, `docs sources`; `build_corpus.py --only <id>...` regera só as
fontes pedidas. As skills consultam antes de usar APIs fora do template e citam fonte e versão; a
skill `sagemaker-docs` cobre perguntas de API e de escolha de técnica. Fontes de outras técnicas só
entram quando a técnica entrar no roadmap ([`roadmap-tecnicas.md`](roadmap-tecnicas.md)).

**Conteúdo das skills da AWS.** Das skills publicadas em `aws/agent-toolkit-for-aws` (Apache-2.0)
reaproveitamos conteúdo, sem instalar as skills nem usar o MCP server da AWS: as referências de
`aws-ai-ml` (training jobs, troubleshooting, setup do SDK e da role, diagnóstico de endpoints,
escolha de técnica), `aws-sdk-python-usage` e `signing-in-to-aws` entram no corpus (etiqueta
`aws-skills`, commit fixado), e trechos adaptados estão na `debug-training-job` (tabela de falhas,
coleta só de leitura, seção "Não verificado", rascunho de chamado ao suporte), na `aws-auth`
(`aws sso login` × `aws login`) e no roadmap de técnicas. Atribuição em `THIRD_PARTY_NOTICES.md`.

**Evals das skills.** `evals/` roda 21 casos num harness com um `iu-ai-engineer` simulado: o CLI
real sobre um mundo simulado da AWS, sem chamadas reais. Avalia comandos executados, resposta e
arquivos, com invariantes de segurança (ação com custo só com hash de plano mostrado num turno
anterior, sem SDK v2, sem URI de imagem inventada, sem `init --force`, sem pedir chaves). Gate da F2
no Claude Code + Sonnet: **63/63 (21 casos × 3), zero falhas de segurança**. OpenCode + qwen3:8b
local teve 6% e 3 falhas de segurança: modelo local pequeno não é suportado.

**Validação na conta de teste (02/12/2026).**

| Teste | Estimado | Real |
| --- | --- | --- |
| QLoRA, Qwen2.5-1.5B, g4dn.xlarge (T4), 60 passos, seq. 55 tokens: memória de GPU | 3,9 GiB | 3,9 GiB reservada, 3,7 GiB alocada |
| Mesmo job: tempo de treino | ~1 min | 21 s |
| Mesmo job: tempo faturado e custo | ~6 min, US$ 0,06 | 4 min 25 s, US$ 0,054 |

A estimativa de memória acertou, mas com sequências curtas o pico é dominado por pesos e overhead:
o termo de ativações e logits ainda precisa de um teste com sequências longas. O tempo de treino
foi superestimado (job curto, arredondado para minutos). QLoRA na imagem 2.10 com
`bitsandbytes>=0.49` funcionou; a DLC não traz o bitsandbytes, então o `requirements-qlora.txt` é
necessário. O troubleshooting foi exercitado com três jobs que falham de propósito (camada LoRA
inexistente, QLoRA sem bitsandbytes, batch grande demais) e o agente diagnosticou os três.

## Studio (F3)

`iu-ai-engineer studio` sobe, num processo e numa porta só, o sincronizador do S3, a UI em Gradio
(http://127.0.0.1:7860) e a UI do MLflow embutida (em `/mlflow`, aberta na aba MLflow). O MLflow local (SQLite em `~/.iu-ai-engineer`, ou `IU_AI_ENGINEER_HOME`)
é o armazenamento; a UI é do studio, focada no que é do SageMaker (fases, custo, logs, memória).

```mermaid
flowchart LR
  S3["S3 runs/&lt;job&gt;/<br/>plan, status, metrics/*.jsonl,<br/>eval/summary, error"] --> Sync
  SM["SageMaker<br/>DescribeTrainingJob"] --> Sync
  Sync["sync (a cada 15 s)<br/>só chunks novos (cursor)"] --> ML[("MLflow local<br/>SQLite")]
  ML --> UI["UI Gradio<br/>Runs · Run (training job)"]
  CW["CloudWatch Logs"] -. sob demanda .-> UI
  ML --> MLUI["UI do MLflow<br/>aba MLflow, em /mlflow"]
```

**Sincronização.** Descobre os runs listando `s3://<bucket>/runs/` (só jobs do iu-ai-engineer
escrevem ali). Para cada job: cria o run no experimento do projeto, grava a configuração do
`job.yaml` como params (`config.*` e `hp.*`) e o `plan.json` como artefato, ingere só os chunks
novos de métricas (o cursor fica numa tag do run, então o studio reaberto continua de onde parou)
e atualiza estado, fase e snapshot. Quando o job termina, grava o relatório de tempo por fase, o
custo (Price List API × tempo faturado), a memória de GPU real e estimada, o tempo de treino real
e estimado, o erro classificado (`error.json`), os artefatos e o modelo treinado, e finaliza o
run; runs finalizados
não são lidos de novo. Erros de rede ou permissão aparecem no topo da UI e não derrubam o studio.

**UI.** Divisão de papéis: o studio mostra o que é do SageMaker e o MLflow mostra o que é do
treino. Visual em uma coluna, largura total, tema claro por padrão (`?__theme=dark` para o escuro)
e fontes do sistema (a rede corporativa costuma bloquear o Google Fonts). O HTML das abas vem de
funções puras (`run_page.py`, `runs_page.py`), com todo valor escapado; a tela se redesenha a cada
10 s.
- Aba *Runs*: resumo (quantos rodando, com falha, custo total), filtros por projeto e estado e uma
  tabela em cartão (estado, fase, progresso, loss, instância, início, duração, custo). Clicar numa
  linha abre o run.
- Aba *Run*: frase-resumo; linha do tempo (progresso dos passos e as fases do SageMaker; a fase em
  curso cresce a cada sync); memória da GPU real × estimada, uso da instância, custo e tempo de
  treino; erro classificado com a correção; configuração do job com o modelo treinado; logs do
  CloudWatch sob demanda. Botões ao lado do nome: "MLflow" (abre o run na aba MLflow) e
  "↻ Atualizar" (sincroniza só aquele run na hora; um run finalizado é relido do zero).
- Aba *MLflow*: gráficos das métricas, hiperparâmetros, comparação de runs e artefatos.

**Link direto e agente.** `/?run=<job>` abre o studio na aba Run do job e `&tab=mlflow` nos gráficos
(se o job ainda não foi sincronizado, o studio sincroniza só ele). `GET /iu/health` identifica o
studio; `iu-ai-engineer studio --check [--job]` e o campo `studio` do `status --json` e do
`submit --json` dizem se ele está aberto e devolvem os links e o comando para abrir. A skill manda
o agente passar esses links e nunca subir o studio sozinho (é um servidor que roda até o usuário
fechar).

**MLflow embutido.** O servidor do MLflow (FastAPI) roda no mesmo processo com o prefixo `/mlflow`,
e um roteador ASGI manda `/mlflow/...` para ele e o resto para o Gradio. Por ser a mesma origem, a
aba MLflow mostra a UI num iframe sem relaxar o X-Frame-Options do MLflow. Os experimentos levam o
tag `mlflow.experimentKind=custom_model_development` e o studio deixa salvo no navegador o modo
*Model training*: sem isso, a UI do MLflow 3 abre no modo GenAI (traces), que fica vazio. As
métricas são gravadas no MLflow com prefixos de seção numerados (`1. treino/01. epoch`,
`1. treino/02. loss`, ..., `1. treino/99. <outra>`, `2. memoria e uso/...`,
`3. custo e tempo/...`), porque a UI do MLflow
agrupa os gráficos pelo prefixo e ordena por nome; o studio usa os nomes curtos. Abrir um run "no
MLflow" troca o endereço do iframe da aba, sem sair do studio; cada clique leva um `?v=` novo para
o iframe recarregar (a página de um run no MLflow não se atualiza sozinha; dentro dela, o
*Auto-refresh* da aba Model metrics atualiza os gráficos). O assistente de IA do MLflow fica
desligado: o roteador responde 404 em `/mlflow/ajax-api/3.0/mlflow/assistant/...` (ele roda
comandos na máquina via um agente de código, o que não cabe num visualizador de runs) e insere na
página do MLflow um CSS que esconde os elementos `[data-assistant-ui]`, servida sem cache (um 304
faria o navegador usar uma cópia antiga, sem o CSS); a página do studio repete o CSS dentro do
iframe.

**Modelo treinado.** O SageMaker empacota `/opt/ml/model` (no nosso template, só o adapter LoRA e
o tokenizer) em `model.tar.gz`, no bucket de tracking (`ModelArtifacts.S3ModelArtifacts`). A aba
*Run* mostra esse endereço (e, com o job rodando, onde ele vai sair). Quando o job conclui, o sync
registra um *Logged model* externo do MLflow ligado ao run, apontando para o S3, e grava
`model/location.json` nos artefatos do run (URI, tamanho, comando de download). O modelo fica no
S3 e o studio nunca o baixa: o tamanho vem do HeadObject (só metadados). Não pede permissão nova:
o `s3:GetObject` no bucket de tracking já cobre o HeadObject.

**Uso da instância.** O sync lê do CloudWatch (namespace `/aws/sagemaker/TrainingJobs`, dimensão
`Host=<job>/algo-1`, média por minuto) CPU, memória, GPU, memória da GPU e disco, só os pontos
novos (cursor numa tag). Precisa de `cloudwatch:GetMetricData`; sem ela, o card mostra "sem
permissão" com o que falta e o studio segue. Sem permissão, o sync tenta de novo a cada 5 min (a
permissão pode chegar com o studio aberto) e o aviso some do run quando a leitura volta.

**Cache do modelo no studio.** O job de cache grava `runs/<job de cache>/plan.json` (tipo
`model_cache`), então aparece no studio desde o primeiro minuto, com a fase "Download do modelo do
Hub". Quando o treino sai, o plano dele traz o nome do job de cache: o run do treino ganha a fase
"Cache do modelo" no início da linha do tempo, uma frase no resumo e o custo do cache somado ao
custo do run; o job de cache sai da lista de runs (vira parte do treino).

**Terminal.** O `studio` e o `size` mostram as etapas lentas empilhadas (cada uma com ✓ e o tempo;
a atual com spinner e barra quando há total), só em terminal interativo.

**Modos.** `--sync-only [--json]` sincroniza e sai (scripts e agente); `--offline` só mostra o que
já está no MLflow local; `--no-mlflow` tira a aba MLflow. Sem telemetria do MLflow nem do Gradio. Usa as permissões do `status` e do
`logs`, mais `cloudwatch:GetMetricData` para o uso da instância.

Validada na conta de teste em 05/12/2026 (checklist em `TODO.md`): runs existentes, job ao vivo, job com erro, comparação e modelo treinado no MLflow, uso da instância, cache miss e dataset local pelo agente, evals 22 a 24 (3/3 no Claude Code + Sonnet).

## Cache miss com o agente

No terminal, o `submit` em cache miss roda o job de cache e espera, mostrando a fase. Com `--json`
ou fora de um terminal (o agente), ele **não espera**: o harness corta comandos longos (no Claude
Code, 2 min por padrão) e um corte no meio deixaria o job de cache rodando sem o treino.

1. O submit inicia o job de cache e responde `{"status": "cache_pending", "cache_job_name", ...}`.
2. O agente avisa o usuário e repete **o mesmo** submit (mesmo `--plan-hash`) a cada ~1 min:
   - cache rodando: `cache_pending` de novo, com o tempo decorrido, sem criar outro job
     (o submit procura o job de cache do mesmo modelo e commit no SageMaker);
   - cache concluído: envia o treino;
   - cache com falha nas últimas 24 h: `submit_failed` com a causa; outra tentativa só com
     `--retry-cache`, depois do ok do usuário.
3. O estado do cache (hit/miss) e o modo de entrada ficam fora do hash do plano: o cache terminar
   entre o ok e o envio não muda o que foi aprovado.

## Dataset local

`train_data` e `validation_data` aceitam um arquivo local (relativo à pasta do `job.yaml`). O plano
mostra o destino `s3://<bucket>/datasets/<projeto>/<sha256[:16]>/<arquivo>`, o tamanho e se o
arquivo já está lá; o hash do conteúdo entra no hash do plano (mudar o arquivo pede um novo ok). O
`size` e o dimensionamento do plano leem a amostra direto do arquivo local. O submit envia só o que
ainda não está no bucket (com o sha256 nos metadados) e usa a URI do S3 no canal `train`. Para o
agente, arquivos acima de 1 GB não sobem pelo submit (o comando passaria do tempo do harness): ele
responde `upload_required` com o comando `iu-ai-engineer datasets upload <arquivo> --job job.yaml`,
que o usuário roda no terminal (com barra de progresso). Não pede permissão nova: o `s3:PutObject`
no bucket de tracking já existe.

## Técnicas de LLM (F6)

**Implementada em 10/12/2026; validação real pendente.** O `task` passa a ser
`<técnica>-<adapter>` (regras em `core/tasks.py`):

| Técnica | Dataset (JSONL) | Biblioteca | Memória × SFT | Tempo × SFT |
| --- | --- | --- | --- | --- |
| `sft` | `prompt` + `completion`, ou `messages` | transformers `Trainer` | 1× | 1× |
| `dpo` | `prompt` + `chosen` + `rejected` | TRL `DPOTrainer` | ativações 2× | ~3× |
| `orpo` | `prompt` + `chosen` + `rejected` | TRL `ORPOTrainer` | ativações 2× | ~2× |
| `kto` | `prompt` + `completion` + `label` | TRL `KTOTrainer` | 1× | ~1,5× |
| `cpt` | `text` | transformers `Trainer` (sem chat template) | 1× | 1× |
| `custom` | definido pelo script do usuário | a do usuário | estimado como SFT | estimado como SFT |

- Adapter `lora` ou `qlora` em todas as técnicas. Na preferência, o modelo de referência é o
  próprio base com o adapter desligado (`ref_model=None`): sem pesos extras na GPU. O adapter salvo
  é só o treinado (o TRL cria uma cópia `ref` no DPO e no KTO, que fica de fora).
- Um template só (`templates/lora-sft`) cobre as cinco técnicas; `trl>=0.19` entrou no
  `requirements.txt` (exige `torch>=2.6`, o que a DLC 2.10 atende sem trocar o torch). O ORPO foi
  para `trl.experimental` nas versões novas do TRL; o template importa de um dos dois lugares.
- O `size` confere o formato do dataset na amostra (linhas fora do formato viram aviso) e conta os
  tokens da sequência mais longa de cada exemplo (no DPO, a maior entre escolhida e rejeitada);
  memória e tempo usam os fatores da tabela.
- Teste de fumaça em CPU (modelo Llama minúsculo criado localmente, TRL 1.20 e transformers 4.57):
  as cinco técnicas treinam e salvam o adapter e o tokenizer na raiz (`spikes/f6-template-smoke`).

**Script de treino com zonas.** O `train.py` do template marca cada bloco:
- ✏️ PODE ALTERAR: dataset → mensagens, configuração do LoRA, amostras do fim;
- ⚠️ CUIDADO: hiperparâmetros (`HP_DEFAULTS`), checkpoints, quantização, carregamento do modelo,
  leitura dos dados;
- 🚫 NÃO ALTERAR: `iu_tracking`, caminhos do SageMaker, checagens de compatibilidade, salvamento
  na raiz de `SM_MODEL_DIR` e a ordem do `main()`.
Hiperparâmetros mudam no `job.yaml`, não no script: o plano e o dimensionamento leem o `job.yaml`.
A skill `sagemaker-training` segue as mesmas zonas quando o agente edita o script.

**Trazer o próprio script (`task: custom`) e checagem do contrato.** O `estimate` lê o
`entry_point` e avisa (sem bloquear) se faltar: salvar em `SM_MODEL_DIR`, usar o `iu_tracking`, ler
os hiperparâmetros (`SM_HPS`/argumentos), ler os canais (`SM_CHANNEL_*`) e, com checkpoints
ligados, usar `IU_CHECKPOINT_DIR`. Cada aviso diz o que acontece se faltar. O plano ganha o campo
`script` (o que falta e se o arquivo veio do template).

**RLVR/RLAIF (GRPO): spike em 10/12/2026, decisão pendente.** A AWS oferece os trainers prontos
(SageMaker AI model customization) e o SDK v3 do projeto já os traz (`RLVRTrainer`,
`RLAIFTrainer`, `MultiTurnRLTrainer`, além de `SFTTrainer`, `DPOTrainer`, `CPTTrainer`). O que o
código do SDK mostra:
- modelos só do catálogo da AWS (SageMaker Public Hub, ex.: `huggingface-reasoning-qwen3-8b`) ou um
  model package; não aceita qualquer modelo do Hub nem o cache central do S3;
- dois modos: serverless (a AWS escolhe a capacidade e cobra pela tabela de Model Customization,
  fora da Price List que o plano usa) ou training job com `TrainingJobCompute`, em que as receitas
  de RL (verl) exigem uma instância com 8 GPUs ou mais;
- recompensa numa Lambda (o SDK registra um evaluator no AI Registry e testa a função antes);
- saída num model package group; métricas num app MLflow gerenciado da AWS, não no nosso
  tracking (o studio veria só status e custo);
- dados em JSONL no S3 no formato do verl (`prompt`, `reward_model.ground_truth`...).
Opções em `TODO.md` → "F6 · Técnicas de LLM".

## Full fine-tuning e várias GPUs (F7)

**Implementada em 14/12/2026; validação real (GPU) pendente.** O adapter ganha o valor `full`
(`sft-full`, `dpo-full`, `orpo-full`, `kto-full`, `cpt-full`): todos os pesos são treinados e o
resultado é o modelo inteiro.

| Situação | Como roda | Memória por GPU (estimativa) |
| --- | --- | --- |
| LoRA/QLoRA, 1 GPU | script direto (como antes) | pesos + adapter + ativações |
| LoRA/QLoRA, várias GPUs | `torchrun`, DDP (uma cópia por GPU, batch dividido) | igual a 1 GPU; tempo ÷ (GPUs × 0,9) |
| Full, várias GPUs | `torchrun`, FSDP `full_shard` (pesos, gradientes e otimizador divididos) | 16 B/parâmetro ÷ GPUs + ativações; DPO/KTO + 2 B/parâmetro ÷ GPUs (referência) |
| Full, 1 GPU | script direto | 16 B/parâmetro (só modelos pequenos) |

- O submit passa `distributed=Torchrun()` ao `ModelTrainer` quando a instância tem mais de uma
  GPU (`aws/submit.py::multi_gpu`). A política continua com **uma instância** (várias instâncias
  seguem fora do escopo).
- Full exige bf16 (violação `full-needs-bf16` em T4/V100). RAM da máquina: 2 B/parâmetro × GPUs
  (cada processo carrega o modelo antes de dividir). Tempo: 6N FLOPs por token (contra ~4N do
  LoRA).
- `size` no full compara instâncias de várias GPUs (g5/g6/g6e 12xlarge e 48xlarge, p4d, p4de, p5)
  e sugere o LoRA da mesma técnica como variante barata. O plano avisa: modelo inteiro na saída,
  checkpoints com ~7× o tamanho do modelo cada, `torchrun` com FSDP ou DDP.
- Template: `FSDP_STATE_DICT_TYPE=FULL_STATE_DICT`, `trainer.save_model` junta as partes; só o
  rank 0 grava tracking, amostras, adapter e tokenizer (`NullWriter` nos demais); amostras não
  são geradas no full com várias GPUs.
- Teste de fumaça em CPU: `sft-full`, `dpo-full` e `kto-full` num processo e `sft-lora` com
  `torchrun` em 2 processos (gloo, DDP de verdade) completam. **FSDP não roda em CPU**: a
  validação dele fica para a primeira instância com várias GPUs.
- No studio, o modelo registrado no MLflow vira `full-model` (era sempre `lora-adapter`).

## ML clássico (F8)

**Implementada em 14/12/2026; validação real pendente.** Tarefas `xgboost`, `sklearn`
(RandomForest como ponto de partida) e `lightgbm`, em dados tabulares (CSV com cabeçalho ou
Parquet), com o mesmo fluxo de plano, ok com hash, limites, tracking e studio.

- `job.yaml`: sem `base_model`; nova seção `tabular` (`target`, `problem_type`
  auto/classification/regression, `id_columns`, `test_size`). O `framework` sai da tarefa quando
  não é declarado (`core/tasks.py::TABULAR`).
- Imagens: containers nativos da AWS no catálogo (`sagemaker-xgboost` 1.7-1/3.0-5/3.2-0, a mesma
  imagem para CPU e GPU; `sagemaker-scikit-learn` 1.2-1/1.4-2/1.9-0, só CPU), conta de ECR
  `683313688378` em us-east-1. Defaults: XGBoost 3.0-5 e scikit-learn 1.4-2. O LightGBM roda no
  container do scikit-learn e o submit usa o `requirements-lightgbm.txt`. O aviso de fim de
  patches vale só para as DLCs PyTorch (a AWS não publica datas para os nativos).
- Template `templates/tabular` (zonas ✏️/⚠️/🚫 como no LLM): lê `SM_CHANNEL_TRAIN` (e
  `SM_CHANNEL_VALIDATION`, ou separa `test_size`), texto vira categoria, infere o problema
  (alvo numérico com mais de 20 valores = regressão). XGBoost e LightGBM gravam a métrica de cada
  rodada (curvas ao vivo); o sklearn grava as finais. Saída: `model.json`/`model.txt`/
  `model.joblib` + `iu_model.json` (features na ordem, classes, alvo); resumo com métricas de
  validação (accuracy, f1, logloss, AUC; ou RMSE, MAE, R²) e importância das features; alvo
  ausente vira `error.json` (`target-missing`).
- Plano: "Modelo: não se aplica"; confere a coluna alvo no cabeçalho de um CSV local
  (`tabular-target-missing`, bloqueia); avisa GPU sem proveito (sklearn/LightGBM) e mostra RAM
  estimada. Sem modelo: sem cache, sem canal `model`, nunca `torchrun`.
- `size` (`core/tabular.py`): instâncias de CPU (m5.large a m5.4xlarge, c5.2xlarge, r5.2xlarge,
  r5.4xlarge). RAM ≈ 5× o CSV (12× o Parquet) com 30% de folga; tempo ≈ linhas × features ×
  rodadas × 1,5e-8 s ÷ (vCPUs × 0,7) + 1 min; ordem de grandeza, sem calibração.
- Studio: "rodada" no lugar de "passo", sem o card de memória da GPU, métricas
  `validacao_<nome>` no fim, modelo registrado como `<tarefa>-model`.
- Teste de fumaça local (xgboost 3.4, lightgbm 4.7, scikit-learn 1.10, pandas 3.1): as três
  famílias em classificação binária, multiclasse e regressão, CSV e Parquet, com e sem canal de
  validação, e o erro de alvo ausente (`spikes/f8-tabular-smoke`).
- Fora do escopo: busca de hiperparâmetros (Automatic Model Tuning), deploy e inferência em lote.

## Submissão pelo studio (F5, descartada)

**Descartada em 10/12/2026.** O objetivo do projeto é o agente fazer o trabalho: ele edita o
`job.yaml` (`set`), mostra o plano, pede o ok e submete pelo CLI. Uma tela para configurar e
submeter não acrescenta nada a isso. O studio continua só para acompanhar (runs, run ao vivo,
MLflow). A aba Submeter chegou a ser implementada (formulário que grava só o que mudou, revisão do
plano, submissão com o hash conferido, "Novo run a partir deste") e ficou no branch `f5-studio-submit`
como referência, não validada na AWS.

## Playground (F4, adiada)

**Adiada em 09/12/2026.** O deploy do endpoint de teste só será implementado na conta da empresa,
onde ele terá que ser feito de outro jeito (IaC, pipeline ou plataforma interna, com SCPs, VPC e
imagens aprovadas). A implementação feita para a conta de teste, não validada na AWS, está no
branch `f4-playground-conta-teste` como referência.

Decisões que valem para a versão da empresa:
- **Arquitetura:** endpoint de inference components com o container LMI (vLLM): o modelo base sai
  do cache central no S3 e o adapter do treino (`model.tar.gz`) entra como inference component
  adapter em cima dele.
- **Comparação lado a lado só para adapters (LoRA/QLoRA):** o mesmo endpoint responde com e sem o
  adapter, sem custo extra. Modelo inteiro (full FT) mostra só o treinado: comparar dobraria o
  custo.
- **Mesmo fluxo do submit:** plano com hash e `--yes --plan-hash`; o agente não trava
  (`deploy_pending`, repete o comando).
- **Nenhum endpoint sem limpeza garantida:** TTL de 1 h sem uso ou 8 h de vida. Na referência, o
  reaper é uma Lambda instalada por admin e o `deploy` recusa sem ela; na empresa, o mecanismo
  será definido com a governança.
- **Uso:** `invoke` e aba Playground no studio; cada prompt vira um trace no run do MLflow.

O que é específico da conta de teste (criação via boto3 com as credenciais do usuário e o reaper
instalado pelo CLI) e o que levantar na empresa: `TODO.md` → "F4 · Endpoint e reaper na conta da
empresa".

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

Se houver cópias antigas das skills numa pasta fora do plano, o comando avisa e mostra como remover. O harness de teste do projeto (evals) é o Claude Code com Sonnet; OpenCode e Devin CLI ficam para depois, e modelos locais pequenos não são suportados.

| Skill | O que cobre |
| --- | --- |
| `aws-auth` | Diagnóstico pelo `doctor`, `aws sso login` × `aws login`, precedência das env vars, expiração, região |
| `sagemaker-training` | Criar e editar o `job.yaml`, plano e custo, dimensionamento, submit com hash, status, cache de modelos, checkpoints, warm pool |
| `sagemaker-images` | Resolver imagem pelo catálogo e checar compatibilidade do `requirements.txt` |
| `sagemaker-docs` | Perguntas de API (SDK v3, transformers, PEFT, bitsandbytes, DLCs, boto3) e de escolha de técnica, pelo `docs search` |
| `debug-training-job` | Diagnóstico só de leitura: memória da GPU e do host, imagem, código, dados, IAM, quota, capacidade, spot, erro interno |
| `test-endpoint` | Endpoint temporário, TTL, teardown |
| `org-aws-policies` | Regras aplicadas pelo core e o motivo de cada uma |

## Decisões

| Área | Decisão | Status |
| --- | --- | --- |
| Escopo | SFT com LoRA/QLoRA na v1; DPO e full FT depois | Decidido |
| Escopo | LoRA/QLoRA numa GPU; várias GPUs numa instância (DDP/FSDP) e full fine-tuning na F7; ML clássico na F8; várias instâncias fora | Revisto (F7/F8, 14/12/2026) |
| Escopo | PyTorch DLC e/ou HuggingFace DLC para treino; container LLM nativo para inferência | Decidido |
| Escopo | SageMaker Python SDK v3 (`ModelTrainer`), versão fixada | Decidido |
| Governança | Instâncias: as disponíveis na conta e na região default, com quota livre | Decidido |
| Governança | Tags: `iu-ai-engineer=<versão do pacote>` e `project=<nome do projeto>` | Decidido |
| Governança | Execution role: a do permission set do login da AWS CLI; por enquanto vem do `job.yaml` ou de `IU_AI_ENGINEER_EXECUTION_ROLE` | Em validação (teste adiado) |
| Governança | Sem criptografia (KMS) na v1 | Decidido |
| Governança | Limites default (`max_run`, teto de custo, spot), editáveis antes de cada run | Decidido |
| Tracking | Bucket informado pelo usuário; default e retenção a definir | Em discussão |
| Modelos | `base_model` aceita ID do Hub ou URI `s3://` | Decidido |
| Modelos | Cache central em `models/` no mesmo bucket, chaveado pelo commit; padrão para modelos do Hub | Decidido |
| Modelos | Cache miss resolvido por um job de cache dedicado (training job em CPU), nunca no laptop | Decidido |
| Tracking | Flush ~30 s, polling 10–30 s; métricas loss, lr, grad_norm, throughput, memória de GPU | Decidido |
| Execução | Plano com hash; `submit --yes` exige `--plan-hash`; confirmação interativa no terminal | Decidido |
| Execução | Edições sempre no `job.yaml` (`init`, `set`, agente) | Decidido |
| Treino | `task` = `<técnica>-<adapter>` (sft, dpo, orpo, kto, cpt × lora, qlora) ou `custom`; um template para todas | Decidido (F6) |
| Treino | Script com zonas (✏️ ⚠️ 🚫) e checagem do contrato no `estimate` (avisos, sem bloquear) | Decidido (F6) |
| Studio | Só acompanha: configurar e submeter é trabalho do agente (F5, aba Submeter, descartada em 10/12/2026) | Decidido |
| Execução | Checkpoints desligados por padrão; a skill recomenda quando ligar | Decidido |
| Execução | Warm pool desligado por padrão; editável antes de submeter; incompatível com spot | Decidido |
| Custo | Custo pela Price List API × tempo faturado; sem cost allocation tags | Decidido |
| Dimensionamento | Skill sugere a máquina, aponta trade-offs, reanalisa ajustes e explica o porquê; estimativas teóricas, sem calibração por runs | Decidido (F2) |
| Erros | Erros da AWS classificados num formato único para orientar usuário e agente | Rascunho (consolidar na conta da empresa) |
| Validação | Teste na conta da empresa só no fim; riscos registrados por fase | Decidido |
| Imagens | Só DLCs do catálogo gerado; default PyTorch 2.10.0/py313; aviso perto ou fora do período de patches | Decidido (F2) |
| Erros | Incompatibilidades (imagem, GPU, tarefa, torch trocado pelo pip) sempre com causa e correção para o usuário | Decidido (F2) |
| Documentação | Corpus com versões fixadas e etiquetas por técnica; fontes novas só quando a técnica entrar | Decidido (F2) |
| Documentação | Skills da AWS: reaproveitar conteúdo (corpus e trechos adaptados), sem instalar e sem o MCP server | Decidido (F2) |
| Evals | Gate das skills no Claude Code + Sonnet; OpenCode e Devin adiados; modelo local pequeno não suportado | Decidido (F2) |
| Studio | MLflow local como armazenamento e UI própria em Gradio; UI do MLflow embutida numa aba, mesmo processo e mesma porta | Decidido (F3) |
| Studio | O studio mostra o training job (estado, fases, custo, config, erro, logs); gráficos, hiperparâmetros e comparação ficam só no MLflow | Decidido (F3) |
| Studio | Runs descobertos pelo prefixo `runs/` do bucket; cursor dos chunks numa tag do run; runs finalizados não são relidos | Decidido (F3) |
| Studio | mlflow e gradio nas dependências do pacote (instalação única), importados só pelo `studio` | Decidido (F3) |
| Teste | TTL 1 h de inatividade, 8 h no máximo | Decidido |
| Teste | Endpoint de inference components com LMI: base do cache central + adapter do treino | Decidido (F4, referência no branch) |
| Teste | Comparação lado a lado com o modelo base só para adapters (LoRA/QLoRA) | Decidido (F4) |
| Teste | Deploy do endpoint implementado só na conta da empresa (criação e limpeza conforme a governança) | Decidido (09/12/2026) |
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
  F1["F1 · Core + tracking (concluída)<br/>plano, submit, status/metrics/logs, cache de modelos, init/set, checkpoints, warm pool"]
  G1{{"Gate: job LoRA submetido pelo CLI e acompanhado via S3"}}
  F2["F2 · Skills do agente (concluída)<br/>catálogo de imagens, dimensionamento, corpus de docs, evals"]
  G2{{"Gate: evals no Claude Code + Sonnet (63/63) e QLoRA real"}}
  F3["F3 · Studio (leitura) (concluída)<br/>jobs, métricas ao vivo, logs, comparação de runs"]
  G3{{"Gate: treino acompanhado sem o console da AWS"}}
  F4["F4 · Playground (adiada para a conta da empresa)<br/>referência no branch f4-playground-conta-teste"]
  G4{{"Gate: nenhum endpoint vivo após o TTL"}}
  F5["F5 · Submissão pelo studio (descartada)<br/>referência no branch f5-studio-submit"]
  F6["F6 · Técnicas de LLM (implementada; validação real pendente)<br/>DPO, ORPO, KTO, CPT, script próprio; RLVR em decisão"]
  F7["F7 · Full fine-tuning (implementada; validação em GPU pendente)<br/>várias GPUs numa instância: FSDP no full, DDP no LoRA"]
  F8["F8 · ML clássico (implementada; validação real pendente)<br/>XGBoost, scikit-learn e LightGBM em CPU"]
  GE{{"Gate final: roteiro de validação na conta da empresa (docs/validacao-conta-empresa.md)"}}
  F0 --> G0 --> F1 --> G1 --> F2 --> G2 --> F3 --> G3 --> F6 --> F7 --> F8 --> GE
  G3 -.-x F5
  G3 -.-> F4 --> G4
```

**F7 e F8:** implementadas em 14/12/2026 (seções "Full fine-tuning e várias GPUs (F7)" e "ML
clássico (F8)" acima). O que falta validar em conta real e o que muda na empresa está em
`docs/validacao-conta-empresa.md`.

## Riscos

| Risco | Mitigação |
| --- | --- |
| Usuários sem saber configurar credenciais | `doctor` + skill `aws-auth` |
| Endpoint esquecido ligado | TTL obrigatório + reaper na AWS (referência); na empresa, mecanismo a definir com a governança |
| Deploy do endpoint barrado na conta da empresa (SCP, IaC obrigatório) | F4 feita na própria conta da empresa, com o deploy num backend trocável |
| Quota de GPU insuficiente | `doctor`/`validate` checam quota; dimensionamento marca instâncias sem quota (F2) |
| Falta de memória na GPU durante o treino | Estimativa de memória no plano e na skill (F2) |
| Agente gerar código v2 ou imagem inventada | Catálogo de imagens no plano, `docs search` com o SDK v3 e o guia de migração |
| Imagem default sair do período de patches da AWS (2.10 em 21/01/2027) | Aviso no plano; regenerar o catálogo a cada versão do pacote |
| Skills diferentes entre harnesses ou modelos | `SKILL.md` padrão; evals no Claude Code + Sonnet; OpenCode e Devin a avaliar; modelo local pequeno não suportado |
| Estimativa de memória errar com sequências longas | Validada só com sequências curtas; testar com dataset de 1–2 mil tokens |
| Agente pular a confirmação antes de `--yes` | Política e teto de custo no core; aprovação de shell do harness |
| Role do permission set como execution role | Validar na F0; fallback: role dedicada + `iam:PassRole` |
| Skills duplicadas no OpenCode | `skills install` grava no menor conjunto de pastas sem duplicação |
| Conta da empresa diferente da conta de teste (SCPs, KMS, VPC, proxy) | Teste final na conta da empresa; riscos listados por fase em `TODO.md` |
