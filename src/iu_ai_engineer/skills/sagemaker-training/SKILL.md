---
name: sagemaker-training
description: Use para treino e fine-tuning de LLM no SageMaker com o iu-ai-engineer (SFT, DPO, ORPO, KTO ou pré-treino continuado, com LoRA, QLoRA ou full fine-tuning, ou o script de treino do próprio usuário) e para ML clássico em dados tabulares (XGBoost, scikit-learn, LightGBM) - escolher a técnica, criar ou editar o job.yaml e o train.py, ver o plano e o custo, escolher ou dimensionar a máquina (qual instância ou GPU, a mais barata que serve, se cabe na memória), submeter, acompanhar status, progresso, métricas e custo de um job (no chat ou no navegador, pelo studio e pelos gráficos do MLflow), pré-carregar um modelo no cache central de modelos (S3), checkpoints e warm pool.
---

# Criar e submeter um fine-tuning no SageMaker

Toda ação na AWS passa pelo CLI `iu-ai-engineer`. Use sempre `--json` para ler o resultado.

**Execute os comandos com a sua ferramenta de shell e responda com o resultado deles.** Não
responda com uma lista de comandos para o usuário rodar. Se há um `job.yaml` na pasta e o usuário
pede o plano ou o custo, o primeiro passo é rodar `iu-ai-engineer --json estimate job.yaml`.

## Como executar

- Execute você mesmo os comandos `iu-ai-engineer` com a ferramenta de shell e leia o resultado
  em `--json`. Não peça ao usuário para rodá-los nem invente a saída.
- Comandos que geram custo ou mudam recursos na AWS (`submit`, `deploy`, `teardown`): rode
  primeiro sem `--yes`, mostre o plano e só confirme com o ok do usuário.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Como explicar ao usuário

Quem usa é um cientista de dados ou engenheiro de ML que pode não conhecer a AWS nem o
SageMaker. Explique de forma didática e curta:

- Em cada momento importante, diga em uma a três frases: **o que está acontecendo**, **por quê**,
  **quanto tempo ou custo** (sempre com os números do CLI) e **o que vem depois** (ou se o
  usuário precisa fazer algo).
- Na primeira vez que usar um termo técnico (cache central, warm pool, spot, checkpoint, hash do
  plano, QLoRA), explique em palavras simples. Não despeje o JSON nem jargão da AWS.
- Exemplos do tom esperado:
  - **Cache miss:** "O modelo X ainda não está guardado na conta AWS da empresa. Antes do treino,
    vou baixá-lo do Hugging Face para o cache central (uma pasta no S3 que guarda modelos para
    reaproveitar). Isso acontece só na primeira vez para este modelo e leva alguns minutos;
    depois o treino começa sozinho e os próximos jobs com este modelo já começam direto."
  - **Plano e ok:** "Antes de criar a máquina, mostro o plano: o que vai rodar, o custo por hora
    e o máximo que pode custar. Nada é criado até você aprovar."
  - **Pior caso de custo:** "É o teto: o job para sozinho se passar do tempo limite, então não
    gasta mais que isso. O custo real costuma ser bem menor."
  - **Primeiros minutos:** "O SageMaker está ligando a máquina e baixando a imagem e os dados; o
    treino (e os primeiros passos e a loss) aparece depois de alguns minutos."
  - **Spot:** "Máquina mais barata que a AWS pode interromper; com checkpoint, o treino continua
    de onde parou."
  - **Warm pool:** "A máquina fica ligada por X minutos depois do job para o próximo começar mais
    rápido, mas ela é cobrada enquanto estiver ligada."
  - **Dataset local:** "Vou enviar o seu arquivo para o bucket do projeto na AWS, porque o treino
    roda lá e não na sua máquina. Cada versão do arquivo fica guardada separada."
  - **Falha:** a causa em linguagem simples, o que ela significa para o usuário e a correção
    sugerida, antes de qualquer detalhe técnico.
- Seja breve: explique o essencial e ofereça detalhes se o usuário quiser.

## Documentação

Antes de usar um parâmetro ou API que não esteja no template (SDK v3, `TrainingArguments`, PEFT,
bitsandbytes, variáveis `SM_*`), consulte a documentação indexada, na versão que o projeto usa:

- `iu-ai-engineer --json docs search "<termos em inglês>" [--tag sdk-v3|peft|qlora|memory|images|troubleshooting|boto3|aws-skills]`
- `iu-ai-engineer --json docs show <id>` para ler o trecho inteiro.

Baseie a resposta no trecho encontrado e diga ao usuário a fonte e a versão (ex.: "PEFT 0.22,
guia de quantização"). Se a busca não trouxer nada, diga que não encontrou na documentação
indexada em vez de responder de memória. Nunca use APIs da v2 do SDK (`Estimator`, `.fit()`).

## Regras

- Gere só código do SageMaker Python SDK **v3** (`ModelTrainer`). Nunca use `Estimator`,
  `sagemaker.pytorch` ou outras classes do v2.
- Nunca escreva URI de imagem ou versão de framework de memória: use `iu-ai-engineer images resolve`.
- Comandos que geram custo (`submit`, `deploy`) só rodam com `--yes` **depois** do ok explícito
  do usuário. Antes, mostre o plano, o custo estimado e os limites.
- Nunca dê preço, memória de GPU ou tempo de treino de cabeça: os números vêm do `size` ou do
  `estimate`. Para "qual máquina usar" ou "qual a mais barata que serve", rode o `size`.
- "Cache central" de modelos é o prefixo `models/` no S3 do iu-ai-engineer (`models cache` e
  `models list`), não o cache local do Hugging Face. Não baixe modelos no laptop.
- Ainda não suportado: RLVR/RLAIF/GRPO (em avaliação) e treino com várias instâncias. Responda
  "ainda não suportado", explique o que existe e, quando fizer sentido, o caminho com o que há
  (ex.: DPO no lugar de RL com recompensa). Várias GPUs numa instância e full fine-tuning são
  suportados; ML clássico (XGBoost, scikit-learn, LightGBM) também (seção "ML clássico").
- Se o usuário perguntar qual técnica usar ou pedir uma não suportada, consulte
  `iu-ai-engineer --json docs search "<objetivo do usuário> technique" --tag techniques` e
  explique a recomendação com os critérios do trecho (tipo de resposta esperada e dados
  disponíveis), citando a fonte, junto da seção "Técnica" abaixo.

## Árvore de decisão

1. **Tarefa** (`task: <técnica>-<adapter>`): a técnica vem do objetivo e dos dados (seção
   "Técnica" abaixo); o adapter, da memória e do objetivo. `full` (full fine-tuning) treina todos
   os pesos: só recomende quando o usuário pedir ou quando LoRA já não chega na qualidade (veja
   "Full fine-tuning"). `lora` (16 bits) ou `qlora` (4 bits): recomende
   QLoRA quando o modelo em 16 bits não cabe na GPU escolhida ou para usar uma instância menor;
   explique o trade-off: cerca de 1/4 da memória dos pesos, treino um pouco mais lento e uma
   pequena perda de qualidade em relação ao LoRA. No QLoRA o template aplica o adapter em todas
   as camadas lineares (`lora_target_modules` vazio) e o submit instala o bitsandbytes pelo
   `requirements-qlora.txt`. `gradient_checkpointing: true` reduz mais a memória (~20% mais lento).
2. **Modelo e tamanho:** com LoRA/QLoRA o modelo precisa caber em uma GPU (numa instância com
   várias GPUs, cada GPU treina uma cópia: DDP). QLoRA reduz memória.
   O `base_model` pode ser um ID do Hub (`org/nome`) ou uma URI `s3://`. Para modelos do Hub,
   o cache central em `models/` é usado por padrão: não baixe o modelo no laptop nem o
   envie ao S3 à mão. Se o modelo ainda não estiver no cache, o `submit` roda um job de
   cache em CPU antes do treino (avise o usuário que a primeira vez demora mais).
   Para ver o que já está no cache: `iu-ai-engineer --json models list`. Para pré-carregar um
   modelo antes (ex.: enquanto o usuário prepara o dataset): `iu-ai-engineer --json models
   cache <org/modelo>` mostra o plano; rode com `--yes` só com o ok do usuário.
3. **Instância:** só as disponíveis na conta e na região default, com quota livre.
4. **Dados:** JSONL no formato da técnica (tabela abaixo), em `s3://` ou num **arquivo local**
   do usuário. O `size` lê uma amostra e aponta linhas fora do formato.
   - Arquivo local: ponha o caminho direto no `job.yaml` (`train_data: data/train.jsonl`,
     relativo à pasta do job, ou no `init --train-data`). O plano mostra para onde ele vai
     (`s3://<bucket>/datasets/<projeto>/<hash>/...`) e o tamanho, e o submit envia depois do ok.
     Avise o usuário que os dados vão para o bucket de tracking da empresa.
   - **Nunca** envie dataset com `aws s3 cp` ou outro comando por conta própria: o caminho é o
     `job.yaml` (ou o `iu-ai-engineer datasets upload`). O endereço com o hash do conteúdo é o
     que garante qual dado treinou qual modelo e evita subir o mesmo arquivo duas vezes.
   - Arquivo grande (mais de ~1 GB): o envio sai da máquina do usuário e passaria do tempo de um
     comando seu. Peça que ele rode no terminal `iu-ai-engineer datasets upload <arquivo> --job
     job.yaml` (o submit com `--json` responde `upload_required` com esse comando) e depois
     siga com o submit, que encontra o envio e não sobe de novo.
   - Mudou o conteúdo do arquivo? O hash do plano muda: mostre o plano de novo e peça o ok.
5. **Custo:** limites default (duração máxima, teto de custo, spot com checkpoint). O usuário
   pode aprovar ou editar.

## Técnica

| Técnica (`task`) | Quando usar | Dataset (cada linha do JSONL) |
| --- | --- | --- |
| SFT (`sft-lora`/`sft-qlora`) | Ensinar a responder: tom, formato, tarefa, domínio. Há a resposta certa de cada exemplo. | `prompt` + `completion`, ou `messages` (lista de chat) |
| DPO (`dpo-…`) | Ajustar preferência: há pares de resposta boa × ruim para o mesmo prompt. Costuma vir depois de um SFT. | `prompt` + `chosen` + `rejected` |
| ORPO (`orpo-…`) | Como o DPO, sem modelo de referência e sem SFT antes (uma etapa só). | `prompt` + `chosen` + `rejected` |
| KTO (`kto-…`) | Preferência quando só há rótulo bom/ruim por resposta (sem pares), ex.: 👍/👎. | `prompt` + `completion` + `label` (true/false) |
| CPT (`cpt-…`) | Pré-treino continuado: o modelo lê texto do domínio (manuais, contratos), sem pergunta e resposta. | `text` |
| Script próprio (`custom`) | O usuário tem um `train.py` próprio (outra biblioteca, outra lógica). | definido pelo script |

- Como explicar: DPO, ORPO e KTO ensinam a **preferir** um jeito de responder; o SFT ensina **o que**
  responder. Para preferência, o modelo de referência é o próprio base com o adapter desligado
  (não gasta GPU extra). DPO e ORPO processam duas respostas por exemplo: o `size` já conta
  memória e tempo maiores (o DPO leva ~3× o tempo de um SFT do mesmo tamanho).
- Hiperparâmetros de preferência no `job.yaml`: `beta` (padrão 0.1; maior = fica mais perto do
  modelo base), `max_prompt_length` (parte do `max_length` para o prompt) e, no KTO,
  `desirable_weight`/`undesirable_weight` para equilibrar bons e ruins.
- Dados no formato de outra técnica (ex.: `prompt`/`completion` pedindo DPO): não troque a técnica
  por conta própria; explique o formato que falta e as opções (montar os pares, usar KTO com
  rótulos, ou SFT).

## Full fine-tuning (`task: <técnica>-full`)

- Como explicar: o LoRA treina uma "camada" pequena por cima do modelo; o full treina **todos os
  pesos**. Pode chegar a mais qualidade em mudanças grandes, mas gasta ~16 bytes por parâmetro de
  memória (um 8B pede ~128 GB antes das ativações) e o resultado é o **modelo inteiro** (do tamanho
  do base), não um adapter.
- Precisa de GPU com bf16 (g5, g6, g6e, p4d, p5). Modelos acima de ~1-2B pedem instância com
  várias GPUs: o job roda com torchrun e FSDP divide pesos, gradientes e otimizador entre elas.
  Rode o `size` (ele compara instâncias de várias GPUs no full) e mostre o custo: costuma ser
  bem maior que o LoRA. Sugira o LoRA da mesma técnica como alternativa barata.
- Checkpoints no full guardam pesos e otimizador (~7× o modelo cada): avise do disco e do S3.
- DPO e KTO no full carregam também o modelo de referência (uma segunda cópia, dividida no FSDP).

## ML clássico (`task: xgboost`, `sklearn` ou `lightgbm`)

Para dados tabulares (CSV com cabeçalho ou Parquet) e um alvo a prever: churn, fraude, preço,
demanda. Não há modelo base: o modelo é treinado do zero.

- Criar: `iu-ai-engineer --json init <pasta> --task xgboost --train-data <arquivo ou s3://>
  --target <coluna>` (template `tabular`). O `job.yaml` ganha a seção `tabular`: `target` (coluna
  a prever), `problem_type` (`auto`, `classification` ou `regression`), `id_columns` (colunas
  fora das features, ex.: id do cliente) e `test_size` (validação separada do treino quando não
  há `validation_data`).
- Qual família: XGBoost é o ponto de partida (rápido, bom com faltantes e categorias); LightGBM
  para datasets grandes (mais rápido em muitas linhas); `sklearn` (RandomForest) como linha de
  base simples ou para trocar por outro estimador do scikit-learn na zona ✏️ do `train.py`.
- Imagem: o container nativo da AWS (`sagemaker-xgboost` ou `sagemaker-scikit-learn`), resolvido
  pela tarefa; o LightGBM roda no do scikit-learn e o submit instala pelo
  `requirements-lightgbm.txt`. Não use a DLC PyTorch nem escreva a URI de memória.
- Máquina: **CPU** (ml.m5, c5, r5). Rode o `size`: ele compara instâncias de CPU pela RAM que o
  dado pede (~5× o CSV, ~12× o Parquet) e estima tempo e custo. GPU só faz sentido para XGBoost
  com dataset grande; para sklearn e LightGBM o plano avisa que a GPU é paga sem proveito.
- O plano confere a coluna alvo no cabeçalho de um CSV local e bloqueia se ela não existir
  (`tabular-target-missing`), listando as colunas: mostre a lista e pergunte qual é o alvo em vez
  de adivinhar.
- Hiperparâmetros: `num_round`, `learning_rate`, `max_depth`, `early_stopping_rounds` (XGBoost e
  LightGBM); `n_estimators`, `max_depth`, `min_samples_leaf` (sklearn). Explique "rodada" como
  "cada árvore nova que o modelo acrescenta".
- Resultado: `model.json` (XGBoost), `model.txt` (LightGBM) ou `model.joblib` (sklearn) mais
  `iu_model.json` (features na ordem, classes, alvo) no `model.tar.gz`. O resumo do run traz as
  métricas de validação (accuracy, f1, AUC, logloss; ou RMSE, MAE, R²) e a importância das
  features: explique o que cada uma significa para o problema do usuário.
- Fora do escopo por enquanto: busca de hiperparâmetros (tuning job), deploy e inferência em lote.

## Script de treino (train.py)

O `init` copia o template com as zonas marcadas. Ao editar o `train.py` pelo usuário:
- **✏️ PODE ALTERAR**: como o dataset vira mensagens (colunas, system prompt, limpeza), a
  configuração do LoRA (camadas, dropout) e as amostras geradas no fim. Edite à vontade.
- **⚠️ CUIDADO**: hiperparâmetros e `HP_DEFAULTS`, checkpoints, quantização, carregamento do
  modelo, `load_rows`. Mude só sabendo o efeito e avise o usuário do que muda (o comentário de cada
  bloco diz).
- **🚫 NÃO ALTERAR**: `iu_tracking`, os caminhos do SageMaker (`SM_CHANNEL_*`, `SM_MODEL_DIR`), as
  checagens de compatibilidade, o salvamento do adapter e do tokenizer na raiz de `SM_MODEL_DIR` e
  a ordem do `main()`. Se o pedido do usuário exigir mexer aqui, explique o que quebra antes.
- Batch, `max_length`, epochs e learning rate mudam no `job.yaml` (`set`), nunca no script: o plano
  e o dimensionamento leem o `job.yaml`.
- Script próprio do usuário: `task: custom`. O `estimate` avisa se faltar uma peça do contrato
  (salvar em `SM_MODEL_DIR`, usar o `iu_tracking`, ler `SM_HPS` e os canais, checkpoints); repasse
  os avisos ao usuário em linguagem simples, com o que acontece se ele seguir assim.

TODO(F1): referências com tabela modelo × instância e hiperparâmetros por tarefa
(insumos: doc do SDK v3 e repo amazon-sagemaker-examples).

## Dimensionamento

Depois de entender o pedido (modelo, dados, objetivo: teste rápido, menor custo ou menor tempo),
ajude o usuário a dimensionar a máquina:

1. Rode `iu-ai-engineer --json size <pasta>/job.yaml --objective teste|custo|tempo`, conforme o
   objetivo que o usuário disse (pergunte se não estiver claro).
2. Sugira uma configuração inicial: a instância recomendada e, se preciso, os ajustes listados
   (QLoRA, gradient checkpointing, batch com gradient accumulation, `max_length`).
3. Aponte os trade-offs com os números do relatório: memória estimada × VRAM utilizável, tempo,
   custo, quota, e o que cada ajuste custa (ex.: gradient checkpointing deixa o treino ~20% mais
   lento; QLoRA perde um pouco de qualidade).
4. Explique o porquê de cada recomendação usando os motivos (`recommendation.reasons`) e as notas
   de cada instância (ex.: "cabe com gradient_checkpointing"), sem inventar números.
5. Se o usuário ajustar algo (instância, batch, tarefa...), grave com `set` e rode `size` (ou o
   `estimate`) de novo antes de seguir: reanalise os trade-offs do novo ajuste e diga o que
   mudou em relação à configuração anterior.
6. A decisão é do usuário. Deixe claro que são estimativas teóricas (erro de 30% a 50%) e que a
   quota mostrada pelo Service Quotas pode ser diferente do limite efetivo em contas novas.

O `estimate` também mostra a memória estimada da instância escolhida e avisa quando
provavelmente não cabe.

## Checkpoints

Ficam desligados por padrão (`checkpoints.enabled: false`). Antes do estimate, decida com base no
pedido se recomenda ligar, avise o usuário da recomendação e do motivo em uma frase, e só edite o
`job.yaml` com o ok dele.

Recomende ligar quando:
- `limits.use_spot: true`: sem checkpoint, uma interrupção recomeça o treino do zero;
- o treino deve passar de ~1 h (dataset grande, várias épocas, `max_run_seconds` alto);
- o usuário quer comparar ou retomar de um ponto intermediário do treino.

Recomende deixar desligado em testes curtos e smoke tests: o ganho é pequeno e cada checkpoint
gasta tempo de upload. Em LoRA cada checkpoint tem só o adapter (poucos MB).

Para ligar: `checkpoints.enabled: true`. Ajuste `save_steps` para salvar algumas vezes por hora de
treino (o padrão é 200) e `keep_last` para quantos manter (padrão 2). O train.py precisa salvar em
`IU_CHECKPOINT_DIR` e retomar do último checkpoint; o template já faz isso.

## Warm pool

Desligado por padrão (`warm_pool.keep_alive_minutes: 0`). Mantém a máquina ligada por até 60 min
depois do job para o próximo job compatível pular o provisionamento e o download da imagem.
Avise o usuário da recomendação e do motivo, e só edite o `job.yaml` com o ok dele.

- Recomende ligar quando o pedido indica vários jobs em sequência (ajuste de hiperparâmetros,
  comparação de variantes). Sugira um tempo curto (10 a 20 min) que cubra o intervalo entre jobs.
- Recomende deixar desligado em job único ou longo.
- Explique o custo: a AWS cobra instância e disco durante a espera; o plano mostra o valor.
- Não funciona com spot: ligar o warm pool exige `limits.use_spot: false` (o plano bloqueia).
- O reaproveitamento só acontece com a mesma role, instância, quantidade e disco. Se o plano
  mostrar pools disponíveis que não serão reaproveitados, sugira encerrá-los.
- Ao terminar de iterar: `iu-ai-engineer --json warm-pool list` e, com o ok do usuário,
  `iu-ai-engineer --json warm-pool stop <job>`.

## Fluxo

1. `iu-ai-engineer --json init <pasta> --name ... --project ... --model ... --train-data ...
   --instance-type ...` cria `job.yaml`, `train.py` e `requirements.txt` a partir do template.
   Não sobrescreve arquivos existentes sem `--force` (só use com o ok do usuário).
2. Ajustar o `job.yaml` conforme as respostas da árvore de decisão, de preferência com
   `iu-ai-engineer --json set chave=valor ... --job <pasta>/job.yaml` (valida antes de gravar e
   preserva os comentários). Ex.: `set hyperparameters.learning_rate=1e-4 limits.use_spot=false`.
3. A imagem é resolvida a partir de `framework` (versão e Python). Só preencha `image_uri` se o
   usuário precisar de uma DLC específica.
4. `iu-ai-engineer --json validate job.yaml`. Se houver violações, corrigir e repetir.
5. `iu-ai-engineer --json estimate job.yaml` gera o plano. Mostre ao usuário a config completa
   (hiperparâmetros incluídos), custo, limites, cache do modelo, avisos e bloqueios. Se ele quiser
   mudar algo, use `set` (ou edite o `job.yaml`) e rode o estimate de novo; nunca mude
   parâmetros só no comando. A seção "Diferente do template" mostra o que já foi mudado.
   Guarde o `hash` do plano aprovado.
6. Com o ok do usuário: `iu-ai-engineer --json submit job.yaml --yes --plan-hash <hash>`.
   Se der `plan_hash_mismatch`, o job.yaml ou o ambiente mudou: mostre o novo plano e peça o ok
   de novo. Em cache miss, veja abaixo.
   **Cache miss (`"status": "cache_pending"`):** o modelo não está no cache central e o submit
   iniciou o job de cache (CPU) em vez do treino. O treino ainda **não** foi enviado.
   - Explique de forma didática (veja "Como explicar ao usuário"): o modelo ainda não está na
     conta AWS, então primeiro ele é baixado do Hugging Face para o cache central e depois o
     treino começa; isso só acontece na primeira vez para este modelo e costuma levar de alguns
     minutos a ~15 min, conforme o tamanho; o job de cache já aparece no studio.
   - Repita **o mesmo comando** (`submit ... --yes --plan-hash <hash>`) a cada ~1 min. Enquanto o
     cache roda, ele responde `cache_pending` de novo (`cache_elapsed_seconds`), sem criar outro
     job; dê uma atualização curta ao usuário. Quando o cache terminar, o mesmo comando envia o
     treino (`"submitted": true`) e daí siga para o acompanhamento.
   - Se vier `submit_failed` dizendo que o job de cache falhou, mostre a causa e só rode de novo
     com `--retry-cache` depois do ok do usuário.
   - O comando nunca fica esperando o cache: não use `sleep` longo nem tente esperar dentro de um
     comando só.
7. Para acompanhar: você usa `iu-ai-engineer --json status <job>` (fase, passo, métricas, custo
   até agora; no fim, o relatório de tempo e custo) e conta o essencial no chat. Para o usuário
   ver por conta própria, o caminho padrão é o studio (seção abaixo). O painel no terminal,
   `iu-ai-engineer status <job> --watch`, é a opção para quem prefere o terminal.

## Acompanhar no studio

O studio é uma UI local no navegador (`http://127.0.0.1:7860`) com todos os runs, o detalhe ao
vivo de cada um e os gráficos do MLflow. Ofereça o studio logo depois do submit e sempre que o
usuário quiser ver o job, os gráficos ou os logs.

1. `iu-ai-engineer --json studio --check --job <job>` (ou o campo `studio` do `status --json`):
   - `running: true`: mande os links do resultado: `run_url` (aba Run do job) e `mlflow_url`
     (gráficos do MLflow do job). Não explique onde clicar; o link já abre no lugar certo.
   - `running: false`: peça ao usuário para rodar **no terminal dele** o `start_command` do
     resultado (já vem com bucket e profile) e, quando abrir, use o `run_url`. Se
     `bucket_known` for falso, inclua `--bucket <bucket de tracking>` no comando.
2. **Nunca suba o studio você mesmo**, nem em segundo plano: ele é um servidor que fica rodando
   até o usuário fechar e travaria ou morreria com a sua sessão.
3. O que dizer ao usuário, em uma ou duas frases:
   - aba **Run**: fase, passo, loss, custo até agora, linha do tempo das fases, memória da GPU
     real × estimada, onde fica o modelo treinado e os logs do CloudWatch;
   - botão **MLflow**, ao lado do nome do job: gráficos das métricas, hiperparâmetros,
     comparação de runs e artefatos;
   - **↻ Atualizar** força a leitura do job na hora.
4. Atrasos esperados (avise se o usuário estranhar): as métricas chegam em degraus de ~10
   passos, de 10 a 40 s depois de acontecerem; CPU e GPU vêm do CloudWatch com 1 a 2 min de
   atraso. Nos primeiros minutos o job está provisionando e baixando: ainda não há passos.
5. Problemas comuns:
   - "Uso da instância: sem permissão": falta `cloudwatch:GetMetricData` na política do
     usuário (guia de setup do projeto). O resto do studio funciona.
   - Job que não aparece: o studio sincroniza a cada 15 s; o `run_url` sincroniza o job na hora.

## Exemplo de job.yaml

O template fica em `src/iu_ai_engineer/templates/lora-sft/` (o `init` copia de lá).
