---
name: sagemaker-training
description: Use para treino e fine-tuning de LLM (SFT com LoRA ou QLoRA) no SageMaker com o iu-ai-engineer - criar ou editar o job.yaml, ver o plano e o custo, escolher ou dimensionar a máquina (qual instância ou GPU, a mais barata que serve, se cabe na memória), submeter, acompanhar status, progresso, métricas e custo de um job, pré-carregar um modelo no cache central de modelos (S3), checkpoints e warm pool.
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
- Pedidos fora do escopo da v1 (DPO, full fine-tuning, multi-GPU) recebem "ainda não suportado".
- Se o usuário perguntar qual técnica usar (SFT, DPO, RLVR, RLAIF) ou pedir uma não suportada,
  consulte `iu-ai-engineer --json docs search "<objetivo do usuário> technique" --tag techniques`
  e explique a recomendação com os critérios do trecho (tipo de resposta esperada e dados
  disponíveis), citando a fonte. Deixe claro o que a v1 suporta hoje (SFT com LoRA ou QLoRA) e,
  quando fizer sentido, como chegar lá com SFT (ex.: montar respostas de referência no tom certo).

## Árvore de decisão

1. **Tarefa:** SFT com LoRA (`sft-lora`) ou QLoRA (`sft-qlora`). Recomende QLoRA quando o
   modelo em 16 bits não cabe na GPU escolhida ou para usar uma instância menor; explique o
   trade-off: cerca de 1/4 da memória dos pesos, treino um pouco mais lento e uma pequena perda
   de qualidade em relação ao LoRA. No QLoRA o template aplica o adapter em todas as camadas
   lineares (`lora_target_modules` vazio) e o submit instala o bitsandbytes pelo
   `requirements-qlora.txt`. `gradient_checkpointing: true` reduz mais a memória (~20% mais lento).
2. **Modelo e tamanho:** o modelo precisa caber em uma GPU na v1. QLoRA reduz memória.
   O `base_model` pode ser um ID do Hub (`org/nome`) ou uma URI `s3://`. Para modelos do Hub,
   o cache central em `models/` é usado por padrão: não baixe o modelo no laptop nem o
   envie ao S3 à mão. Se o modelo ainda não estiver no cache, o `submit` roda um job de
   cache em CPU antes do treino (avise o usuário que a primeira vez demora mais).
   Para ver o que já está no cache: `iu-ai-engineer --json models list`. Para pré-carregar um
   modelo antes (ex.: enquanto o usuário prepara o dataset): `iu-ai-engineer --json models
   cache <org/modelo>` mostra o plano; rode com `--yes` só com o ok do usuário.
3. **Instância:** só as disponíveis na conta e na região default, com quota livre.
4. **Dados:** dataset em `s3://`, no formato JSONL (chat ou instruction).
5. **Custo:** limites default (duração máxima, teto de custo, spot com checkpoint). O usuário
   pode aprovar ou editar.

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
   de novo. Em cache miss, o submit roda antes o job de cache e pode levar alguns minutos.
7. Para acompanhar: você usa `iu-ai-engineer --json status <job>` (fase, passo, métricas, custo
   até agora; no fim, o relatório de tempo e custo). Sempre que mostrar o status de um job em
   andamento, termine indicando ao usuário `iu-ai-engineer status <job> --watch` (painel ao vivo
   no terminal). O studio entra na F3.

## Exemplo de job.yaml

O template fica em `src/iu_ai_engineer/templates/lora-sft/` (o `init` copia de lá).
