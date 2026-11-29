---
name: sagemaker-training
description: Use quando o usuário quiser criar, configurar, validar ou submeter um treino ou fine-tuning de LLM (SFT com LoRA ou QLoRA) no SageMaker Training Job com o iu-ai-engineer.
---

# Criar e submeter um fine-tuning no SageMaker

Toda ação na AWS passa pelo CLI `iu-ai-engineer`. Use sempre `--json` para ler o resultado.

## Como executar

- Execute você mesmo os comandos `iu-ai-engineer` com a ferramenta de shell e leia o resultado
  em `--json`. Não peça ao usuário para rodá-los nem invente a saída.
- Comandos que geram custo ou mudam recursos na AWS (`submit`, `deploy`, `teardown`): rode
  primeiro sem `--yes`, mostre o plano e só confirme com o ok do usuário.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Regras

- Gere só código do SageMaker Python SDK **v3** (`ModelTrainer`). Nunca use `Estimator`,
  `sagemaker.pytorch` ou outras classes do v2.
- Nunca escreva URI de imagem ou versão de framework de memória: use `iu-ai-engineer images resolve`.
- Comandos que geram custo (`submit`, `deploy`) só rodam com `--yes` **depois** do ok explícito
  do usuário. Antes, mostre o plano, o custo estimado e os limites.
- Pedidos fora do escopo da v1 (DPO, full fine-tuning, multi-GPU) recebem "ainda não suportado".

## Árvore de decisão

1. **Tarefa:** SFT com LoRA (`sft-lora`) ou QLoRA (`sft-qlora`).
2. **Modelo e tamanho:** o modelo precisa caber em uma GPU na v1. QLoRA reduz memória.
   O `base_model` pode ser um ID do Hub (`org/nome`) ou uma URI `s3://`. Para modelos do Hub,
   o cache central em `models/` é usado por padrão: não baixe o modelo no laptop nem o
   envie ao S3 à mão. Se o modelo ainda não estiver no cache, o `submit` roda um job de
   cache em CPU antes do treino (avise o usuário que a primeira vez demora mais).
3. **Instância:** só as disponíveis na conta e na região default, com quota livre.
4. **Dados:** dataset em `s3://`, no formato JSONL (chat ou instruction).
5. **Custo:** limites default (duração máxima, teto de custo, spot com checkpoint). O usuário
   pode aprovar ou editar.

TODO(F1): referências com tabela modelo × instância e hiperparâmetros por tarefa
(insumos: doc do SDK v3 e repo amazon-sagemaker-examples).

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

## Fluxo

1. `iu-ai-engineer init` para criar `job.yaml` e `train.py` a partir do template.
2. Ajustar o `job.yaml` conforme as respostas da árvore de decisão.
3. `iu-ai-engineer images resolve <framework> <instance_type>` e gravar `image_uri`.
4. `iu-ai-engineer --json validate job.yaml`. Se houver violações, corrigir e repetir.
5. `iu-ai-engineer --json estimate job.yaml` gera o plano. Mostre ao usuário a config completa
   (hiperparâmetros incluídos), custo, limites, cache do modelo, avisos e bloqueios. Se ele quiser
   mudar algo, edite o `job.yaml` e rode o estimate de novo; nunca mude parâmetros só no comando.
   Guarde o `hash` do plano aprovado.
6. Com o ok do usuário: `iu-ai-engineer --json submit job.yaml --yes --plan-hash <hash>`.
   Se der `plan_hash_mismatch`, o job.yaml ou o ambiente mudou: mostre o novo plano e peça o ok
   de novo. Em cache miss, o submit roda antes o job de cache e pode levar alguns minutos.
7. Indicar `iu-ai-engineer studio` para acompanhar o treino.

## Exemplo de job.yaml

Veja `examples/lora-sft/job.yaml` no repositório do iu-ai-engineer.
