---
name: sagemaker-training
description: Use quando o usuário quiser criar, configurar, validar ou submeter um treino ou fine-tuning de LLM (SFT com LoRA ou QLoRA) no SageMaker Training Job com o iu-ai-engineer.
---

# Criar e submeter um fine-tuning no SageMaker

Toda ação na AWS passa pelo CLI `iu-ai-engineer`. Use sempre `--json` para ler o resultado.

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
3. **Instância:** só as disponíveis na conta e na região default, com quota livre.
4. **Dados:** dataset em `s3://`, no formato JSONL (chat ou instruction).
5. **Custo:** limites default (duração máxima, teto de custo, spot com checkpoint). O usuário
   pode aprovar ou editar.

TODO(F1): referências com tabela modelo × instância e hiperparâmetros por tarefa
(insumos: doc do SDK v3 e repo amazon-sagemaker-examples).

## Fluxo

1. `iu-ai-engineer init` para criar `job.yaml` e `train.py` a partir do template.
2. Ajustar o `job.yaml` conforme as respostas da árvore de decisão.
3. `iu-ai-engineer images resolve <framework> <instance_type>` e gravar `image_uri`.
4. `iu-ai-engineer --json validate job.yaml`. Se houver violações, corrigir e repetir.
5. `iu-ai-engineer --json estimate job.yaml` e mostrar plano, custo e limites ao usuário.
6. Com o ok do usuário: `iu-ai-engineer --json submit job.yaml --yes`.
7. Indicar `iu-ai-engineer studio` para acompanhar o treino.

## Exemplo de job.yaml

Veja `examples/lora-sft/job.yaml` no repositório do iu-ai-engineer.
