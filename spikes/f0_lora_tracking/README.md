# Spike F0: LoRA + tracking via S3 + cache de modelos

Valida o caminho mais arriscado do design antes do `submit` completo:
- um training job real gravando métricas no S3 no formato do contrato;
- um poller local lendo só o que é novo;
- o cache central de modelos em `models/` (cache miss → job de cache em CPU → treino lendo do S3).

## O que o spike responde

| Pergunta | Onde ver |
| --- | --- |
| A execution role dedicada funciona com o profile `iu-ds`? | Os jobs sobem sem erro de permissão |
| O boto3 vem na DLC de treino? | `environment.json` do run (campo `boto3`) |
| O contrato de tracking funciona de ponta a ponta? | `poll.py` mostra as métricas enquanto o job roda |
| O cache de modelos funciona? | 1ª execução: `cache: miss` + job `iu-model-cache-*`; 2ª: `cache: hit` e `model_source: s3-channel` |
| Quanto tempo foi infraestrutura e quanto foi treino? | Seção "Tempo" no fim do `poll.py` |
| Quanto custou? | Seção "Custo estimado" no fim do `poll.py` (precisa de `pricing:GetProducts` no `iu-ds`) |

## Como rodar

Pré-requisitos: conta configurada conforme `docs/setup-conta-aws-teste.md` (profile `iu-ds`,
bucket do projeto e role `iu-ai-engineer-sagemaker-exec`). O job de cache roda em
`ml.m5.xlarge`: confira se essa quota de training é maior que 0.

```bash
uv sync --group spike

# 1. Ver o plano (inclui se o modelo está ou não no cache) sem submeter nada
uv run --group spike python spikes/f0_lora_tracking/launch.py --profile iu-ds --dry-run

# 2. Teste rápido e barato (g4dn, até 10 min de treino)
uv run --group spike python spikes/f0_lora_tracking/launch.py --profile iu-ds \
  --instance-type ml.g4dn.xlarge --max-run-seconds 600 --max-steps 30

# 3. Acompanhar (o launch.py imprime este comando com o nome do job)
uv run python spikes/f0_lora_tracking/poll.py <job-name> --profile iu-ds --bucket <bucket>
```

Na primeira execução o modelo não está no cache: o `launch.py` roda o job de cache, espera
ele terminar e só então submete o treino. Rodando o passo 2 de novo, o plano mostra
`cache: hit` e o treino vai direto.

Opções úteis do `launch.py`:

| Opção | Efeito |
| --- | --- |
| `--model-source hub` | Sem cache: o treino baixa direto do Hub |
| `--model-s3-uri s3://...` | Usa um modelo que já está no S3 |
| `--model-id` / `--model-revision` | Outro modelo do Hub ou uma revision fixa (branch, tag ou commit) |
| `--instance-type ml.g6.xlarge` | GPU L4 com bf16 (default) |
| `--spot` | Managed spot training com checkpoint |

## Onde ficam os artefatos (bucket único do projeto)

| Caminho | Conteúdo |
| --- | --- |
| `datasets/spike-f0/train.jsonl` | Dataset sintético (contas simples) |
| `models/huggingface/<org>/<modelo>/<commit>/` | Cache do modelo + `_COMPLETE` com o manifesto |
| `runs/<job>/` | Métricas, status, `environment.json`, `eval/summary.json`, `_DONE` |
| `sagemaker/<job>/` | Código enviado pelo SDK e o adapter LoRA treinado (`output/model.tar.gz`) |

Este spike é descartável: o que funcionar aqui vira o `submit` e o `models cache` da F1.
