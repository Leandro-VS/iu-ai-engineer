---
name: debug-training-job
description: Use quando um training job do iu-ai-engineer falhar, travar ou ficar parado, para diagnosticar a causa pelos logs, status e métricas e propor a correção.
---

# Diagnosticar um training job

## Como executar

- Execute você mesmo os comandos `iu-ai-engineer` com a ferramenta de shell e leia o resultado
  em `--json`. Não peça ao usuário para rodá-los nem invente a saída.
- Comandos que geram custo ou mudam recursos na AWS (`submit`, `deploy`, `teardown`): rode
  primeiro sem `--yes`, mostre o plano e só confirme com o ok do usuário.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Passos

1. `iu-ai-engineer --json status <job>` para ver o estado e o `FailureReason`.
2. `iu-ai-engineer --json logs <job>` para ler o fim dos logs do CloudWatch.
3. `iu-ai-engineer --json metrics <job>` para ver se o heartbeat parou (job travado).
4. Classificar a falha pela tabela abaixo e propor a correção ao usuário antes de resubmeter.

## Falhas comuns

| Sintoma | Causa provável | Correção |
| --- | --- | --- |
| `CUDA out of memory` | Modelo ou batch grandes demais para a GPU | Reduzir batch, ativar gradient checkpointing, usar QLoRA ou instância maior |
| `ResourceLimitExceeded` | Sem quota para a instância na região | Escolher outra instância com quota ou pedir aumento em Service Quotas |
| `AccessDenied` no S3 ou ECR | Role sem permissão no bucket ou na imagem | Conferir as permissões da role do job |
| Job interrompido com spot | Capacidade spot reclamada | Confirmar checkpoint configurado; aumentar a duração máxima de espera ou desativar spot |
| Heartbeat parado sem erro | Processo travado (ex.: NCCL, dataloader) | Ver os últimos logs; reduzir workers do dataloader |

TODO(adiado): enriquecer a tabela com logs reais de jobs internos que falharam
(fontes internas ainda não preenchidas).
