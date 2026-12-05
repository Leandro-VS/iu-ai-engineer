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

## Documentação

Antes de usar um parâmetro ou API que não esteja no template (SDK v3, `TrainingArguments`, PEFT,
bitsandbytes, variáveis `SM_*`), consulte a documentação indexada, na versão que o projeto usa:

- `iu-ai-engineer --json docs search "<termos em inglês>" [--tag sdk-v3|peft|qlora|memory|images|troubleshooting|boto3|aws-skills]`
- `iu-ai-engineer --json docs show <id>` para ler o trecho inteiro.

Baseie a resposta no trecho encontrado e diga ao usuário a fonte e a versão (ex.: "PEFT 0.22,
guia de quantização"). Se a busca não trouxer nada, diga que não encontrou na documentação
indexada em vez de responder de memória. Nunca use APIs da v2 do SDK (`Estimator`, `.fit()`).

## Passos

Só comandos de leitura durante o diagnóstico. Não resubmeta, não pare o job, não mexa em quota
nem em IAM sem o ok do usuário.

1. `iu-ai-engineer --json status <job>`: estado, fases (`SecondaryStatusTransitions`), instância e
   `FailureReason`. Se vier o campo `error` (gravado pelo `train.py` em `error.json`), ele já traz
   o código, a causa e a correção: explique ao usuário com essas palavras, sem trocar pela sua
   interpretação.
2. `iu-ai-engineer --json logs <job>` para ler o fim dos logs do CloudWatch. Procure a primeira
   linha decisiva do traceback (não a última repetição do erro).
3. `iu-ai-engineer --json metrics <job>` para ver se o heartbeat parou (job travado) ou se a loss
   virou NaN/Inf.
4. Classificar a falha pela tabela abaixo e propor a correção ao usuário antes de resubmeter.
5. Se o `submit` falhou antes de existir job (sem nome de job), o erro do `submit` é a evidência:
   não procure logs.

## Falhas comuns

| Sintoma | Categoria | Causa provável | Correção |
| --- | --- | --- | --- |
| `CUDA out of memory` | Memória da GPU | Modelo ou batch grandes demais para a GPU | Reduzir batch (com gradient accumulation), ativar gradient checkpointing, reduzir `max_length`, usar QLoRA ou instância maior. Rode `size` para comparar |
| Exit code 137 ou `Killed`, sem erro de CUDA | Memória do host | Faltou RAM da instância (ex.: ao carregar o modelo ou com muitos workers no dataloader) | Instância com mais RAM, menos workers no dataloader, QLoRA (carrega menos em 16 bits) |
| `error.code: torch-replaced` | Imagem | O pip trocou o torch da imagem ao instalar o requirements | Tirar torch do requirements e fixar a versão do pacote que pediu outro torch |
| `error.code: cuda-mismatch` | Imagem | torch ou pacotes `nvidia-*` instalados pelo requirements | Não instalar torch nem `nvidia-*`: já vêm na imagem |
| `error.code: gpu-too-old` | Imagem | GPU com compute capability abaixo de 7.5 numa imagem com CUDA 13 | Trocar a instância (g4dn, g5, g6, g6e, p4d, p5) |
| `error.code: bitsandbytes-unavailable` | Imagem | QLoRA sem bitsandbytes compatível com o CUDA da imagem | Usar o `requirements-qlora.txt` com `bitsandbytes>=0.49` |
| `AlgorithmError`, `ModuleNotFoundError`, erro de import ou de dependência | Código ou container | Erro no `train.py` ou num pacote do requirements | Usar o `FailureReason` e a primeira linha decisiva do traceback; corrigir o código ou a dependência |
| Loss `nan` ou `inf`, sem erro de infraestrutura | Configuração do treino | Learning rate alto, dados com problema ou precisão numérica (fp16 sem bf16) | Baixar o learning rate, conferir os dados, usar bf16 quando a GPU suporta |
| `ValidationException` no `submit` (sem job criado) | Submissão | Campo rejeitado pela API (nome, canal, imagem, instância) | Corrigir o campo apontado e rodar `estimate` de novo |
| `ResourceLimitExceeded` | Quota | Sem quota para a instância na região | Escolher outra instância com quota ou pedir aumento em Service Quotas. Não troque a instância sozinho: mostre os valores pedido e atual |
| Muito tempo em `Starting`/`Pending` com quota disponível | Capacidade | Falta de capacidade da AWS para a instância na região | Esperar, tentar outra instância compatível ou outro horário |
| `AccessDenied` no S3, ECR ou KMS, ou erro de `iam:PassRole` | IAM | Role sem permissão no bucket, na imagem ou na chave, ou o usuário sem permissão de passar a role | Conferir as permissões da execution role e o `iam:PassRole` do usuário |
| `NoSuchKey`, canal vazio ou registros inválidos | Dados | URI do dataset errado, dataset em outra região ou JSONL fora do formato | Corrigir o URI ou o formato (`prompt` e `completion`); dados e job na mesma região |
| Job interrompido com spot | Spot | Capacidade spot reclamada | Confirmar checkpoint configurado; aumentar a duração máxima de espera ou desativar spot |
| Heartbeat parado sem erro | Travado | Processo travado (ex.: NCCL, dataloader) | Ver os últimos logs; reduzir workers do dataloader |
| `InternalServerError` com o código saudável | Serviço | Falha interna da AWS | Tentar de novo só uma vez; se repetir, ver "Sem causa encontrada" |

## Como responder

Comece com uma ou duas frases em linguagem simples para quem não conhece a AWS: o que deu errado,
o que isso significa (ex.: "a GPU dessa máquina não tem memória para esse modelo com esse
batch") e qual a correção sugerida. Explique termos técnicos na primeira vez que aparecerem.
Depois, os detalhes:

1. Job, estado e linha do tempo das fases (com tempo em cada uma).
2. Categoria da falha e a evidência: o `FailureReason` e uma ou duas linhas decisivas do log.
3. A correção, da mais segura para a mais arriscada, com o comando `set` quando for mudança no
   `job.yaml`. A resubmissão segue o fluxo normal (plano e ok do usuário).
4. **Não verificado:** liste o que não foi conferido (ex.: métricas de sistema da instância,
   permissões da role, conteúdo do dataset), para o usuário saber o limite do diagnóstico.

Se a evidência não bastar, diga isso e indique a próxima leitura a fazer, em vez de adivinhar.

**Sem causa encontrada.** Se, depois de descartar configuração, IAM, quota, dados e container,
sobrar só um erro interno, prepare (sem abrir) um rascunho de chamado para o suporte da AWS com:
conta e região, nome do job, janela da falha em UTC e as fases, o `FailureReason` e as linhas de
log decisivas (sem dados sensíveis), a versão do SDK e a URI da imagem, o que foi verificado e o que
não foi, e o pedido: identificar a falha interna e confirmar se é seguro tentar de novo. O usuário
revisa e decide se abre.

A tabela, a ordem de coleta de evidências e o formato da resposta foram adaptados da skill
`aws-ai-ml` da AWS (aws/agent-toolkit-for-aws, Apache-2.0; ver `THIRD_PARTY_NOTICES.md`). Para os
detalhes originais: `iu-ai-engineer --json docs search "<termos>" --tag aws-skills`.

TODO(adiado): enriquecer a tabela com logs reais de jobs internos que falharam
(fontes internas ainda não preenchidas).
