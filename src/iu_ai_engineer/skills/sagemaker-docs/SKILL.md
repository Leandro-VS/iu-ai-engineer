---
name: sagemaker-docs
description: Use quando o usuário perguntar como funciona um parâmetro, classe ou API do SageMaker Python SDK v3 (ModelTrainer, Compute, warm pool, checkpoints, input modes, variáveis SM_*), do transformers (TrainingArguments), do PEFT/LoRA, do bitsandbytes/QLoRA, das imagens DLC ou do boto3, ou qual técnica de fine-tuning usar (SFT, DPO, RLVR, RLAIF). Responde com a documentação indexada e versionada do iu-ai-engineer.
---

# Responder com a documentação indexada

O iu-ai-engineer traz um corpus de documentação com versões fixadas (as mesmas que o projeto
usa): SDK v3 do SageMaker, transformers, PEFT, bitsandbytes, DLCs, guias da AWS e referências das
skills da AWS. Responda com base nele, e não de memória: a memória mistura versões (ex.: SDK v2 e
v3) e APIs que mudaram.

## Como executar

- Execute você mesmo os comandos com a ferramenta de shell e leia o resultado em `--json`.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Passos

1. Busque em inglês, com os termos da API:
   `iu-ai-engineer --json docs search "<termos>" [--tag <etiqueta>]`.
   Etiquetas úteis: `sdk-v3`, `training`, `peft`, `qlora`, `images`, `troubleshooting`, `boto3`,
   `auth`, `techniques`, `aws-skills`. `iu-ai-engineer --json docs sources` lista as fontes e
   versões.
2. Leia o trecho inteiro dos melhores resultados: `iu-ai-engineer --json docs show <id>`.
3. Responda com base nos trechos e diga a fonte e a versão (ex.: "SDK v3.30, `Compute`" ou
   "PEFT 0.22, guia de quantização").
4. Se a busca não trouxer nada relevante, tente outros termos uma vez. Se ainda assim não achar,
   diga que não encontrou na documentação indexada e deixe claro quando a resposta for de
   conhecimento geral.

## Regras

- Código de exemplo só no SDK v3 (`ModelTrainer`). Nunca `Estimator`, `sagemaker.pytorch` ou
  `.fit()` do v2.
- Escolha de técnica: busque com `--tag techniques` e recomende com os critérios do trecho (tipo
  de resposta esperada e dados disponíveis). Diga o que a v1 do iu-ai-engineer suporta hoje (SFT
  com LoRA ou QLoRA) e, quando fizer sentido, como chegar perto disso com SFT.
- Se a pergunta virar ação (criar, estimar ou submeter um job), siga a skill
  `sagemaker-training`.
