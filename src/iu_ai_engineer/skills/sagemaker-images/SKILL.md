---
name: sagemaker-images
description: Use quando for preciso escolher a imagem (DLC) de treino ou de inferência de um job do iu-ai-engineer, ou checar se o requirements.txt é compatível com a imagem escolhida.
---

# Imagens nativas da AWS (DLCs)

Na v1 só são aceitas imagens nativas da AWS que estejam no catálogo gerado do pacote.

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

- Nunca escreva URI de imagem, versão de framework ou versão de CUDA de memória.
- A imagem vem do catálogo gerado (`catalogs/image_catalog.json`): o plano resolve a partir de
  `framework.version` e `framework.py_version` do `job.yaml`. Prefira isso a fixar `image_uri`.
- Para consultar: `iu-ai-engineer --json images list` (versões com patches da AWS; `--all` mostra
  todas) e `iu-ai-engineer --json images resolve <instance_type> [--version ...] [--py-version ...]`.
- O plano bloqueia `image_uri` fora do catálogo e avisa quando a versão está perto do fim ou fora
  do período de patches da AWS. Nesse caso, recomende ao usuário a versão mais recente e explique
  o motivo (correções de segurança e de bugs), mas a decisão é dele.
- Ao trocar de versão, confira o `py_version` correspondente no `images list` (ex.: 2.10.0 usa
  py313).

## Compatibilidade do requirements.txt

- Não reinstalar `torch` nem pacotes CUDA: eles já vêm na imagem.
- O template instala `transformers`, `peft` e `accelerate` (e `bitsandbytes` no QLoRA) pelo
  requirements. Mantenha as faixas de versão do template, a menos que o usuário precise de outra.

## Atualizar o catálogo

O catálogo é regenerado pelo mantenedor do pacote com
`uv run python knowledge/scripts/build_catalog.py` (lê o SDK instalado e os dados das DLCs no
GitHub da AWS) e sai numa nova versão do pacote.
