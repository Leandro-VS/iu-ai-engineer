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

## Regras

- Nunca escreva URI de imagem, versão de framework ou versão de CUDA de memória.
- Resolva com `iu-ai-engineer --json images resolve <framework> <instance_type>`.
  Sem versão pedida pelo usuário, o comando escolhe a mais recente compatível e com suporte.
- O `validate` rejeita qualquer `image_uri` fora do catálogo.

## Compatibilidade do requirements.txt

- Não reinstalar `torch` nem pacotes CUDA: eles já vêm na imagem.
- Comparar as versões de `transformers`, `peft`, `trl` e `accelerate` pedidas com as que o
  catálogo informa para a imagem. Se divergirem, preferir as da imagem.

TODO(F2): o catálogo (`catalogs/image_catalog.json`) ainda está vazio; gerar com
`knowledge/scripts/build_catalog.py`.
