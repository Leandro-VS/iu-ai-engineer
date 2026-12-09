---
name: test-endpoint
description: Use quando o usuário quiser testar um modelo treinado com o iu-ai-engineer subindo um endpoint temporário do SageMaker, enviando prompts e apagando o endpoint depois.
---

# Testar o modelo num endpoint temporário

## Como executar

- Execute você mesmo os comandos `iu-ai-engineer` com a ferramenta de shell e leia o resultado
  em `--json`. Não peça ao usuário para rodá-los nem invente a saída.
- Comandos que geram custo ou mudam recursos na AWS (`submit`, `deploy`, `teardown`): rode
  primeiro sem `--yes`, mostre o plano e só confirme com o ok do usuário.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Regras

- `deploy` gera custo de GPU: mostre a instância, o custo por hora e o TTL, e só rode com
  `--yes` depois do ok do usuário.
- Todo endpoint nasce com TTL: apagado após **1 h sem invocações** ou **8 h de vida**,
  o que vier primeiro. O reaper na AWS faz isso mesmo com o laptop desligado.
- Sempre ofereça o `teardown` quando o usuário terminar os testes.

## Fluxo

1. `iu-ai-engineer --json deploy <job> ` para ver o plano (sem `--yes`).
2. Com o ok do usuário: `iu-ai-engineer --json deploy <job> --yes`.
3. `iu-ai-engineer --json invoke <endpoint> "<prompt>"` para cada prompt de teste.
   Os prompts e respostas ficam registrados no run do MLflow local.
4. `iu-ai-engineer --json teardown <endpoint>` ao terminar.

## Situação atual

Ainda não implementado: `deploy`, `invoke` e `teardown` respondem `not_implemented` (fase F4,
adiada para a conta da empresa). Se o usuário pedir para testar o modelo:
- explique que o teste num endpoint ainda não está disponível no iu-ai-engineer;
- **não crie endpoint por outro caminho** (boto3, AWS CLI, SDK, console): sem o TTL e o reaper,
  um endpoint esquecido cobraria GPU sem parar;
- o modelo treinado fica no S3 (`ModelArtifacts` do job; o studio mostra onde).

TODO(F4): implementação de referência (conta de teste) no branch `f4-playground-conta-teste`.
