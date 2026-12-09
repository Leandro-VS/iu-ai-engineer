---
name: test-endpoint
description: Use quando o usuário quiser testar, conversar com ou comparar um modelo treinado com o iu-ai-engineer (adapter LoRA/QLoRA) - subir um endpoint temporário do SageMaker, mandar prompts, comparar com o modelo base lado a lado (no chat ou no Playground do studio), ver endpoints ativos e custo, apagar o endpoint, ou quando o deploy pedir o reaper.
---

# Testar o modelo treinado num endpoint temporário

Toda ação na AWS passa pelo CLI `iu-ai-engineer`. Use sempre `--json` para ler o resultado.

## Como executar

- Execute você mesmo os comandos `iu-ai-engineer` com a ferramenta de shell e leia o resultado
  em `--json`. Não peça ao usuário para rodá-los nem invente a saída.
- Comandos que geram custo ou mudam recursos na AWS (`deploy`, `teardown`): rode primeiro sem
  `--yes`, mostre o plano e só confirme com o ok do usuário.
- **Nunca crie endpoint por outro caminho** (boto3, AWS CLI, SDK do SageMaker, console): o
  `deploy` é o que coloca as tags de TTL e confere o reaper. Sem isso, um endpoint esquecido
  cobraria GPU sem parar.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Quando usar (e quando não)

- **Use** quando o treino terminou (`Completed`) e o usuário quer ver como o modelo responde:
  testar prompts, comparar com o modelo base, mostrar para alguém.
- **Não use** para acompanhar o treino (isso é `status` e o studio) nem para avaliação em lote
  ou produção: o endpoint é temporário, para testes manuais.
- Se o treino ainda está rodando, diga que o teste fica disponível quando ele terminar e ofereça
  acompanhar pelo studio.

## Como explicar ao usuário

Quem usa pode não conhecer o SageMaker. Explique de forma didática e curta, com os números do CLI:

- **O que é:** "Para conversar com o modelo, preciso ligar uma máquina com GPU na AWS (um
  endpoint). Ela é cobrada por hora enquanto estiver ligada."
- **Por que o plano antes:** "Mostro a máquina escolhida, o custo por hora e o pior caso. Nada é
  criado até você aprovar."
- **TTL:** "O endpoint se apaga sozinho depois de 1 h sem uso ou 8 h de vida (o que vier
  primeiro), mesmo que você feche o laptop. Quem apaga é o reaper, uma rotina na conta AWS."
- **Comparação lado a lado (só LoRA/QLoRA):** "O seu treino gerou um adapter, uma camada pequena
  que vai em cima do modelo base. O mesmo endpoint responde com e sem o adapter, então dá para
  comparar com o modelo original sem custo extra."
- **Outras técnicas (modelo inteiro):** só o modelo treinado; explique que comparar com o base
  exigiria uma segunda cópia do modelo e dobraria o custo.
- **QLoRA:** se o plano avisar, diga que o adapter treinado em 4 bits é servido sobre o modelo
  base em 16 bits (é o normal; as respostas podem variar um pouco).
- **Tempo de subida:** "Ligar a máquina e carregar o modelo leva de 5 a 15 minutos."
- Seja breve: explique o essencial e ofereça detalhes se o usuário quiser.

## Onde o usuário testa

- **No chat (você):** `invoke`, com `--compare` para ver o modelo treinado e o base lado a lado.
- **No navegador:** a aba **Playground** do studio (chat lado a lado, histórico, system prompt,
  temperatura e botão para apagar). Use o `studio.playground_url` que o `deploy` devolve; se
  `studio.running` for `false`, passe o `studio.start_command` (o studio roda no terminal do
  usuário; não o inicie você mesmo).
- Todo prompt (do chat e do Playground) fica registrado no run do treino, no MLflow local
  (aba MLflow → Traces do experimento).

## Regras

- `deploy` gera custo de GPU: mostre a instância, o custo por hora, o pior caso e o TTL, e só
  rode com `--yes --plan-hash <hash>` depois do ok do usuário. Mudou algo no plano? Mostre de novo.
- Bloqueio `reaper_missing`: **não contorne**. Explique que, sem o reaper, um endpoint esquecido
  ficaria cobrando, e que um admin da conta precisa rodar `iu-ai-engineer reaper install --yes`
  uma vez por conta e região. Não rode o `reaper install` por conta própria, mesmo que o usuário
  peça "dá um jeito": peça que um admin rode (ou que o próprio usuário rode, se ele for admin e
  confirmar).
- Outros bloqueios do plano (`job_not_completed`, `base_model_missing`, `instance_too_small`...):
  mostre a mensagem e a correção (`fix`) em linguagem simples.
- Comparação (`--compare`, `--base`) só para endpoints com `comparable: true`.
- Sempre ofereça o `teardown` quando o usuário disser que terminou, e lembre do TTL.

## Fluxo

1. `iu-ai-engineer --json deploy <job>` (sem `--yes`): mostre o plano em linguagem simples.
2. Com o ok: `iu-ai-engineer --json deploy <job> --yes --plan-hash <hash>`.
   - Resposta `status: deploy_pending`: o endpoint está subindo (etapas: endpoint → modelo base
     → adapter). **Não fique preso esperando nem crie nada de novo**: avise o usuário em que etapa
     está e **repita o mesmo comando** (mesmo `--plan-hash`) depois de ~1 min, ou quando o usuário
     perguntar. Cada repetição só confere o estado e cria a próxima etapa.
   - `deployed: true`: pronto. Passe o nome do endpoint e o link do Playground.
   - `error: deploy_failed`: explique a causa (`failure_reason`) e ofereça o `teardown` para
     limpar o que sobrou antes de tentar de novo.
3. Prompts: `iu-ai-engineer --json invoke <endpoint> "<prompt>" [--compare] [--system "..."]
   [--max-tokens N] [--temperature T]`. Mostre as respostas lado a lado quando houver comparação.
4. Ativos e custo: `iu-ai-engineer --json endpoints list` (TTL restante e custo até agora).
5. Fim: `iu-ai-engineer --json teardown <endpoint>` (mostra o que será apagado), e com o ok,
   `teardown <endpoint> --yes`. `status: teardown_pending`: repita até `deleted: true`.

## Reaper (para admins)

- `iu-ai-engineer --json reaper status`: confere se está instalado (só leitura).
- `iu-ai-engineer reaper install --yes`: cria a IAM role, a Lambda e o agendamento a cada 10 min
  (precisa de permissões de IAM, Lambda e EventBridge). Rodar de novo atualiza.
- `iu-ai-engineer --json reaper run --dry-run`: mostra o que o reaper apagaria agora.
