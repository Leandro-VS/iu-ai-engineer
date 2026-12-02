---
name: aws-auth
description: Use quando o usuário pedir um diagnóstico do iu-ai-engineer, quiser verificar o ambiente ou precisar configurar, trocar ou diagnosticar as credenciais AWS (profile da AWS CLI ou variáveis de ambiente) para usar o iu-ai-engineer, ou quando `iu-ai-engineer doctor` falhar.
---

# Autenticação AWS para o iu-ai-engineer

O iu-ai-engineer usa a cadeia de credenciais nativa da máquina: o profile da AWS CLI
ou as variáveis de ambiente. Ele nunca guarda credenciais.

## Como executar

- Execute você mesmo os comandos `iu-ai-engineer` com a ferramenta de shell e leia o resultado
  em `--json`. Não peça ao usuário para rodá-los nem invente a saída.
- Comandos que geram custo ou mudam recursos na AWS (`submit`, `deploy`, `teardown`): rode
  primeiro sem `--yes`, mostre o plano e só confirme com o ok do usuário.
- Se o comando `iu-ai-engineer` não existir, ele se instala com `uv tool install iu-ai-engineer`
  (é um pacote Python, não npm).

## Regras

- Nunca peça, leia ou escreva chaves de acesso no chat ou em arquivos do repo.
  O usuário exporta as credenciais no próprio terminal.
- Sempre comece executando você mesmo `iu-ai-engineer --json doctor` e use o resultado para decidir o próximo passo.

## Diagnóstico pelo `doctor`

Na primeira resposta, diga qual é a correção (ex.: "a sessão SSO expirou: é refazer o
`aws sso login`") e só depois os detalhes. Não comece pedindo para o usuário checar coisas.

| Sintoma no `doctor` | Causa provável | O que orientar |
| --- | --- | --- |
| "Nenhuma credencial encontrada" | Sem login | Seguir "Como fazer login" abaixo |
| "inválida ou expirada" com profile SSO | Sessão do IAM Identity Center venceu | `aws sso login --profile <perfil>` |
| "inválida ou expirada" sem SSO | Sessão temporária venceu | `aws login` (ou `aws login --profile <perfil>`) |
| SSO falha mesmo depois do login | Token em cache corrompido, autorização revogada ou mudança no Identity Center | Refazer `aws sso login`; se persistir, apagar o cache em `~/.aws/sso/cache/` e logar de novo; mudanças no Identity Center são com o administrador |
| `env_credentials_set` não vazio e conta errada | Variáveis `AWS_*` antigas no shell têm prioridade sobre o profile | `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN` e tentar de novo |
| "sem região definida" | Profile sem região | `export AWS_REGION=<região>` ou `aws configure set region <região> --profile <perfil>` |
| Conta ou identidade diferente da esperada | Profile errado ativo | Usar o profile certo: `export AWS_PROFILE=<perfil>` |

## Como fazer login

Antes de orientar, rode você mesmo `aws --version` e, se precisar, `aws configure list-profiles`
(só leitura, sem segredo) para saber se a CLI existe e se há profiles SSO.

1. **Empresa com IAM Identity Center (SSO).** Respeite o fluxo SSO do usuário; não troque por
   outro comando.
   - Primeira vez: `aws configure sso` (pede a URL de início e a região do SSO).
   - Renovar a sessão: `aws sso login --profile <perfil>` e `export AWS_PROFILE=<perfil>`.
   - Sem navegador na máquina: `aws sso login --profile <perfil> --no-browser`.
2. **Sem SSO.** `aws login` (AWS CLI 2.32.0 ou mais nova) gera credenciais temporárias que se
   renovam sozinhas. Para outra conta ou um segundo profile: `aws login --profile <perfil>`. Sem
   navegador: `aws login --remote`. Se depois do login der erro de permissão, a identidade precisa
   da policy gerenciada `SignInLocalDevelopmentAccess` (pedir ao administrador).
3. **Chaves de longo prazo (`AKIA...`) ou variáveis de ambiente:** só se o usuário pedir ou não
   tiver outra opção. Explique que chaves de longo prazo não expiram e ficam salvas no disco. O
   usuário exporta `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` (se for
   temporária) e `AWS_REGION` no próprio terminal; você nunca vê os valores.
4. Os comandos de login abrem o navegador e não expõem segredos no chat: você pode oferecer rodar
   `aws sso login` ou `aws login`. Com o ok do usuário, rode e peça para ele concluir no navegador.
5. Rodar `iu-ai-engineer --json doctor` de novo para confirmar conta, identidade e região.

As orientações de `aws login` e `aws sso login` foram adaptadas da skill `signing-in-to-aws` da AWS
(aws/agent-toolkit-for-aws, Apache-2.0; ver `THIRD_PARTY_NOTICES.md`). Detalhes:
`iu-ai-engineer --json docs search "<termos>" --tag auth`.

TODO(adiado): substituir os passos acima pelo procedimento oficial de login da empresa
(fontes internas ainda não preenchidas).
