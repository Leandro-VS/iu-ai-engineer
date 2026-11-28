---
name: aws-auth
description: Use quando o usuário precisar configurar, trocar ou diagnosticar as credenciais AWS (profile da AWS CLI ou variáveis de ambiente) para usar o iu-ai-engineer, ou quando `iu-ai-engineer doctor` falhar.
---

# Autenticação AWS para o iu-ai-engineer

O iu-ai-engineer usa a cadeia de credenciais nativa da máquina: o profile da AWS CLI
ou as variáveis de ambiente. Ele nunca guarda credenciais.

## Regras

- Nunca peça, leia ou escreva chaves de acesso no chat ou em arquivos do repo.
  O usuário exporta as credenciais no próprio terminal.
- Sempre comece rodando `iu-ai-engineer --json doctor` e use o resultado para decidir o próximo passo.

## Diagnóstico pelo `doctor`

| Sintoma no `doctor` | Causa provável | O que orientar |
| --- | --- | --- |
| "Nenhuma credencial encontrada" | Sem login | Seguir "Como fazer login" abaixo |
| "inválida ou expirada" | Sessão temporária venceu | Refazer o login (ex.: `aws sso login --profile <perfil>`) |
| `env_credentials_set` não vazio e conta errada | Variáveis `AWS_*` antigas no shell têm prioridade sobre o profile | `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN` e tentar de novo |
| "sem região definida" | Profile sem região | `export AWS_REGION=<região>` ou `aws configure set region <região> --profile <perfil>` |

## Como fazer login

1. **Profile da AWS CLI (recomendado).** O usuário configura uma vez e depois só renova a sessão.
   - Com IAM Identity Center (SSO): `aws configure sso`, depois `aws sso login --profile <perfil>`.
   - Exportar o profile para a sessão: `export AWS_PROFILE=<perfil>`.
2. **Variáveis de ambiente.** O usuário exporta `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
   `AWS_SESSION_TOKEN` (se for credencial temporária) e `AWS_REGION` no terminal.
3. Rodar `iu-ai-engineer doctor` de novo para confirmar conta, identidade e região.

TODO(adiado): substituir os passos acima pelo procedimento oficial de login da empresa
(fontes internas ainda não preenchidas).
