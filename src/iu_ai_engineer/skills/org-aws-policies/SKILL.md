---
name: org-aws-policies
description: Use quando precisar explicar ou checar as regras de uso da AWS que o iu-ai-engineer aplica (instâncias, tags, role, limites de custo, TTL de endpoints), ou quando o validate apontar uma violação de política.
---

# Regras de uso da AWS no iu-ai-engineer

O core aplica estas regras em todo `submit` e `deploy`. A skill só explica o motivo.

| Regra | Valor | Motivo |
| --- | --- | --- |
| Instâncias permitidas | As disponíveis na conta e na região default, com quota livre | Evitar jobs que nunca saem da fila |
| Tags obrigatórias | `iu-ai-engineer=<versão do pacote>` e `project=<nome do projeto>` | Rastrear custo, recursos criados pela ferramenta e qual versão os criou |
| Execution role | A role do permission set usado no login da AWS CLI | Mesmas permissões do usuário, sem role extra |
| Criptografia | Sem KMS na v1 | Decisão de escopo |
| Limites da run | Defaults de duração máxima, teto de custo e spot com checkpoint | O usuário aprova ou edita antes de cada run |
| TTL de endpoints | 1 h sem invocações ou 8 h de vida | Evitar GPU ligada esquecida |
| Quem pode subir recursos | Qualquer usuário do projeto | O controle fica nas permissões da credencial da AWS CLI |
| Imagens | Só DLCs nativas do catálogo | Versões suportadas e com patches de segurança |

TODO(validar F0): confirmar que o SageMaker consegue assumir a role do permission set.
Se não conseguir, usar uma execution role dedicada que o permission set possa passar.

TODO(adiado): completar com a política interna de uso da AWS (fontes internas ainda
não preenchidas).
