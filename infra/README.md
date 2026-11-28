# infra/

Terraform dos recursos compartilhados do lado da AWS.

| Recurso | Para quê | Status |
| --- | --- | --- |
| Bucket de tracking | Métricas dos jobs (`runs/<job>/...`) | TODO(adiado): nome do bucket default e retenção (lifecycle) |
| Reaper de endpoints | EventBridge + Lambda que apaga endpoints após 1 h sem invocações ou 8 h de vida | TODO(F4) |
| Execution role dedicada | Só se o SageMaker não conseguir assumir a role do permission set | TODO(validar F0) |

Sem criptografia KMS na v1.
