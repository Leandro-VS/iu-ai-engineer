# TODO

Itens que decidimos deixar para depois ou que ainda precisam de validação. No código,
os mesmos pontos estão marcados com `TODO(adiado)`, `TODO(validar)` ou `TODO(F<n>)`.

## Adiados (decisão tomada: seguir sem, preencher depois)

- [ ] Nome do bucket default de tracking (`core/config.py`, `infra/`)
- [ ] Retenção dos runs no bucket (lifecycle do S3)
- [ ] Fontes internas: política de uso da AWS, procedimento oficial de login, catálogo de
      contas/roles, jobs que já rodaram, logs de falhas, pedidos reais para os evals
- [ ] Proxy e certificados corporativos
- [ ] Destino da telemetria OpenTelemetry (hoje instrumentado sem exporter)

## A validar (F0)

- [ ] O SageMaker consegue assumir a role do permission set como execution role?
      Se não, criar uma execution role dedicada que o permission set possa passar (`iam:PassRole`)
- [ ] O boto3 vem nas DLCs de treino escolhidas (o módulo de tracking depende dele)
- [ ] OpenCode com skills duplicadas (lê `~/.claude/skills/` e `~/.agents/skills/`)
- [ ] Calibrar os limites default da run depois dos primeiros jobs reais

## Roadmap

Ver `docs/design.md`, seção Roadmap (F0 a F4).
