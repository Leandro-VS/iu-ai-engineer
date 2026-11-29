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
- [ ] O SageMaker consegue assumir a role do permission set (`AWSReservedSSO_*`) como execution
      role? Testar na conta da empresa (a conta de teste não tem Identity Center). Se não, usar
      uma execution role dedicada que o permission set possa passar (`iam:PassRole`).
      Adiado na F0 (28/11/2026).

## A validar (F0)

- [x] O boto3 vem nas DLCs de treino escolhidas: sim (1.43.62 na DLC PyTorch 2.8 GPU py312)
- [x] Rodar o spike F0: tracking ao vivo, cache de modelos (cache miss → job de cache → treino
      lendo do S3) e execution role funcionando (g4dn.xlarge, 28/11/2026)
- [x] Segunda execução do spike: `cache: hit`, fp32 + fp16 na T4 e relatório de tempo e custo
      pela Price List API funcionando (job de 5m51s, 5m05s faturados, ~US$ 0,06)
- Decisão: custo dos jobs pela AWS Price List API (preço on-demand × tempo faturado). As cost
  allocation tags do Cost Explorer não serão ativadas.
- [x] OpenCode com skills duplicadas: o `skills install` agora escolhe o menor conjunto de
      pastas em que cada harness lê as skills uma vez só (ex.: Claude Code + OpenCode → só
      `~/.claude/skills`) e avisa sobre cópias antigas fora do plano
- [x] Skills validadas no OpenCode com Ollama (qwen3:8b, contexto 32k): as 6 skills aparecem uma
      vez só, a aws-auth é acionada por "rode o diagnóstico" e o modelo executa
      `iu-ai-engineer --json doctor` (28/11/2026). O qwen3:4b lia a skill mas não executava.
- [ ] Calibrar os limites default da run depois dos primeiros jobs reais

## Cache de modelos

- [ ] Restringir a escrita em `models/` à execution role (hoje a política de teste do `iu-ds`
      grava no bucket inteiro)
- [ ] Token do Hugging Face para modelos gated via Secrets Manager (hoje: variável `HF_TOKEN`)
- [ ] Dimensionar o volume do job de cache e do treino pelo tamanho do modelo
- [ ] Canal `model`: File até ~10 GB e FastFile acima (limite configurável); medir com um 7B
      o tempo até o primeiro passo de treino nos dois modos
- [ ] Implementar `iu-ai-engineer models cache` e `models list` (F1), a partir do spike
- [ ] Conta nova: o Service Quotas mostra `ml.m5.xlarge for training job usage` = 15, mas o
      `CreateTrainingJob` recusou com limite 0. Validar o limite efetivo submetendo um job;
      se preciso, abrir caso no AWS Support (Service limit increase → SageMaker)
- [ ] Lifecycle no prefixo `sagemaker/`: submissões recusadas deixam código e `sm_drivers`
      órfãos no bucket

## Aprendizados do spike F0

- Num job curto, a infraestrutura domina: ~6 min de job para ~17 s de treino (provisionamento
  ~2,5 min, download ~3 min). Warm pools e o cache de modelos atacam isso.
- `torch.cuda.is_bf16_supported()` responde True na T4 (bf16 emulado). Decidir bf16 pela compute
  capability (>= 8). Na T4, fp32 + fp16 treinou em ~6 s; o bf16 emulado tinha levado ~17 s.
- Na 2ª execução, o download (imagem, código, dados e modelo) levou 4m12s dos 5m05s faturados.
  A imagem DLC é a maior parte: warm pools devem ser a primeira otimização da F1.
- Cosmético no relatório: omitir fases com 0 s e alinhar a numeração a partir do item 10.
- Modelos locais pequenos leem a skill mas tendem a mandar o usuário rodar o comando. Toda skill
  que roda comandos tem a seção "Como executar" (execute você mesmo; confirme antes de custo).
  Mesmo assim o qwen3:8b ainda pediu permissão antes de rodar o `doctor`.
- O `doctor` precisa forçar o carregamento da credencial (`get_frozen_credentials`) para mostrar
  a expiração de sessões assume-role.
- No CLI do dia a dia, instalar com `uv tool install -e .` para o comando funcionar fora do repo.
- O relatório de tempo e custo (`aws/job_timing.py`, `aws/pricing.py`) vira parte do `status`
  e do studio na F1/F3.

## Ideias para a F1

- [x] Transformar o `--dry-run` em um **plano** reutilizável: um objeto único (identidade, bucket,
      role, imagem, instância, custo estimado, limites, tags, origem do modelo e status do cache)
      gerado pelo core antes de qualquer ação com custo. O mesmo plano serve para:
      - a pré-confirmação no CLI (`submit` e `deploy` sem `--yes` mostram o plano);
      - o JSON que o agente apresenta ao cientista antes de pedir o ok;
      - a tela de revisão do studio antes do botão de submeter.
- [x] O plano mostra a configuração completa do treino (dataset, tarefa, todos os
      hiperparâmetros), destaca o que mudou em relação ao default e ao último run, e tem um
      hash: `submit --yes` só executa se o `job.yaml` ainda bate com o plano revisado
      → `core/plan.py` (`build_plan`, `render_plan`) e `iu-ai-engineer estimate` (28/11/2026).
      O diff com o template entra com o `init`.
- [x] `submit`: plano → confirmação (interativa, ou `--yes --plan-hash` para o agente) → job de
      cache em cache miss → ModelTrainer (canais train/validation/model, FastFile acima de
      10 GB, spot com checkpoint, tags, hiperparâmetros em SM_HPS) → `runs/<job>/plan.json`.
      O plano bloqueia dataset inexistente. Template de treino em `examples/lora-sft/train.py`
      (28/11/2026). Falta validar com um job real.
- [x] Checkpoints opcionais (`checkpoints.enabled`, desligado por padrão): o submit liga o
      CheckpointConfig com um prefixo por submissão, o template salva a cada `save_steps` e
      retoma do último; o plano avisa spot sem checkpoint e a skill sagemaker-training
      recomenda quando ligar. Falta validar a retomada num job spot interrompido.
- [ ] Role default: hoje vem de `execution_role` no job.yaml ou `IU_AI_ENGINEER_EXECUTION_ROLE`.
      Decidir o default de verdade depois do teste com AWSReservedSSO (adiado).
- [ ] Toda edição vai para o `job.yaml`: agente edita o arquivo; CLI com `--set chave=valor`
      que grava no arquivo
- [ ] F5 (depois da F4): submissão pelo studio a partir de um `job.yaml` existente, gravando as
      edições de volta no arquivo antes de submeter

## Roadmap

Ver `docs/design.md`, seção Roadmap (F0 a F5).
