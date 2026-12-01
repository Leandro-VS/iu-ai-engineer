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
- [x] Cosmético no relatório: omitir fases com 0 s e alinhar a numeração (feito no `status`).
- No 1º job pelo submit, 4m43s de "aguardando capacidade" não foram faturados (10m18s de job,
  5m35s faturados); dos faturados, 4m22s foram download. Reforça os warm pools.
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
      O plano bloqueia dataset inexistente. Template de treino em `templates/lora-sft/train.py`
      (28/11/2026). Validado com job real: qwen-lora-exemplo-2026-11-29-00-16-38-033
      (g4dn.xlarge, cache hit, hiperparâmetros do job.yaml no SM_HPS, Completed, 5m35s
      faturados, ~US$ 0,07).
- [x] `status` (com `--watch`: painel ao vivo com fase, barra de passos, métricas e custo até
      agora; no fim, o relatório de tempo e custo), `metrics` e `logs` (CloudWatch). O bucket
      vem do próprio job. O callback grava `max_steps` no status.json para a barra
      (28/11/2026). Substitui o `poll.py` do spike. Validado com job real em 30/11/2026.
- [x] `models cache <org/modelo>` (plano com arquivos, tamanho, destino e pior caso; confirma
      ou `--yes`; `--instance-type` para contas sem quota de m5; `--no-wait`) e `models list`
      (lê os manifestos `_COMPLETE`). O job de cache virou função única usada também pelo
      submit (30/11/2026). Validado com SmolLM2-135M na conta (30/11/2026).
- [x] Checkpoints opcionais (`checkpoints.enabled`, desligado por padrão): o submit liga o
      CheckpointConfig com um prefixo por submissão, o template salva a cada `save_steps` e
      retoma do último; o plano avisa spot sem checkpoint e a skill sagemaker-training
      recomenda quando ligar. Falta validar a retomada num job spot interrompido.
- [ ] Role default: hoje vem de `execution_role` no job.yaml ou `IU_AI_ENGINEER_EXECUTION_ROLE`.
      Decidir o default de verdade depois do teste com AWSReservedSSO (adiado).
- [x] Toda edição vai para o `job.yaml`: `iu-ai-engineer set chave=valor` valida pelo schema
      antes de gravar e preserva comentários (ruamel.yaml). `init` cria job.yaml, train.py e
      requirements.txt do template (agora dentro do pacote, em `templates/lora-sft`); o diff do
      plano passa a ser contra o template (30/11/2026). Validado na conta (30/11/2026).
- [x] Warm pools (decidido em 28/11/2026, implementado em 30/11/2026): **desligado por padrão**; o usuário liga ou edita no
      `job.yaml` antes de submeter (`warm_pool.keep_alive_minutes`, máx. 60 min por job).
      - Plano: mostra o tempo de espera e o custo de pior caso da máquina ociosa; bloqueia spot
        + warm pool (a AWS não suporta); avisa se a config mudou em relação ao último job
        (role, instância, volume, rede), porque aí o pool não é reaproveitado.
      - Submit: `keep_alive_period_in_seconds` no Compute e cache do pip em
        `/opt/ml/sagemaker/warmpoolcache`.
      - Status mostra se reaproveitou e o WarmPoolStatus; comando para encerrar o pool antes.
      - Skill sagemaker-training recomenda ligar quando o pedido indica vários jobs em sequência,
        e avisa o usuário do motivo.
      - Confirmado: a AWS cobra instância e disco durante o tempo de espera.
      - Implementado: `warm_pool.keep_alive_minutes`, custo ocioso no plano e no limite de custo,
        bloqueio com spot, aviso de pools disponíveis que não casam, reaproveitamento provável,
        cache do pip, status do pool no relatório, `warm-pool list` e `warm-pool stop`.
        Falta validar com jobs reais (exige quota de warm pool na conta).
- [ ] F5 (depois da F4): submissão pelo studio a partir de um `job.yaml` existente, gravando as
      edições de volta no arquivo antes de submeter

## Dimensionamento da máquina (decidido em 30/11/2026, previsto para a F2)

Objetivo: depois de entender o pedido (modelo, método, volume de dados, objetivo: teste rápido,
menor custo ou menor tempo), a skill ajuda o cientista a dimensionar a máquina.

- [ ] Comportamento da skill sagemaker-training:
      - sugere uma configuração inicial (instância e hiperparâmetros que afetam memória: batch,
        gradient accumulation, `max_length`, gradient checkpointing, LoRA × QLoRA);
      - aponta os trade-offs (custo × tempo × risco de faltar memória × quota disponível);
      - quando o usuário ajusta algo, reanalisa os trade-offs do novo ajuste antes de seguir;
      - deixa claro o porquê de cada recomendação, com os números que a sustentam (memória
        estimada × VRAM, tokens do dataset, tempo e custo estimados);
      - o usuário decide; as mudanças vão para o `job.yaml`.
- [ ] Estimativa de memória de GPU a partir do `config.json` do modelo (Hub ou cache): pesos,
      adapter e otimizador, ativações (batch, `max_length`, camadas, gradient checkpointing) e
      folga do CUDA, comparada à VRAM de cada instância. O plano avisa ou bloqueia "não cabe na
      GPU" e sugere o que mudar.
- [ ] Leitura de uma amostra do `train_data` com o tokenizer do modelo: nº de exemplos, tokens
      por exemplo e p95 do comprimento → `max_length` sugerido e total de tokens do treino.
- [ ] Tempo e custo estimados por instância candidata (tokens × épocas ÷ capacidade da GPU,
      × preço da Price List API), marcando as instâncias sem quota na conta. Comando
      `iu-ai-engineer size job.yaml` e seção "Dimensionamento" no plano.
- Fora do escopo (decisão): calibração com os runs anteriores e job de perfil. As estimativas
  são teóricas e o plano deve dizer isso.
- Limite da v1: uma instância; instâncias com várias GPUs exigem treino distribuído.

## Tratamento de erros da AWS (rascunho em 30/11/2026; consolidar no teste na conta da empresa)

Quase tudo (plano, dimensionamento, submit, status) fala com a AWS. Erros precisam virar uma
orientação clara para o usuário e para o agente, em vez de traceback.

- [ ] Módulo único de classificação (ex.: `aws/errors.py`) que transforma exceções do botocore e
      do SDK num erro estruturado: `code`, categoria, mensagem, causa provável, como corrigir,
      se vale tentar de novo. Todo comando devolve o mesmo formato em `--json`
      (`{"ok": false, "error": {...}}`) e um texto curto no terminal.
- [ ] Categorias iniciais:
      - credenciais: sem credencial, sessão SSO expirada, `botocore[crt]` ausente;
      - permissão: AccessDenied, dizendo a ação e o recurso; em conta corporativa, considerar SCP,
        permission boundary e deny explícito; `iam:PassRole` da execution role;
      - quota (ResourceLimitExceeded) e capacidade (job parado em Pending, spot indisponível);
      - validação (imagem, role, parâmetros do job);
      - throttling: retry com backoff (retries do botocore em modo adaptive);
      - rede: proxy e certificados corporativos (já adiado), região sem o serviço;
      - S3: bucket inexistente, KMS negando acesso (comum em buckets corporativos);
      - Hugging Face Hub bloqueado pela rede da empresa, modelo gated sem token;
      - falha do job: FailureReason e fim do log mapeados para causas comuns (falta de memória
        na GPU, módulo ausente no requirements, sem acesso ao S3, tempo máximo excedido).
- [ ] `doctor` com checagens prévias baratas (STS, acesso ao bucket, listar training jobs, preço,
      logs) para achar problema de permissão antes do primeiro submit.
- [ ] Skills aws-auth e debug-training-job usam o `code` do erro para orientar o próximo passo.
- [ ] Mensagens de erro nunca incluem credenciais ou tokens.
- Consolidar categorias e mensagens com os erros reais da conta da empresa.

## Validar na conta da empresa (teste final, depois de todas as fases)

Decisão (30/11/2026): o teste na conta da empresa fica para o fim. Tudo foi validado na conta
pessoal de teste, que não tem SCPs, KMS, VPC obrigatória nem proxy. Cada fase lista aqui o que
pode quebrar lá e precisa ser conferido. Ao terminar uma fase, acrescentar os riscos dela.

### F0 · Fundações
- [ ] Login: usuários com `aws sso login` (IAM Identity Center) e perfis da empresa, além do
      `aws login`; mensagens do `doctor` e da skill aws-auth para esses casos.
- [ ] Role do permission set (AWSReservedSSO) como execution role: trust do SageMaker e
      `iam:PassRole` (teste adiado na F0). Define a role default.
- [ ] Bucket da empresa: SSE-KMS (permissão na chave para usuários e execution role), bucket
      policy, região, quem pode escrever em `models/`, lifecycle.
- [ ] Acesso à DLC no ECR da AWS (763104351884); em VPC sem internet exige VPC endpoints de
      ECR e S3.
- [ ] Price List API (`pricing:GetProducts`) liberada; senão o custo cai no fallback.

### F1 · Core, submit e acompanhamento
- [ ] SCPs e tag policies: ações do SageMaker negadas, tags obrigatórias além de
      `iu-ai-engineer` e `project`, instâncias permitidas, spot permitido.
- [ ] VPC obrigatória nos training jobs (VpcConfig), network isolation, KMS no volume
      (VolumeKmsKeyId) e nas saídas. Hoje o submit não passa nada disso.
- [ ] Sem internet no job: `pip install` do requirements (precisa de mirror interno) e o job de
      cache baixando do Hugging Face (precisa de proxy, mirror ou modelos já no S3).
- [ ] Hugging Face Hub bloqueado no laptop: o plano resolve o commit no Hub.
- [ ] Proxy e certificados corporativos no laptop (boto3, huggingface_hub, uv/pip):
      `AWS_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`, `HTTPS_PROXY`.
- [ ] Quotas da empresa: GPU de treino, spot, warm pool (o padrão da AWS é 0).
- [ ] CloudWatch Logs (`logs`) e `list_training_jobs`/`update_training_job` (warm pool)
      permitidos para os usuários.
- [ ] Retomada de checkpoint num job spot interrompido (não validada nem na conta de teste).
- [ ] Instalação: `uv tool install` a partir do índice interno; `skills install` nas máquinas
      da empresa (Devin CLI, Linux e Windows).
- [ ] Consolidar o tratamento de erros (seção acima) com os erros reais.

### F2 em diante
- [ ] F2: tokenizer e config do modelo vindos do Hub para o dimensionamento (mesmo bloqueio de
      rede); Service Quotas para marcar instâncias sem quota; fontes internas de documentação.
- [ ] F3: instalação do studio (MLflow, Gradio) nos laptops da empresa, portas locais, leitura do
      S3 com KMS.
- [ ] F4: SCPs para endpoints, VPC, imagem de inferência, permissões do reaper (TTL) na conta.
- [ ] F5: os mesmos riscos da F1, a partir do studio.

## Roadmap

Ver `docs/design.md`, seção Roadmap (F0 a F5).
