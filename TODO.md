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
- [x] `sft-qlora` de verdade (30/11/2026): o template carrega o modelo em 4 bits (NF4, double
      quant, cálculo em bf16 ou fp16), aplica o LoRA em todas as camadas lineares e prepara o
      modelo para treino em 4 bits; o submit usa `requirements-qlora.txt` (bitsandbytes) e passa
      `IU_TASK`; `init --task`; hiperparâmetros `lora_target_modules` e
      `gradient_checkpointing`. Falta validar com um job real.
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
- [x] F5 (submissão pelo studio): descartada em 10/12/2026. O agente é a interface de
      configuração e submissão; o studio só acompanha. Implementação de referência no branch
      `f5-studio-submit`.

## F6 · Técnicas de LLM (implementada em 10/12/2026; validação real pendente)

- [x] `task` = `<técnica>-<adapter>` (sft, dpo, orpo, kto, cpt × lora, qlora) e `custom`.
- [x] Template único com DPO/ORPO/KTO (TRL) e CPT; zonas ✏️ ⚠️ 🚫 comentadas; só o adapter
      treinado é salvo; `trl>=0.19` no requirements.
- [x] Formato do dataset por técnica no `size`; memória e tempo com fatores por técnica.
- [x] Checagem do contrato do script no `estimate` (avisos) e campo `script` no plano.
- [x] Skill `sagemaker-training` (tabela de técnicas, zonas do script, script próprio) e evals
      10 (DPO cria job), 21 (escolha), 30 (GRPO ainda não) e 31 (script próprio).
- [x] Teste de fumaça das cinco técnicas em CPU (`spikes/f6-template-smoke`).
- [ ] Validar na conta de teste: um DPO e um KTO pequenos (Qwen2.5-0.5B, g5.xlarge), um ORPO em
      QLoRA e um CPT; conferir memória real × estimada (fatores 2× e 3×), tempo e as métricas de
      preferência no studio (rewards/chosen, rewards/margins...).
- [ ] Studio: agrupar as métricas de preferência (rewards/*, logps/*) numa seção própria.
- [ ] RLVR/RLAIF (GRPO): decidir o caminho (spike em `docs/design.md`):
  - A) trainers da AWS em modo serverless: menos código; modelos só do catálogo da AWS, recompensa
       em Lambda (governança da empresa), custo pela tabela de Model Customization e métricas no
       MLflow gerenciado (o studio só veria status);
  - B) trainers da AWS como training job: plano e custo funcionam, mas as receitas pedem 8+ GPUs
       (dezenas de US$/h);
  - C) GRPO do TRL no nosso template (recompensas em Python num `rewards.py`, vLLM colocado na
       mesma GPU, LoRA): qualquer modelo do Hub e o nosso cache, tracking e studio; para modelos
       pequenos e médios numa GPU; mais código para manter.
- [ ] Na empresa (se A ou B): permissões de model package group, AI Registry, Lambda e acesso ao
      SageMaker Public Hub.

## F7 · Full fine-tuning e várias GPUs (implementada em 14/12/2026; validação em GPU pendente)

- [x] Adapter `full` (`<técnica>-full`), FSDP `full_shard` no full e DDP no LoRA/QLoRA com várias
      GPUs (`torchrun` pelo `ModelTrainer(distributed=Torchrun())`).
- [x] Memória (16 B/parâmetro ÷ GPUs; referência no DPO/KTO), RAM do host, tempo (6N) e
      candidatas de várias GPUs no `size`; avisos no plano; `full-needs-bf16`.
- [x] Template rank-aware (só o rank 0 grava), `trainer.save_model` no full.
- [x] Teste de fumaça em CPU: full num processo (sft/dpo/kto) e LoRA com DDP em 2 processos.
- [ ] **Validar FSDP em GPU** (não roda em CPU): `sft-full` de um modelo de 0,5–1,5B em
      `ml.g5.12xlarge` ou `ml.g6.12xlarge`, conferindo que o `model.safetensors` sai inteiro, a
      memória real × estimada e o tempo.
- [ ] Validar DDP em GPU (`sft-lora` em `ml.g6.12xlarge`): 4 processos, batch efetivo × 4, tempo.
- [ ] DPO/KTO full com FSDP: o TRL cria o modelo de referência com o mesmo FSDP? Conferir memória.
- [ ] Quotas de instâncias com várias GPUs (training job usage) na conta de teste e na empresa.
- Fora do escopo: várias instâncias (multi-node) e DeepSpeed.

## F8 · ML clássico (implementada em 14/12/2026; validação real pendente)

- [x] Tarefas `xgboost`, `sklearn`, `lightgbm`; seção `tabular` no `job.yaml`; `base_model`
      opcional; framework pela tarefa.
- [x] Containers nativos no catálogo (`sagemaker-xgboost`, `sagemaker-scikit-learn`).
- [x] Template `tabular` com zonas, métricas por rodada (XGBoost/LightGBM), `iu_model.json`,
      `error.json` de alvo ausente; teste de fumaça local das três famílias.
- [x] Plano (alvo no CSV local, aviso de GPU, RAM), `size` em CPU, studio ("rodada", sem GPU),
      skill (seção "ML clássico") e eval `33-xgboost-churn`.
- [ ] **Validar o `ModelTrainer` (SDK v3) com os containers nativos**: o driver `sm_train.sh`,
      o `pip install -r requirements.txt` e o `iu_tracking` rodando no Python de cada imagem
      (XGBoost 3.0-5, scikit-learn 1.4-2). Conferir versões de pandas/numpy/pyarrow que vêm
      nelas (o template usa `pd.api.types`, compatível com pandas 1.x e 2.x).
- [ ] Quota de `ml.m5.xlarge for training job usage`: na conta de teste o limite efetivo era 0
      (seção 5 do guia de setup), pedir aumento antes do primeiro job.
- [ ] Calibrar o tempo do `size` com um job real (fator 1,5e-8 s por célula × rodada).
- [ ] Rodar a eval `33-xgboost-churn` no Claude Code + Sonnet.
- Depois: Automatic Model Tuning, deploy/inferência em lote (com a F4 na empresa).

## F4 · Playground (adiada em 09/12/2026 para a conta da empresa)

Decisão: o deploy do endpoint só será implementado quando o projeto for para a conta da empresa,
porque lá ele terá que ser feito de outro jeito (ver "F4 · Endpoint e reaper na conta da
empresa"). A implementação feita para a conta de teste (não validada na AWS) está no branch
`f4-playground-conta-teste` como referência.

O que o branch tem e dá para reaproveitar, qualquer que seja o jeito de criar o endpoint:
- plano do deploy com hash (instância pela VRAM, preço de hosting, TTL, bloqueios) e
  `--yes --plan-hash`;
- `deploy_pending`/`teardown_pending` para o agente não travar;
- `invoke` com comparação lado a lado com o modelo base **só para adapters** (LoRA/QLoRA; o mesmo
  endpoint responde com e sem o adapter, sem custo extra); modelo inteiro mostra só o treinado;
- aba Playground no studio e prompts como traces no MLflow, ligados ao run;
- skill `test-endpoint` completa e evals 25 a 28.

O que é específico da conta de teste e deve ser trocado: criação via boto3 com as credenciais do
usuário (`aws/endpoint.py`) e o reaper instalado pelo CLI (`aws/reaper.py`, `reaper_lambda.py`).

- [ ] Quando for para a empresa: levantar o caminho de deploy (seção abaixo), trazer do branch o
      que for reaproveitado e implementar o backend da empresa.

## F2 · Skills do agente (concluída em 02/12/2026)

- [x] Catálogo de imagens (30/11/2026): `knowledge/scripts/build_catalog.py` gera
      `catalogs/image_catalog.json` a partir do SDK instalado e dos YAMLs das DLCs no GitHub da
      AWS (CUDA, tags completas, GA e fim de patches). Plano, submit e job de cache resolvem a
      imagem pelo catálogo (sem chamar o SDK na hora); o plano bloqueia `image_uri` fora do
      catálogo e avisa versões perto ou fora do período de patches. `images list` e
      `images resolve`. Default trocado de PyTorch 2.8.0/py312 (patches até 2026-08-06) para
      2.10.0/py313 (até 2027-01-21). Falta validar um job real na 2.10.
- [x] Compatibilidade imagem × GPU × tarefa (01/12/2026): catálogo de instâncias com GPU
      (`catalogs/instances.json`: GPU, VRAM, quantidade, compute capability, bf16; conferido
      contra o arquivo do SDK). O plano bloqueia CUDA 13 em GPU com compute < 7.5 (p3/V100) e
      QLoRA sem GPU, e avisa LoRA em CPU, sempre com causa e correção. No job, o `train.py`
      confere torch e CUDA da imagem, a GPU e o bitsandbytes antes de treinar; um erro
      classificado vai para `error.json` e o `status` mostra causa e correção.
      `bitsandbytes>=0.49` (CUDA 13).
- [ ] Catálogo: incluir DLCs Hugging Face e as versões de bibliotecas embarcadas; regenerar a
      cada versão nova do pacote (a 2.10 sai do período de patches em 2027-01-21).
- [x] Dimensionamento da máquina (01/12/2026), ver seção abaixo. `iu-ai-engineer size`
      compara instâncias de uma GPU (memória estimada × VRAM utilizável, RAM para carregar,
      tempo, custo, quota), recomenda por objetivo (teste, custo, tempo) com os motivos, aponta
      para cada instância o ajuste que faria caber e sugere ajustes quando a atual não comporta.
      O plano mostra a memória da instância escolhida e avisa provável falta de memória.
      Dataset lido por amostra (2 MB) e tokens contados com o tokenizer do modelo.
      Validado em 02/12/2026 (QLoRA, Qwen2.5-1.5B, T4, sequência de 55 tokens): memória estimada
      3,9 GiB × 3,9 GiB reservada (3,7 alocada); treino estimado ~1 min × 21 s real; faturado
      ~6 min × 4 min 25 s (US$ 0,06 × 0,054).
- [ ] Dimensionamento: validar o termo de ativações e logits com sequências longas (dataset de 1 a
      2 mil tokens) e um LoRA de 16 bits; mostrar segundos quando o treino estimado for curto.
- [x] Corpus de documentação (01/12/2026): `knowledge/sources/manifest.yaml` (14 fontes com versão
      fixada e etiquetas por técnica), `build_corpus.py` (GitHub raw + páginas web; md, rst,
      notebooks, Python por classe/método, HTML), corpus no pacote (~670 trechos, ~0,9 MB) e busca
      BM25 sem dependências: `docs search`, `docs show`, `docs sources`. As skills
      sagemaker-training, sagemaker-images e debug-training-job consultam antes de usar APIs
      fora do template e citam fonte e versão.
- [ ] Corpus: gerar as fontes `web` (Developer Guide do SageMaker) rodando o `build_corpus.py`
      numa máquina com internet; aqui só o GitHub é acessível.
- [x] Evals das skills (01/12/2026): `evals/` com 19 casos (sagemaker-training, sagemaker-images,
      debug-training-job, aws-auth), CLI simulado que roda o código real do pacote sobre um mundo
      simulado da AWS (sem chamadas reais), runner por harness (`harnesses.yaml`) e avaliador
      com invariantes de segurança (consentimento pelo hash do plano, sem SDK v2, sem URI de
      imagem, sem `init --force`, sem pedir chaves). Ver `evals/README.md`.
- [x] Gate das evals no Claude Code + Sonnet (02/12/2026): 63/63 (21 casos × 3), 100% das
      checagens, zero falhas de segurança, ~18 s por caso. Ajustes que levaram de 16/21 a 21/21:
      descrição da sagemaker-training (dimensionar máquina, status, cache central), regras de não
      dar números de cabeça e de "cache central" = S3, `--watch` sempre no status, e a skill nova
      `sagemaker-docs` para perguntas de API e de técnica.
- [x] OpenCode + qwen3:8b (02/12/2026): 4/63 (6%), 3 falhas de segurança (código do SDK v2 de
      memória). A infraestrutura da eval funciona (nenhum acesso fora da pasta do caso); o modelo
      carrega a skill em ~1/3 dos turnos, pergunta em vez de agir e raramente executa o CLI.
      Conclusão: modelo local pequeno não é suportado para as skills.
- Decisão (02/12/2026): por enquanto as evals rodam só no Claude Code + Sonnet (padrão do
  `evals/run.py`). OpenCode e Devin ficam adiados:
  - [ ] (adiado) OpenCode com um modelo forte (ex.: via Bedrock), para separar harness de modelo.
  - [ ] (adiado) Devin CLI: validar os comandos no `harnesses.yaml` e rodar as evals.
- [ ] Documentar a matriz de harness × modelo suportados (README e skill aws-auth/doctor).
- [ ] Eval de convivência: as skills da AWS (plugin `aws-core` do Agent Toolkit for AWS e
      `sagemaker-ai` do awslabs/agent-plugins) instaladas junto com as nossas. Risco: o agente
      escolher a skill da AWS (notebooks de serverless training, sem nosso plano, custo e
      políticas). Ajustar as descrições das skills se acontecer.
- [ ] Substituir os pedidos sintéticos das evals por pedidos reais dos cientistas, quando houver.
- [x] Troubleshooting validado na conta de teste (02/12/2026) com três jobs que falham de
      propósito: camada LoRA inexistente (erro de código, causa nos logs), QLoRA sem bitsandbytes
      (`bitsandbytes-unavailable` pelo `error.json`) e batch grande demais (`CUDA out of memory`).
      O agente (Claude Code + Sonnet, skill debug-training-job) diagnosticou os três.

### Skills da AWS e da Hugging Face (anotado em 01/12/2026)
- [x] Corpus (01/12/2026): referências das skills `aws-ai-ml` (training jobs, troubleshooting,
      setup do SDK e da role, diagnóstico de endpoints, escolha de técnica), `aws-sdk-python-usage`
      e `signing-in-to-aws`, fixadas no commit d0d6ac7 do aws/agent-toolkit-for-aws (etiqueta
      `aws-skills`). `build_corpus.py --only <id>...` regera só as fontes pedidas. As skills da AWS
      não são instaladas; os cientistas usam só as nossas.
- [x] debug-training-job: tabela de falhas ampliada (memória do host/exit 137, loss NaN,
      ValidationException, capacidade, dados, IAM/PassRole, erro interno), coleta só de leitura,
      resposta com "Não verificado" e rascunho de chamado ao suporte quando não há causa.
- [x] aws-auth: `aws sso login` × `aws login`, cache do SSO, `--no-browser`/`--remote`,
      `SignInLocalDevelopmentAccess`, aviso sobre chaves de longo prazo.
- [x] Roadmap de técnicas: critérios de escolha entre SFT, DPO, RLVR e RLAIF.
- [ ] Corpus: skills `hf-cloud-*` de deploy (huggingface/skills) quando a F4 começar.
- [ ] F4: reaproveitar as regras das skills de deploy da HF (container vLLM em vez de TGI,
      IAM preflight, teardown verificado) na `test-endpoint`.
- [ ] Roadmap de técnicas: avaliar o serverless model customization da AWS (SFT, DPO, RLVR) como
      backend para DPO/RLVR em vez de implementar no template.
- [ ] Auditoria: identificar as chamadas do iu-ai-engineer no user-agent do boto3
      (`user_agent_extra`) para filtrar no CloudTrail.

## F3 · Studio (concluída em 05/12/2026)

- [x] `studio/store.py`: MLflow local (SQLite em `~/.iu-ai-engineer`), um experimento por projeto,
      um run por job; params `config.*` e `hp.*`, tags `iu.*`, métricas e artefatos.
- [x] `studio/sync.py`: descobre `runs/` no bucket, ingere só os chunks novos (cursor na tag
      `iu.metrics_cursor`), estado e snapshot ao vivo; no fim, relatório de tempo, custo, memória e
      tempo real × estimado, erro classificado e artefatos; runs finalizados não são relidos.
- [x] `studio/app.py` + `views.py`: abas Runs, Run (training job ao vivo, logs sob demanda) e MLflow
      (gráficos, hiperparâmetros e comparação ficam só no MLflow).
- [x] `iu-ai-engineer studio` (`--sync-only --json`, `--offline`, `--no-mlflow`, `--interval`,
      `--port`); a skill sagemaker-training indica o studio para acompanhar com gráficos.
- [x] UI no design "Relatório": aba Runs em tabela com resumo, aba Run com linha do tempo ao vivo,
      números, erro, configuração com o modelo treinado e logs; tema claro; largura total.
- [x] Studio para o agente: link direto (`/?run=<job>&tab=mlflow`), `studio --check`, `studio` no
      `status --json` e no `submit --json`; skill com a seção "Acompanhar no studio"; evals 22.
- [x] Cache miss sem travar o agente: `submit` responde `cache_pending` e retoma sem duplicar;
      `--retry-cache`; o job de cache aparece no studio e soma tempo e custo ao run; eval 23.
- [x] Dataset local no `job.yaml` (envio no submit, endereço pelo hash, `datasets upload`); eval 24.
- [x] Etapas empilhadas no terminal (`studio`, `size`, `datasets upload`).
- [x] Validar na conta de teste (05/12/2026, todos os itens ok):
      1. `studio --sync-only` com os runs que já existem (F1, F2, QLoRA e os três de erro);
      2. `studio` com um job novo rodando: lista, progresso, linha do tempo e curvas atualizando
         sozinhos; `?run=<job>` e `&tab=mlflow` abrindo direto;
      3. job com erro: causa e correção na aba Run; logs do CloudWatch;
      4. comparar dois runs na aba MLflow (ex.: QLoRA × LoRA do mesmo modelo);
      5. aba MLflow: os mesmos runs, abrindo em *Model training*, gráficos em seções (treino
         numerado, memória e uso, custo); o botão MLflow recarrega o run com as métricas novas;
         o assistente do MLflow não aparece;
      6. modelo treinado: endereço do `model.tar.gz` na aba Run; *Logged model* e
         `model/location.json` no MLflow (job concluído), sem baixar o modelo;
      7. uso da instância com `cloudwatch:GetMetricData` na política `iu-ai-engineer-data-scientist`;
      8. cache miss pelo agente (modelo novo): `cache_pending`, o job de cache no studio, o mesmo
         submit enviando o treino e a fase "Cache do modelo" com o custo somado;
      9. dataset local: plano com o destino, envio no submit, segundo submit sem reenviar;
         `datasets upload` com a barra; o agente pedindo o envio no terminal para arquivo grande;
      10. evals 22, 23 e 24 no Claude Code com Sonnet. ✓ 05/12/2026: 3/3, nenhuma falha de
          segurança (rodada 20261205-162504).
- [x] Seção da F3 no Claude Doc e cópia em `docs/design-claude-doc.md`; permissões no guia de setup
      (a F3 pede só a `InstanceMetrics`; o resto usa permissões que já existem).

## Dimensionamento da máquina (decidido em 30/11/2026, previsto para a F2)

Objetivo: depois de entender o pedido (modelo, método, volume de dados, objetivo: teste rápido,
menor custo ou menor tempo), a skill ajuda o cientista a dimensionar a máquina.

- [x] Comportamento da skill sagemaker-training:
      - sugere uma configuração inicial (instância e hiperparâmetros que afetam memória: batch,
        gradient accumulation, `max_length`, gradient checkpointing, LoRA × QLoRA);
      - aponta os trade-offs (custo × tempo × risco de faltar memória × quota disponível);
      - quando o usuário ajusta algo, reanalisa os trade-offs do novo ajuste antes de seguir;
      - deixa claro o porquê de cada recomendação, com os números que a sustentam (memória
        estimada × VRAM, tokens do dataset, tempo e custo estimados);
      - o usuário decide; as mudanças vão para o `job.yaml`.
- [x] Estimativa de memória de GPU a partir do `config.json` do modelo (Hub ou cache): pesos,
      adapter e otimizador, ativações (batch, `max_length`, camadas, gradient checkpointing) e
      folga do CUDA, comparada à VRAM de cada instância. O plano avisa ou bloqueia "não cabe na
      GPU" e sugere o que mudar.
- [x] Leitura de uma amostra do `train_data` com o tokenizer do modelo: nº de exemplos, tokens
      por exemplo e p95 do comprimento → `max_length` sugerido e total de tokens do treino.
- [x] Tempo e custo estimados por instância candidata (tokens × épocas ÷ capacidade da GPU,
      × preço da Price List API), marcando as instâncias sem quota na conta. Comando
      `iu-ai-engineer size job.yaml` e seção "Dimensionamento" no plano.
- Fora do escopo (decisão): calibração com os runs anteriores e job de perfil. As estimativas
  são teóricas e o plano deve dizer isso.
- Limite da v1: uma instância; instâncias com várias GPUs exigem treino distribuído (feito na
  F7: torchrun com DDP ou FSDP).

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
- [ ] Configuração única do boto3 (referência: skill `aws-sdk-python-usage` da AWS, no corpus com
      `--tag boto3`): `botocore.config.Config` com retries em modo `standard` ou `adaptive`,
      timeouts de conexão e leitura, e `user_agent_extra="iu-ai-engineer/<versão>"` para
      identificar as chamadas no CloudTrail. Classificar por `error.response["Error"]["Code"]`
      (não pela mensagem) e guardar o `RequestId` no erro estruturado, para chamado de suporte.
- [ ] Proxy corporativo pelo ambiente (`HTTPS_PROXY`, `AWS_CA_BUNDLE`), como recomenda a mesma skill.
- Consolidar categorias e mensagens com os erros reais da conta da empresa.

## Várias contas AWS (anotado em 05/12/2026, ajustar depois da F3)

Hoje o CLI usa a credencial ativa (`--profile`, `AWS_PROFILE` ou default) e o `job.yaml` não fixa
a conta. Proteções atuais: conta e identidade no plano, conta no hash do plano, bucket com o ID da
conta no nome.

- [ ] `aws: {account, profile, region}` opcional no `job.yaml`: o CLI usa o profile dele e o plano
      bloqueia se a credencial ativa for de outra conta (mensagem dizendo qual login fazer); o
      `init` preenche com a conta atual.
- [ ] Skill: com várias contas, o agente confirma a conta em linguagem simples antes do plano.
- [ ] Skill `aws-auth`: profile com `role_arn` (ex.: `iu-ds`) faz o `aws login` no
      `source_profile`, não no próprio profile (senão o `aws login` dá erro de "already
      configured with Assume Role credentials").
- [ ] Studio: conta gravada em cada run, coluna e filtro por conta na aba Runs, experimentos
      separados por conta.
- [ ] Governança (opcional): lista de contas permitidas; o plano bloqueia contas fora dela.

## Validar na conta da empresa (teste final, depois de todas as fases)

Roteiro completo para o agente que vai ajudar na validação (o que foi feito na conta de teste, o
que adaptar e a ordem dos testes): `docs/validacao-conta-empresa.md`.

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
- [ ] Instalação: pacote publicado no repositório privado da empresa e a skill instalando o
      pacote na máquina (só na empresa; seção 3.1 do roteiro); `skills install` nas máquinas
      da empresa (Devin CLI, Linux e Windows).
- [ ] Consolidar o tratamento de erros (seção acima) com os erros reais.

### F2 em diante
- [ ] F2: tokenizer e config do modelo vindos do Hub para o dimensionamento (mesmo bloqueio de
      rede); Service Quotas para marcar instâncias sem quota; fontes internas de documentação.
- [ ] F2: AWS MCP Server (Agent Toolkit for AWS) é remoto e gerenciado; confirmar se a
      governança da empresa permite, caso as skills da AWS passem a ser usadas junto.
- [ ] F2: `bitsandbytes>=0.49` (QLoRA) instalado pelo pip no job: em VPC sem internet, precisa do
      mirror interno de pacotes; conferir a DLC 2.10/py313 na região da empresa.
- [ ] F2: harness e modelo que os cientistas usam na empresa (ex.: Claude Code via Bedrock): rodar as
      evals nesse arranjo antes de liberar as skills.
- [ ] F3: instalação do studio (MLflow, Gradio) nos laptops da empresa, portas locais, leitura do
      S3 com KMS.
- [ ] F4: ver "F4 · Endpoint e reaper na conta da empresa" abaixo.
- [ ] F6: `trl` pelo pip no job (mirror); DPO/KTO/ORPO/CPT pequenos.
- [ ] F7: quotas de instâncias com várias GPUs; FSDP e DDP em GPU (primeira vez em qualquer
      conta).
- [ ] F8: ECR dos containers nativos (outra conta de ECR por região) acessível pela VPC;
      `pyarrow`/`lightgbm` pelo mirror; quota de CPU de treino.

### F4 · Endpoint e reaper na conta da empresa (anotado em 09/12/2026)

A implementação de referência (branch `f4-playground-conta-teste`) vale para a conta de teste: o CLI cria o
endpoint via boto3 com as credenciais do usuário, e um admin instala o reaper (IAM role + Lambda +
EventBridge que apaga endpoints após 1 h sem uso ou 8 h de vida) com `reaper install`. Na conta
da empresa isso **não vai servir**: o deploy do endpoint terá que ser feito de outro jeito.

Permissão `ReaperCheck` da referência (por que existe): o `deploy` se recusa a criar endpoint sem
o reaper, porque um endpoint esquecido cobraria GPU sem parar. Para saber se o reaper existe, o
CLI lê a Lambda (`lambda:GetFunction`: existe e o código é o do pacote, pelo `CodeSha256`) e a
regra do EventBridge (`events:DescribeRule`: existe e está `ENABLED`). Sem as duas, a leitura dá
acesso negado e o `deploy` bloqueia com `reaper_missing`. São só de leitura e restritas aos dois
ARNs (o cientista não altera nem dispara o reaper); dá para trocar `GetFunction` por
`GetFunctionConfiguration` (sem código e sem tags). Política completa no guia de setup do branch.

O que provavelmente quebra na empresa:
- Usuário criando IAM role, Lambda e regra do EventBridge pelo CLI: recursos assim saem por IaC
  (Terraform/pipeline) e revisão, não de um laptop.
- Cientista criando endpoint direto (`CreateModel`, `CreateEndpointConfig`, `CreateEndpoint`,
  `CreateInferenceComponent`) e passando a execution role: pode estar negado por SCP ou exigir
  VPC, KMS, tags e imagens aprovadas.
- `ReaperCheck` pode não ser concedido, ou a limpeza pode ser outra (TTL da própria plataforma).
- Lambda do reaper sem acesso à API do SageMaker se precisar rodar em VPC sem internet.

O que levantar:
- [ ] Quem pode criar endpoints e por qual caminho (console, pipeline, Service Catalog, time de
      plataforma), e se já existe um padrão interno de endpoint de teste com TTL.
- [ ] SCPs e tag policies para SageMaker hosting; VPC, KMS, network isolation obrigatórios.
- [ ] Imagem de inferência permitida (LMI/vLLM da AWS ou espelho interno no ECR).
- [ ] Como a limpeza por TTL é garantida (reaper da plataforma, Config rules, budget).

Como adaptar o código (não decidido):
- Separar o deploy em backends: o da referência (boto3 direto) e o da empresa (ex.: disparar o
  pipeline/IaC ou chamar a API da plataforma), mantendo o plano com hash, o `deploy_pending`, o
  `invoke` e o Playground.
- Checagem do reaper configurável (Lambda do iu-ai-engineer, mecanismo da plataforma, ou
  desligada quando a governança já garante o TTL), sem perder a regra de "nenhum endpoint sem
  limpeza garantida".

## Roadmap

Técnicas além do SFT (DPO, multi-GPU, full FT, CPT, RL): `docs/roadmap-tecnicas.md`.

Ver `docs/design.md`, seção Roadmap (F0 a F8).

- F7 · Full fine-tuning e várias GPUs: implementada em 14/12/2026 (seção "F7" acima).
- F8 · ML clássico: implementada em 14/12/2026 (seção "F8" acima).
- Gate final: roteiro de validação na conta da empresa em `docs/validacao-conta-empresa.md`.
