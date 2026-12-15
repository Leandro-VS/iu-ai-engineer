# Roadmap de técnicas de fine-tuning

> Criado em 30/11/2026. Complementa [`design.md`](design.md) e [`../TODO.md`](../TODO.md).
>
> **Atualizado em 10/12/2026 (F6):** T2 (DPO, ORPO, KTO) e um CPT pequeno (LoRA, uma GPU)
> entraram no template; script próprio (`task: custom`) com checagem do contrato; T6 (RL) teve
> o spike dos trainers da AWS e aguarda decisão (`design.md`, seção "Técnicas de LLM (F6)").

A v1 cobre SFT com LoRA e QLoRA numa única GPU. Este documento registra como evoluir para outras
técnicas: a ordem, o que cada uma exige e o que precisa estar documentado antes de começar.

**Decisão:** as fontes de documentação de cada técnica só são coletadas e indexadas quando a
técnica entra no roadmap ativo. Coletar antes deixa o corpus desatualizado (TRL, PEFT,
transformers e as DLCs mudam rápido) e piora a busca das skills. Aqui ficam só os requisitos e a
lista de fontes candidatas.

## Preparação feita na v1 (F2)

Para que adicionar uma técnica seja barato:

- **Corpus etiquetado por técnica:** cada fonte no manifesto tem uma etiqueta (`sft`, `dpo`,
  `distributed`...). Uma técnica nova é um conjunto novo de fontes com a sua etiqueta.
- **Templates por técnica:** previsto `templates/<task>/`; na F6, um template só cobre SFT, DPO,
  ORPO, KTO e CPT (a técnica vem do `IU_TASK`).
- **Dimensionamento modular:** um modelo de memória por método, em vez de uma fórmula única.
- **`task` como ponto de extensão:** o schema só aceita técnicas implementadas; uma técnica nova
  entra no schema junto com o template, a política e o modelo de memória.

## Como escolher a técnica

Critérios para a skill recomendar uma técnica quando o roadmap tiver mais de uma. A v1 só tem SFT;
as outras ficam como "ainda não suportado" até entrarem no schema.

| Técnica | Use quando | Dados que exige |
| --- | --- | --- |
| SFT | Há uma resposta certa ou exemplar por entrada: classificação, extração, saída estruturada, imitar respostas de referência | Pares entrada → resposta |
| DPO | Várias respostas válidas, algumas melhores (tom, estilo, utilidade); qualidade subjetiva | Pares de preferência (escolhida × rejeitada), fixos antes do treino |
| RLVR | A saída pode ser verificada por código: testes passando, resposta matemática certa, restrições atendidas | Prompts e uma função de recompensa verificável |
| RLAIF | Qualidade subjetiva e difícil de pôr em regra, sem dados de preferência humana | Prompts e um modelo juiz que gera preferências ou notas |

Regras de desempate:

- Resposta verificável por regra → RLVR, não RLAIF.
- Já existem bons dados de preferência humana → DPO, não RLAIF.
- Há respostas de referência claras → SFT antes de qualquer otimização por preferência.
- Não use RLAIF se o juiz for mais fraco que o modelo treinado: o juiz limita a qualidade.
- Confira se o modelo base suporta a técnica antes de recomendar.

No roadmap, DPO está na T2 e RLVR na T6. RLAIF entra junto da T6, porque também gera durante o
treino e depende de um juiz. Para essas técnicas, avaliar também o serverless model customization
da AWS como backend em vez de implementar no template (ver `TODO.md`).

Critérios adaptados do guia de escolha de técnica da skill `aws-ai-ml` da AWS
(aws/agent-toolkit-for-aws, Apache-2.0; ver `../THIRD_PARTY_NOTICES.md`), no corpus com
`--tag techniques`.

## Roadmap

| Etapa | Técnica | Depende de | Por que nessa ordem |
| --- | --- | --- | --- |
| v1 | SFT com LoRA e QLoRA, uma GPU | — | Atende a maioria dos pedidos com custo baixo |
| T1 | Variações de SFT: DoRA, LoRA em todas as camadas lineares, packing, NEFTune | v1 | Mesmo fluxo e mesma GPU; ganho alto com pouco custo |
| T2 ✅ (F6) | Otimização por preferências: DPO, depois ORPO e KTO | v1 | Passo comum depois do SFT; cabe numa GPU com LoRA |
| T3 ✅ (F7) | Várias GPUs numa instância (DDP, FSDP) | v1 | Pré-requisito para modelos maiores e para full FT |
| T4 ✅ (F7) | Full fine-tuning | T3 | Exige sharding, checkpoints obrigatórios e custo alto |
| T5 | Continued pretraining (CPT) em escala | T3 | Datasets grandes, treinos longos, streaming de dados (o CPT pequeno, numa GPU, entrou na F6) |
| T6 | Reinforcement learning (GRPO, RLVR) | T2 | O mais complexo: geração durante o treino e recompensas (spike feito na F6; opções no `TODO.md`) |
| A decidir | Multimodal (modelos de visão e linguagem) | T1 | Outro formato de dados e outro pré-processamento |

Treino com várias instâncias (multi-node) entra junto da T4 ou da T5, quando um caso real exigir.

## Checklist de requisitos de cada técnica

Antes de implementar uma técnica, este checklist precisa estar preenchido:

1. **Quando usar e quando não usar**, para a skill recomendar e explicar o motivo.
2. **Formato do dataset** e como validar (campos, tamanho, amostragem no plano).
3. **Biblioteca e versões** compatíveis com a DLC escolhida.
4. **Template** do `train.py` e do `requirements.txt`.
5. **Mudanças no `job.yaml`** (campos, defaults) e nas **políticas** do core.
6. **Modelo de memória** para o dimensionamento.
7. **Instâncias e quotas** necessárias.
8. **Checkpoints e retomada.**
9. **Métricas** a acompanhar e **como avaliar** o resultado.
10. **Mudanças nas skills** e **cenários de eval**.
11. **Fontes a indexar**, com versões fixadas.
12. **Riscos na conta da empresa** (entram na seção do `TODO.md`).

## Técnicas em alto nível

### v1 · SFT com LoRA e QLoRA

- **Quando usar:** adaptar estilo, formato ou domínio com centenas a dezenas de milhares de
  exemplos prompt → resposta. QLoRA quando o modelo em 16 bits não cabe na GPU.
- **Dataset:** JSONL com `prompt` e `completion` (chat template do modelo).
- **Bibliotecas:** transformers, peft, accelerate; bitsandbytes para QLoRA.
- **Memória:** pesos em 16 bits (LoRA) ou 4 bits (QLoRA), adapter e otimizador pequenos,
  ativações por batch × `max_length` × camadas.

### T1 · Variações de SFT

- **Quando usar:** melhorar qualidade ou eficiência sem mudar o fluxo. DoRA e LoRA em todas as
  camadas lineares aproximam a qualidade do full FT; packing acelera datasets com exemplos curtos.
- **Dataset:** o mesmo do SFT.
- **Mudanças:** novos hiperparâmetros no template (`use_dora`, `lora_target_modules`,
  `packing`); avaliar migrar o template para o `SFTTrainer` do TRL.
- **Memória:** pequenas variações sobre o SFT (DoRA usa mais memória que LoRA).
- **Fontes candidatas:** PEFT (DoRA, opções de LoRA), TRL (`SFTTrainer`, packing).

### T2 · Otimização por preferências

- **Quando usar:** alinhar respostas a preferências (mais útil, mais seguro, um estilo) quando há
  pares de respostas boa e ruim. Normalmente depois de um SFT.
- **Dataset:** JSONL com `prompt`, `chosen` e `rejected`; validar o pareamento no plano.
- **Bibliotecas:** TRL (`DPOTrainer`, `ORPOTrainer`, `KTOTrainer`) com PEFT.
- **Mudanças:** `task: dpo` (e as outras), template próprio, hiperparâmetros como `beta`,
  `max_prompt_length`.
- **Memória:** modelo de referência; com LoRA ele é o próprio modelo base com o adapter
  desligado, sem segunda cópia. Dois exemplos (escolhido e rejeitado) por passo.
- **Métricas:** recompensa de escolhidas e rejeitadas, margem, acurácia de preferência.
- **Fontes candidatas:** TRL (DPO, ORPO, KTO), PEFT com TRL, exemplos de DPO do TRL.

### T3 · Várias GPUs numa instância (F7, implementada em 14/12/2026)

Feito: `distributed=Torchrun()` no `ModelTrainer` quando a instância tem mais de uma GPU; DDP no
LoRA/QLoRA, FSDP no full; política continua com uma instância. Detalhes em `docs/design.md`,
seção "Full fine-tuning e várias GPUs (F7)".

- **Quando usar:** modelo ou batch não cabem numa GPU, ou para reduzir o tempo de treino.
- **Mudanças:** `ModelTrainer` com `distributed` (torchrun); política `single-instance-v1`
  passa a permitir várias GPUs numa instância; o plano mostra o número de GPUs.
- **Memória:** depende da estratégia: DDP replica o modelo em cada GPU; FSDP divide pesos,
  gradientes e otimizador entre elas.
- **Instâncias:** g5.12xlarge, g6.12xlarge, p4d; quotas próprias.
- **Fontes candidatas:** SDK v3 (treino distribuído), exemplos de `training/` com FSDP,
  Accelerate e FSDP no transformers.

### T4 · Full fine-tuning (F7, implementada em 14/12/2026)

Feito: adapter `full` em todas as técnicas (`sft-full`, `dpo-full`...), FSDP `full_shard`, bf16
obrigatório, `size` com instâncias de várias GPUs e aviso de checkpoints ~7× o modelo. Escolhido
FSDP (nativo do PyTorch/transformers, sem pacote extra) em vez de DeepSpeed; checkpoints seguem
opcionais (o plano avisa do tamanho).

- **Quando usar:** mudança grande de comportamento ou domínio, com dataset grande, quando LoRA não
  chega na qualidade necessária.
- **Mudanças:** `task: full-ft`, template com FSDP ou DeepSpeed ZeRO-3, checkpoints obrigatórios,
  limites de custo mais altos e aviso explícito no plano.
- **Memória:** cerca de 16 bytes por parâmetro com Adam em precisão mista, antes das ativações;
  dividido entre GPUs com sharding.
- **Fontes candidatas:** DeepSpeed com transformers, FSDP, exemplos distribuídos da AWS.

### T5 · Continued pretraining

- **Quando usar:** ensinar conhecimento de domínio a partir de texto bruto em grande volume.
- **Dataset:** texto bruto em grande escala; tokenização e empacotamento antes ou durante o treino.
- **Mudanças:** canais em FastFile ou streaming, treinos de horas a dias, checkpoints frequentes,
  possivelmente várias instâncias.
- **Fontes candidatas:** guias de pretraining do transformers, dados em streaming no SageMaker.

### T6 · Reinforcement learning

- **Quando usar:** tarefas com resposta verificável (matemática, código, formato) em que a
  recompensa pode ser calculada.
- **Mudanças:** geração durante o treino (vLLM), funções de recompensa escritas pelo usuário,
  avaliação contínua; o modelo de custo muda bastante.
- **Fontes candidatas:** TRL (`GRPOTrainer`), vLLM com TRL.

## Próximos passos

- Na F2, preparar o corpus etiquetado, os templates por técnica e o dimensionamento modular.
- Ao escolher a próxima técnica (depois da v1), preencher o checklist dela e só então coletar
  as fontes.
