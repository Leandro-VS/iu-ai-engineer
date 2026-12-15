# AGENTS.md — instruções para agentes de IA neste repositório

Vale para qualquer agente (Claude Code, OpenCode, Devin, Codex). Responda e escreva a documentação
em **português do Brasil**.

## O que é o projeto

O iu-ai-engineer é um pacote Python com CLI, skills de agente, tracking no S3 e um studio local
(Gradio + MLflow) para treinar e acompanhar jobs no SageMaker: fine-tuning de LLM (SFT, DPO, ORPO,
KTO, CPT; LoRA, QLoRA, full) e ML clássico (XGBoost, scikit-learn, LightGBM). Quem usa é cientista
de dados; o agente faz o trabalho pelo CLI.

## Por onde começar

1. `README.md`: uso e estado de cada comando.
2. `docs/design.md`: arquitetura, decisões e o estado de cada fase (fonte oficial do desenho).
3. `TODO.md`: pendências, validações e decisões em aberto (ex.: RLVR, opções A/B/C).
4. `docs/validacao-conta-empresa.md`: roteiro para validar na conta da empresa (o que foi feito na
   conta de teste, o que adaptar, a ordem dos testes).
5. `docs/setup-conta-aws-teste.md`: setup da conta pessoal de teste e o porquê de cada permissão.
6. `docs/roadmap-tecnicas.md`: técnicas de fine-tuning e o roadmap delas.

Estado (14/12/2026): F0–F3 validadas na conta de teste; F6, F7 e F8 implementadas e testadas
localmente, sem job real; F4 (playground/endpoint) adiada para a conta da empresa (referência no
branch `f4-playground-conta-teste`); F5 descartada (branch `f5-studio-submit`).

## Regras

**Segurança e custo**
- Nunca peça, leia, escreva ou registre chaves da AWS, tokens do Hugging Face ou senhas (chat,
  arquivos do repo ou logs). O login é feito pelo usuário no terminal dele.
- Comandos que geram custo ou criam recursos (`submit`, `models cache`, `warm-pool`, `deploy`)
  rodam primeiro sem `--yes`: mostre o plano e o custo e só confirme com o ok explícito do usuário.
- Não crie IAM, buckets, VPC endpoints, Lambdas ou outra infraestrutura pelo laptop na conta da
  empresa: descreva o pedido para o time de plataforma.
- Se uma política, SCP ou proxy bloquear algo, registre o erro exato e pare; não contorne.

**Git**
- Faça commit só quando o usuário pedir. O push é feito pelo usuário.
- Trabalhe num branch próprio; não altere a `main` direto sem o usuário pedir.
- Antes de commitar, rode testes, ruff e detect-secrets (comandos abaixo).

**Forma de trabalhar**
- Quando o usuário pedir uma explicação antes, explique e espere o ok antes de alterar código.
- Mude só o que foi pedido. Pontos em aberto que o usuário mandou deixar de lado continuam de lado.
- As explicações das skills e do agente para o cientista são didáticas: o que está acontecendo,
  por quê, quanto custa (números do CLI) e o que vem depois.

**Decisões técnicas fixas**
- Só SageMaker Python SDK **v3** (`ModelTrainer`); nunca `Estimator` nem classes do v2.
- URI de imagem e versão de framework vêm do catálogo (`iu-ai-engineer images resolve`), nunca de
  memória.
- Custo só pela AWS Price List API; não usar cost allocation tags.
- Não usar o MCP server da AWS; das skills da AWS, só reaproveitar conteúdo (corpus de docs).
- O modelo treinado fica no S3; o studio nunca baixa os pesos.
- Evals das skills rodam no Claude Code + Sonnet (CLI simulado, sem AWS).

## Ao terminar uma fase ou mudança relevante

Atualize no mesmo trabalho:
- a seção da fase em `docs/design.md` (e o roadmap dele);
- `TODO.md` (itens feitos, pendências e o que validar na conta da empresa);
- as permissões em `docs/setup-conta-aws-teste.md` (diga explicitamente se não há permissão nova);
- `docs/validacao-conta-empresa.md`, se a mudança afeta a validação na empresa;
- a skill afetada em `src/iu_ai_engineer/skills/` e as evals em `evals/cases/`.

O usuário também mantém um Claude Doc com o design ("iu-ai-engineer — Design do Projeto (v2)").
Se você tiver acesso a ele, atualize o status da fase; se não tiver, avise o usuário no fim.

## Comandos de desenvolvimento

```bash
uv sync                                   # ambiente de dev
uv run pytest -q                          # testes
uv run ruff check . && uv run ruff format --check .
uvx --from detect-secrets detect-secrets-hook --baseline .secrets.baseline <arquivos>
uv run python evals/run.py --list         # evals das skills
uv run python evals/run.py --case <id>    # um caso, Claude Code + Sonnet
uv tool install --editable .              # CLI no PATH para testar as skills
```

Testes de fumaça dos templates (sem AWS): `spikes/f6-template-smoke/` (LLM em CPU) e
`spikes/f8-tabular-smoke/` (ML clássico).

## Mapa do código

| Assunto | Onde |
| --- | --- |
| Schema do `job.yaml`, tarefas, plano, políticas | `src/iu_ai_engineer/core/` (`job_spec.py`, `tasks.py`, `plan.py`, `policies.py`) |
| Dimensionamento | `core/sizing.py`, `core/sizing_report.py` (LLM), `core/tabular.py` (ML clássico) |
| Submit e leitura da conta AWS | `src/iu_ai_engineer/aws/` (`submit.py`, `plan_env.py`) |
| CLI | `src/iu_ai_engineer/cli/main.py` |
| Templates do `init` | `src/iu_ai_engineer/templates/` (`lora-sft`, `tabular`) |
| Tracking (vai dentro do job) | `src/iu_ai_engineer/tracking/` |
| Studio | `src/iu_ai_engineer/studio/` |
| Catálogo de imagens | `src/iu_ai_engineer/catalogs/`, `knowledge/scripts/build_catalog.py` |
| Skills | `src/iu_ai_engineer/skills/*/SKILL.md` |
| Evals | `evals/` (`world.py` simula a AWS) |
