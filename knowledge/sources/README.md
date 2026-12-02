# sources/

`manifest.yaml` lista as fontes do corpus do `iu-ai-engineer docs search`: repositório e
versão fixada (tag ou commit) ou URL, e as etiquetas por técnica. Aprovadas em 30/11/2026.

Para regenerar o corpus (precisa de internet; as fontes `web` exigem acesso aos sites da AWS):

    uv run python knowledge/scripts/build_corpus.py

O resultado vai para `src/iu_ai_engineer/knowledge/` (`corpus.jsonl` e `corpus_manifest.json`) e
sai junto com o pacote. Para uma técnica nova (docs/roadmap-tecnicas.md), acrescente fontes com
uma etiqueta nova e regenere.
