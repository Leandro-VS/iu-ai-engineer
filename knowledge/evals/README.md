# evals/

Cada arquivo `*.yaml` é um pedido de cientista com o `job.yaml` esperado e o motivo
de cada escolha. Os evals rodam a cada mudança de skill, template ou catálogo, nos três
harnesses suportados (Claude Code, Devin CLI e OpenCode).

Métricas: job válido na primeira tentativa, imagem correta, instância adequada e zero
violações de política.

TODO(adiado): coletar de 20 a 30 pedidos reais (depende das fontes internas).
O `exemplo-lora.yaml` serve só para fixar o formato.
