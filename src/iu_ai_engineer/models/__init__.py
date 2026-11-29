"""Cache central de modelos no bucket do projeto (prefixo `models/`).

- `cache.py`: lado do laptop (chave do cache, verificação de cache hit, resolução do commit).
- `fill_job.py`: script do job de cache em CPU, copiado para o `source_dir` do job.
"""
