"""Studio local: sincroniza os runs do S3 num MLflow local (SQLite) e mostra numa UI em Gradio.

- `store`: MLflow local em ~/.iu-ai-engineer (um experimento por projeto, um run por job).
- `sync`: poller que lê o contrato de tracking no S3 e o estado do job no SageMaker.
- `views`: dados das telas (funções puras).
- `app`: UI em Gradio (lista de runs, detalhe ao vivo, logs, comparação).

TODO(F4): playground com endpoint temporário (TTL) e registro de prompts no run.
TODO(F5): submissão pelo studio (editar o job.yaml, revisar o plano, submeter).
"""
