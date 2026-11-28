"""Módulo de tracking que roda dentro do training job.

Este pacote é copiado para o `source_dir` do job no `submit`, então só pode depender
da stdlib e do boto3, e só usa imports relativos entre os próprios arquivos.
Dentro do job ele fica disponível como `iu_tracking`.
"""

from .writer import S3RunWriter

__all__ = ["S3RunWriter"]
