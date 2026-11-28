"""Instrumentação OpenTelemetry.

O pacote usa só a API do OpenTelemetry. Sem um SDK configurado, todas as chamadas
viram no-op, então a instrumentação já existe mas não envia nada para lugar nenhum.

TODO(adiado): definir o destino da telemetria. Quando houver, adicionar
`opentelemetry-sdk` + exporter OTLP e configurar pelas variáveis padrão
(`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, ...).
"""

from opentelemetry import trace

from iu_ai_engineer import __version__

tracer = trace.get_tracer("iu_ai_engineer", __version__)
