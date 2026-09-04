# Imagen de la app (API + core RAG). 100% on-premise: no descarga modelos en
# runtime (los sirve Ollama/vLLM/TEI por red interna). Multi-stage liviano.
FROM python:3.12-slim

WORKDIR /app

# Binario de OCR (Tesseract + idioma español) para PDFs escaneados (RAG_OCR=true).
# Es offline: no descarga nada en runtime, respeta el air-gap.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*

# Dependencias primero (capa cacheable)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código (+ eval_set.yaml: la red de seguridad del eval; + scripts/ para ops:
# log_metrics.py, hooks). Para correr el análisis de logs en el server.
COPY *.py ./
COPY eval_set.yaml ./
# eval_records.json de referencia: para que /confiabilidad muestre números REALES en un
# container fresco (sino queda "sin corrida reciente" hasta re-correr eval.py).
COPY eval_records.json ./
COPY scripts/ ./scripts/

# Telemetría/egress apagados de forma defensiva (cinturón y tiradores)
ENV ANONYMIZED_TELEMETRY=FALSE \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# SHA del commit desplegado: lo inyecta deploy.sh como build-arg y lo horneamos en
# el entorno para que /version lo exponga. Va al final a propósito: cambia en cada
# build pero NO debe invalidar la cache de pip ni del código (capas de arriba).
ARG GIT_SHA=unknown
ENV RAG_GIT_SHA=$GIT_SHA

EXPOSE 8088

# Readiness: el orquestador no rutea hasta que /ready dé 200 (índice cargado)
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8088/health',timeout=3).status==200 else 1)"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8088", "--workers", "4"]
