# Monitoreo (Grafana + Prometheus) — on-premise

Observabilidad del RAG **sin egress**: Prometheus scrapea `/metrics` del RAG y Grafana
muestra el tablero. Todo dentro de la red interna del organismo.

## 1. Prometheus

Sumá el job de `prometheus-scrape.yml` a tu `prometheus.yml` (sección `scrape_configs`)
y recargá Prometheus. `/metrics` es **fail-closed**: configurá `RAG_METRICS_TOKEN` y
pasalo como Bearer en el job (recomendado), o `RAG_METRICS_PUBLIC=1` si está tras firewall.

## 2. Grafana

Importá `grafana-dashboard.json` (Dashboards → Import → Upload JSON) y elegí tu
datasource Prometheus cuando lo pida (`DS_PROMETHEUS`).

## 3. Qué muestra (y qué vigilar)

| Panel | Métrica | Alerta si… |
|-------|---------|-----------|
| Consultas (total) | `rag_queries_total` | — |
| **Tasa de abstención (1h)** | abstenciones / total | **sube de golpe** → algo se rompió en retrieval (índice/embeddings) |
| Errores (5m) | `rag_errors_total` | `> 0` sostenido → backend caído o rate-limit saturado |
| Consultas por resultado | `rate(rag_queries_total)` | caída a 0 con tráfico esperado → servicio degradado |
| Latencia p50/p95 | `rag_query_seconds` | p95 dispara → CPU saturada (ver Performance/GPU) |
| Errores por tipo | `rag_errors_total{tipo}` | `tipo=backend` → Ollama; `tipo=rate_limit` → abuso |

> La **tasa de abstención** es la métrica estrella: en producción, un salto brusco
> casi siempre significa que el índice quedó incompleto o que cambió el modelo de
> embeddings sin recalibrar. Vale una alerta dedicada.
