"""Backends de inferencia (LLM + embeddings) — Fase 1.3.

Abstrae de DÓNDE se sirven la generación y los embeddings, para poder pasar de
Ollama (default, bajo costo, sin batching real) a un servidor con BATCHING/colas
para concurrencia: vLLM o TGI (generación) y TEI (embeddings), todos vía API
OpenAI-compatible. Seleccionable por env, SIN tocar los llamadores
(rag.embed_texts / rag.generate_answer):

    RAG_LLM_BACKEND    = ollama (default) | openai
    RAG_EMBED_BACKEND  = ollama (default) | openai
    RAG_LLM_BASE_URL   = http://vllm:8000/v1      (cuando backend=openai)
    RAG_EMBED_BASE_URL = http://tei:8080/v1       (cuando backend=openai)
    RAG_LLM_API_KEY / RAG_EMBED_API_KEY = opcional (servers locales no suelen pedir)

⚠️CAL: cambiar el MODELO de embeddings (no sólo el server) desplaza las distancias
→ re-ingestar + re-calibrar MAX_DISTANCE + re-correr el eval. Mantener el mismo
modelo (p.ej. nomic-embed-text servido por TEI) NO requiere recalibración.
"""
from __future__ import annotations

import os

import httpx
import ollama

import logging_setup
import tracing

log = logging_setup.get_logger("backends")


class BackendError(RuntimeError):
    """Falla del backend de inferencia (server caído, modelo ausente, etc.)."""


def _timeout() -> float:
    return float(os.environ.get("RAG_BACKEND_TIMEOUT", "120"))


# --- Embeddings --------------------------------------------------------------


def embed(inputs: list[str], model: str) -> list[list[float]]:
    """Embebe `inputs` con el backend seleccionado. Devuelve un vector por input."""
    backend = os.environ.get("RAG_EMBED_BACKEND", "ollama").strip().lower()
    if backend == "openai":
        return _openai_embed(inputs, model)
    return _ollama_embed(inputs, model)


def _ollama_embed(inputs: list[str], model: str) -> list[list[float]]:
    # Batch (/api/embed) con fallback serial (/api/embeddings) para servers viejos.
    try:
        resp = ollama.embed(model=model, input=inputs)
        vectors = [list(v) for v in resp.embeddings]
        if len(vectors) == len(inputs):
            return vectors
        log.warning("batch embed devolvió %d vectores para %d inputs; uso serial",
                    len(vectors), len(inputs))
    except Exception as exc:  # noqa: BLE001 - degradamos a la ruta serial de compat
        # NO silencioso: dejamos rastro de POR QUÉ se degradó (server viejo vs falla real).
        log.warning("batch embed (/api/embed) falló, degradando a serial: %s", exc)
    try:
        return [ollama.embeddings(model=model, prompt=t)["embedding"] for t in inputs]
    except Exception as exc:  # noqa: BLE001
        raise BackendError(f"Ollama embeddings falló (modelo '{model}'): {exc}") from exc


def _openai_embed(inputs: list[str], model: str) -> list[list[float]]:
    base = _base_url("RAG_EMBED_BASE_URL")
    try:
        resp = httpx.post(
            f"{base}/embeddings",
            headers=_headers("RAG_EMBED_API_KEY"),
            json={"model": model, "input": inputs},
            timeout=_timeout(),
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]
    except BackendError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BackendError(f"backend OpenAI-embeddings ({base}) falló: {exc}") from exc


# --- Generación --------------------------------------------------------------


def _ollama_options(temperature: float, seed: int) -> dict:
    """Opciones para Ollama: temperatura + seed (reproducibilidad) y, OPT-IN por
    env, topes que acotan la latencia en CPU sin cambiar el texto cuando no se
    configuran (comportamiento neutro para el eval):
      RAG_NUM_PREDICT  → tope de tokens generados (acota el peor caso)
      RAG_NUM_CTX      → tamaño de la ventana de contexto
    """
    opts: dict = {"temperature": temperature, "seed": seed}
    num_predict = os.environ.get("RAG_NUM_PREDICT", "").strip()
    if num_predict:
        opts["num_predict"] = int(num_predict)
    num_ctx = os.environ.get("RAG_NUM_CTX", "").strip()
    if num_ctx:
        opts["num_ctx"] = int(num_ctx)
    return opts


def chat(system: str, user: str, *, model: str, temperature: float, seed: int) -> str:
    """Genera una respuesta con el backend seleccionado."""
    backend = os.environ.get("RAG_LLM_BACKEND", "ollama").strip().lower()
    with tracing.span(f"chat {model}", "LLM", {"gen_ai.operation.name": "chat",
                                               "gen_ai.request.model": model}):
        if backend == "openai":
            return _openai_chat(system, user, model=model, temperature=temperature, seed=seed)
        return _ollama_chat(system, user, model=model, temperature=temperature, seed=seed)


def chat_stream(system: str, user: str, *, model: str, temperature: float, seed: int):
    """Igual que `chat`, pero PRODUCE el texto en fragmentos a medida que el
    modelo lo genera (mejora la latencia percibida: el usuario ve la respuesta
    aparecer al instante en vez de esperar el bloque completo).

    El texto final es idéntico al de `chat` con los mismos parámetros (mismos
    tokens, sólo que incrementales) → el eval/gate no se ve afectado.

    Para el backend OpenAI-compatible (vLLM/TGI) por ahora se cae a un único
    fragmento (sin SSE); el streaming real de ese server se agrega cuando se use
    en producción.
    """
    backend = os.environ.get("RAG_LLM_BACKEND", "ollama").strip().lower()
    if backend == "openai":
        yield _openai_chat(system, user, model=model, temperature=temperature, seed=seed)
        return
    try:
        stream = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options=_ollama_options(temperature, seed),
            stream=True,
        )
        for part in stream:
            piece = part.get("message", {}).get("content", "")
            if piece:
                yield piece
    except Exception as exc:  # noqa: BLE001
        raise BackendError(f"Ollama chat (stream) falló (modelo '{model}'): {exc}") from exc


def _ollama_chat(system: str, user: str, *, model: str, temperature: float, seed: int) -> str:
    try:
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options=_ollama_options(temperature, seed),
        )
        tracing.current().set({"gen_ai.usage.input_tokens": resp.get("prompt_eval_count"),
                               "gen_ai.usage.output_tokens": resp.get("eval_count")})
        return resp["message"]["content"].strip()
    except Exception as exc:  # noqa: BLE001
        raise BackendError(f"Ollama chat falló (modelo '{model}'): {exc}") from exc


def _openai_chat(system: str, user: str, *, model: str, temperature: float, seed: int) -> str:
    base = _base_url("RAG_LLM_BASE_URL")
    try:
        resp = httpx.post(
            f"{base}/chat/completions",
            headers=_headers("RAG_LLM_API_KEY"),
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "seed": seed,
            },
            timeout=_timeout(),
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except BackendError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BackendError(f"backend OpenAI-chat ({base}) falló: {exc}") from exc


# --- Re-ranking (cross-encoder) ----------------------------------------------


def rerank(query: str, documents: list[str]) -> list[float]:
    """Puntúa la relevancia de cada documento para `query` con un cross-encoder
    (re-ranker) servido por TEI (`/rerank`). Devuelve UN score por documento,
    ALINEADO al orden de entrada (mayor = más relevante).

    A diferencia del bi-encoder de embeddings (que compara vectores calculados por
    separado), el cross-encoder LEE la query y el chunk JUNTOS → captura relevancia
    que el vector se pierde (el chunk que RESPONDE una definición/enumeración rankea
    bajo por distancia coseno Y por frecuencia léxica, pero el cross-encoder lo sube).

    Sólo se invoca con el re-ranker habilitado (RAG_RERANKER) y DESPUÉS del gate
    → gate-safe. Configuración:
        RAG_RERANK_URL = http://tei-rerank:80   (base del servicio TEI de rerank)
    """
    if not documents:
        return []
    base = _base_url("RAG_RERANK_URL")
    try:
        resp = httpx.post(
            f"{base}/rerank",
            headers=_headers("RAG_RERANK_API_KEY"),
            json={"query": query, "texts": documents, "truncate": True},
            timeout=_timeout(),
        )
        resp.raise_for_status()
        # TEI devuelve [{"index": i, "score": s}, ...] (ordenado por score desc);
        # lo RE-ALINEAMOS al orden de entrada para que el caller sepa qué doc es cuál.
        scores = [0.0] * len(documents)
        for item in resp.json():
            scores[int(item["index"])] = float(item["score"])
        return scores
    except BackendError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BackendError(f"backend re-ranker ({base}) falló: {exc}") from exc


# --- Helpers -----------------------------------------------------------------


def _base_url(env_key: str) -> str:
    base = os.environ.get(env_key, "").strip().rstrip("/")
    if not base:
        raise BackendError(f"{env_key} no configurado para backend=openai")
    return base


def _headers(api_key_env: str) -> dict:
    key = os.environ.get(api_key_env, "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}
