"""Cache de respuestas (Fase 4 — Performance).

Las consultas se repiten muchísimo en un organismo ("¿qué dice la ordenanza X?").
Cachear la respuesta por (tenant, consulta normalizada) la vuelve INSTANTÁNEA y
descarga el LLM (el cuello de botella en CPU).

- Tenant-aware: nunca cruza datos entre organismos (multi-tenancy).
- TTL: consistencia eventual tras re-ingestar (default 300s); además hay clear().
- Solo se cachea el modo NO conversacional (con historial la respuesta depende del hilo).

Backend: **Redis si hay `RAG_REDIS_URL`** (COMPARTIDO entre procesos/workers y PERSISTE los
redeploys → el prewarm calienta el cache del server, y sobrevive un reinicio), con **fallback
a memoria por-proceso** si no hay Redis (dev/tests). El cache en memoria NO cruza procesos:
un `docker exec python ...` tiene su propio dict, por eso el prewarm SOLO sirve con Redis.

Config (env):
  RAG_CACHE       = 1 (default) | 0 para desactivar
  RAG_CACHE_TTL   = segundos de vida de cada entrada (default 300)
  RAG_CACHE_MAX   = máximo de entradas EN MEMORIA (default 512); con Redis lo maneja el TTL
  RAG_REDIS_URL   = redis://host:6379/0  → activa el backend compartido
"""
from __future__ import annotations

import os
import pickle
import threading
import time

import logging_setup

log = logging_setup.get_logger("cache")

_LOCK = threading.Lock()
_store: dict[tuple[str, str], tuple[float, object]] = {}  # fallback: (tenant, q_norm) -> (expira, valor)
_hits = 0
_misses = 0

_PREFIX = "ragcache:"
_client_cache = None
_client_for_url: str | None = None  # url para la que se resolvió _client_cache (incl. "")


def _enabled() -> bool:
    return os.environ.get("RAG_CACHE", "1").strip() != "0"


def _ttl() -> float:
    return float(os.environ.get("RAG_CACHE_TTL", "300"))


def _max() -> int:
    return int(os.environ.get("RAG_CACHE_MAX", "512"))


def _norm(q: str) -> str:
    """Normaliza la consulta: minúsculas + colapsa espacios (mismas preguntas → mismo hit)."""
    return " ".join((q or "").lower().split())


def _client():
    """Singleton perezoso del cliente Redis: uno por `RAG_REDIS_URL`. Devuelve None (→ cache
    en memoria) si no hay URL o si Redis no responde. Solo re-resuelve si la URL cambia, así
    NO paga el ping en cada llamada cuando no hay Redis (tests/dev)."""
    global _client_cache, _client_for_url
    url = os.environ.get("RAG_REDIS_URL", "").strip()
    if url == _client_for_url:
        return _client_cache
    _client_for_url = url
    _client_cache = None
    if not url:
        return None
    try:
        import redis  # import perezoso: solo si se usa Redis
        c = redis.from_url(url, socket_connect_timeout=1, socket_timeout=1)
        c.ping()
        _client_cache = c
    except Exception as exc:  # noqa: BLE001 - sin Redis, caemos a memoria (nunca rompe)
        log.warning("cache: Redis no disponible (%s) → cache en memoria por-proceso", exc)
        _client_cache = None
    return _client_cache


def _rkey(tenant: str, query: str) -> str:
    return f"{_PREFIX}{tenant}:{_norm(query)}"


def get(tenant: str, query: str):
    """Devuelve el valor cacheado para (tenant, query) o None si no hay/venció."""
    global _hits, _misses
    if not _enabled():
        return None
    c = _client()
    if c is not None:
        raw = None
        try:
            raw = c.get(_rkey(tenant, query))
        except Exception as exc:  # noqa: BLE001 - Redis caído en runtime → miss, nunca rompe
            log.warning("cache.get Redis falló (%s)", exc)
        with _LOCK:
            if raw is not None:
                _hits += 1
            else:
                _misses += 1
        if raw is None:
            return None
        try:
            return pickle.loads(raw)
        except Exception as exc:  # noqa: BLE001 - pickle viejo/incompatible → tratar como miss
            log.warning("cache.get deserialización falló (%s)", exc)
            return None

    # --- fallback en memoria por-proceso ---
    key = (tenant, _norm(query))
    now = time.monotonic()
    with _LOCK:
        v = _store.get(key)
        if v and v[0] > now:
            _hits += 1
            return v[1]
        if v:
            _store.pop(key, None)  # vencido
        _misses += 1
    return None


def put(tenant: str, query: str, value) -> None:
    """Cachea `value` para (tenant, query) con el TTL configurado."""
    if not _enabled():
        return
    c = _client()
    if c is not None:
        try:
            c.setex(_rkey(tenant, query), max(1, int(_ttl())), pickle.dumps(value))
        except Exception as exc:  # noqa: BLE001 - Redis caído → no cachea, nunca rompe
            log.warning("cache.put Redis falló (%s)", exc)
        return

    # --- fallback en memoria por-proceso ---
    key = (tenant, _norm(query))
    with _LOCK:
        if len(_store) >= _max() and key not in _store:
            now = time.monotonic()
            for k in [k for k, val in _store.items() if val[0] <= now]:
                _store.pop(k, None)  # purga vencidas
            if len(_store) >= _max():
                _store.pop(next(iter(_store)), None)  # FIFO: descarta la más vieja
        _store[key] = (time.monotonic() + _ttl(), value)


def clear(tenant: str | None = None) -> int:
    """Vacía el cache (p. ej. tras re-ingestar o recategorizar). Devuelve cuántas entradas
    borró. Con `tenant`, borra SOLO las de ese organismo; sin `tenant`, vacía todo."""
    c = _client()
    if c is not None:
        try:
            pattern = f"{_PREFIX}{tenant}:*" if tenant else f"{_PREFIX}*"
            keys = list(c.scan_iter(match=pattern, count=500))
            if keys:
                c.delete(*keys)
            return len(keys)
        except Exception as exc:  # noqa: BLE001
            log.warning("cache.clear Redis falló (%s)", exc)
            return 0

    with _LOCK:
        if tenant is None:
            n = len(_store)
            _store.clear()
            return n
        claves = [k for k in _store if k[0] == tenant]
        for k in claves:
            del _store[k]
        return len(claves)


def stats() -> dict:
    c = _client()
    if c is not None:
        entries = -1
        try:
            entries = sum(1 for _ in c.scan_iter(match=f"{_PREFIX}*", count=500))
        except Exception:  # noqa: BLE001
            pass
        return {"enabled": _enabled(), "backend": "redis", "entries": entries,
                "hits": _hits, "misses": _misses, "ttl": _ttl()}
    with _LOCK:
        return {"enabled": _enabled(), "backend": "memoria", "entries": len(_store),
                "hits": _hits, "misses": _misses, "ttl": _ttl()}


def reset_stats() -> None:
    """Para tests (backend en memoria)."""
    global _hits, _misses
    with _LOCK:
        _store.clear()
        _hits = _misses = 0
