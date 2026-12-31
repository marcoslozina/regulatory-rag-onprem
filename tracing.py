"""OpenTelemetry traces, opt-in with RAG_TRACING=1 (docs/adr/0004).

The only project module that imports OpenTelemetry. Three rules:

- Metadata only: attributes outside ATTRS are dropped, and exception messages are never
  recorded. Question, evidence and answer text cannot reach a span.
- Nothing leaves the network: the collector must resolve to loopback or private addresses.
- A tracing problem never affects a query: with bad settings, tracing stays off.

    RAG_TRACING=1
    RAG_TRACE_HMAC_KEY=<at least 32 characters>    turns the question into an opaque id
    OTEL_EXPORTER_OTLP_TRACES_ENDPOINT             default http://127.0.0.1:6006/v1/traces
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

import logging_setup

log = logging_setup.get_logger("tracing")

DEFAULT_ENDPOINT = "http://127.0.0.1:6006/v1/traces"
MIN_KEY_LENGTH = 32

ATTRS = frozenset({
    "openinference.span.kind", "error.type",
    "gen_ai.operation.name", "gen_ai.agent.name", "gen_ai.request.model",
    "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
    "rag.query.id", "rag.abstained", "rag.abstention.cause",
    "rag.agent.attempt", "rag.agent.trail", "rag.draft.produced", "rag.verifier.approved",
    "rag.sources.count", "rag.sources.documents",
    "rag.gate.decision", "rag.gate.distance", "rag.gate.threshold",
})

_lock = threading.Lock()
_started = False
_provider: Any = None


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _key() -> str:
    return os.environ.get("RAG_TRACE_HMAC_KEY", "")


def endpoint_is_private(url: str) -> bool:
    """True when every address the host resolves to is loopback or private."""
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            return False
        found = socket.getaddrinfo(parts.hostname, parts.port or 80, type=socket.SOCK_STREAM)
        addresses = [ipaddress.ip_address(str(item[4][0]).split("%")[0]) for item in found]
    except (OSError, ValueError):
        return False
    return bool(addresses) and all(a.is_loopback or a.is_private for a in addresses)


def _build_provider() -> Any:
    if not _on("RAG_TRACING") or _on("OTEL_SDK_DISABLED"):
        return None
    if len(_key()) < MIN_KEY_LENGTH:
        log.error("tracing off: RAG_TRACE_HMAC_KEY needs at least %d characters", MIN_KEY_LENGTH)
        return None
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip() or DEFAULT_ENDPOINT
    if not endpoint_is_private(endpoint):
        log.error("tracing off: OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is not a private address")
        return None
    try:
        import requests
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # A proxy variable or a redirect could still carry spans outside: allow neither.
        session = requests.Session()
        session.trust_env = False
        session.max_redirects = 0
        exporter = OTLPSpanExporter(endpoint=endpoint, timeout=5, session=session)
        service = os.environ.get("OTEL_SERVICE_NAME", "regulatory-rag")
        # Private provider: a dependency may claim the global one.
        provider = TracerProvider(resource=Resource({"service.name": service}))
        provider.add_span_processor(BatchSpanProcessor(exporter))
        return provider
    except Exception as exc:  # noqa: BLE001 - tracing must never break the application
        log.error("tracing off: could not start (%s)", type(exc).__name__)
        return None


def _tracer() -> Any:
    global _started, _provider
    if not _started:
        with _lock:
            if not _started:
                _provider = _build_provider()
                _started = True
    return _provider.get_tracer("regulatory-rag") if _provider is not None else None


def install(provider: Any) -> None:
    """Use this provider, or None to read the environment again. For tests."""
    global _started, _provider
    with _lock:
        _provider, _started = provider, provider is not None


def shutdown() -> None:
    """Send what is pending. Call it before a short-lived process exits."""
    if _provider is not None:
        _provider.shutdown()


def query_id(question: str) -> str:
    """Same question, same id. Without the key it cannot be checked against a guess."""
    return hmac.new(_key().encode(), question.encode(), hashlib.sha256).hexdigest()[:32]


class Span:
    """Handle that drops anything outside the allow-list and never raises."""

    def __init__(self, otel_span: Any = None) -> None:
        self._span = otel_span

    @property
    def recording(self) -> bool:
        return self._span is not None

    def set(self, attrs: dict[str, Any]) -> None:
        if self._span is None:
            return
        try:
            for key, value in attrs.items():
                if key in ATTRS and value is not None:
                    self._span.set_attribute(key, value)
        except Exception as exc:  # noqa: BLE001
            log.warning("span attribute dropped (%s)", type(exc).__name__)

    def fail(self, exc: BaseException) -> None:
        """Record the error type only: messages may carry URLs or document text."""
        if self._span is None:
            return
        try:
            from opentelemetry.trace import Status, StatusCode

            self._span.set_attribute("error.type", type(exc).__name__)
            self._span.set_status(Status(StatusCode.ERROR))
        except Exception as inner:  # noqa: BLE001
            log.warning("span error dropped (%s)", type(inner).__name__)


_INERT = Span()


@contextmanager
def span(name: str, kind: str, attrs: dict[str, Any] | None = None, *,
         root: bool = False) -> Iterator[Span]:
    """Open a span. Unless `root`, it only records inside another span of ours."""
    manager = None
    handle = Span()
    try:
        tracer = _tracer()
        if tracer is not None and (root or current().recording):
            manager = tracer.start_as_current_span(
                name, record_exception=False, set_status_on_exception=False)
            handle = Span(manager.__enter__())
            handle.set({"openinference.span.kind": kind, **(attrs or {})})
    except Exception as exc:  # noqa: BLE001
        log.warning("span not opened (%s)", type(exc).__name__)
        manager, handle = None, Span()
    try:
        yield handle
    except BaseException as exc:
        handle.fail(exc)
        raise
    finally:
        if manager is not None:
            try:
                manager.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                log.warning("span not closed (%s)", type(exc).__name__)


def current() -> Span:
    """The span in progress, or an inert one."""
    if _provider is None:
        return _INERT
    try:
        from opentelemetry import trace

        active = trace.get_current_span()
        return Span(active) if active.is_recording() else _INERT
    except Exception:  # noqa: BLE001
        return _INERT
