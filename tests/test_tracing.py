"""Traces of the agent run: what they show, what they must never contain, and egress."""
from __future__ import annotations

import ast
import pathlib
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("langgraph", reason="needs requirements-agents.txt")
pytest.importorskip("opentelemetry.exporter.otlp.proto.http", reason="needs requirements-agents.txt")

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import backends
import tracing
from agents import graph
from agents.domain import Evidence, Finding, Verdict

KEY = "k" * 32
EVIDENCE = (Evidence("CANARY-EVIDENCE", "reglamento.txt", 1),)
DRAFT = Finding(EVIDENCE, "CANARY-ANSWER")


class Researcher:
    def __init__(self, finding: Finding) -> None:
        self._finding = finding

    def research(self, question: str, attempt: int, feedback: str) -> Finding:
        return self._finding


class Verifier:
    def __init__(self, approved: bool = True) -> None:
        self._approved = approved

    def verify(self, question: str, finding: Finding) -> Verdict:
        return Verdict(self._approved, "CANARY-REASON")


@pytest.fixture(autouse=True)
def clean_tracing(monkeypatch):
    for name in ("RAG_TRACING", "OTEL_SDK_DISABLED", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RAG_TRACE_HMAC_KEY", KEY)
    tracing.install(None)
    yield
    tracing.shutdown()
    tracing.install(None)


@pytest.fixture
def exported():
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracing.install(provider)
    return memory


def by_name(memory):
    return {s.name: s for s in memory.get_finished_spans()}


def test_answered_run_is_one_trace_under_the_supervisor(exported):
    graph.run("q", Researcher(DRAFT), Verifier())
    spans = by_name(exported)
    root = spans["invoke_agent supervisor"]
    assert list(root.attributes["rag.agent.trail"]) == ["research", "verify", "finish"]
    assert root.attributes["rag.abstained"] is False
    for child in ("invoke_agent researcher", "invoke_agent verifier"):
        assert spans[child].parent.span_id == root.context.span_id


@pytest.mark.parametrize(("finding", "approved", "cause"), [
    (Finding((), None), True, "no_relevant_evidence"),
    (Finding(EVIDENCE, None), True, "draft_refused"),
    (DRAFT, False, "verifier_rejected"),
])
def test_abstention_says_why(exported, finding, approved, cause):
    graph.run("q", Researcher(finding), Verifier(approved))
    attributes = by_name(exported)["invoke_agent supervisor"].attributes
    assert (attributes["rag.abstained"], attributes["rag.abstention.cause"]) == (True, cause)


def test_no_text_reaches_a_span(exported):
    graph.run("CANARY-QUESTION", Researcher(DRAFT), Verifier(False))
    dump = "".join(s.to_json() for s in exported.get_finished_spans())
    assert "CANARY" not in dump
    assert tracing.query_id("CANARY-QUESTION") in dump


def test_error_keeps_the_type_and_drops_the_message(exported, monkeypatch):
    def down(*args, **kwargs):
        raise backends.BackendError("CANARY http://user:secret@host")

    monkeypatch.setattr(backends, "_ollama_chat", down)

    class Asks:
        def research(self, question: str, attempt: int, feedback: str) -> Finding:
            backends.chat("s", "u", model="m", temperature=0, seed=1)
            raise AssertionError("unreachable")

    with pytest.raises(backends.BackendError):
        graph.run("q", Asks(), Verifier())
    chat = by_name(exported)["chat m"]
    assert chat.attributes["error.type"] == "BackendError"
    assert "CANARY" not in "".join(s.to_json() for s in exported.get_finished_spans())


def test_model_call_outside_a_run_records_nothing(exported, monkeypatch):
    monkeypatch.setattr(backends, "_ollama_chat", lambda *a, **k: "ok")
    assert backends.chat("s", "u", model="m", temperature=0, seed=1) == "ok"
    assert exported.get_finished_spans() == ()


def test_off_by_default():
    threads = threading.active_count()
    assert graph.run("q", Researcher(DRAFT), Verifier()).answer == "CANARY-ANSWER"
    assert tracing._provider is None and threading.active_count() == threads


@pytest.mark.parametrize("variables", [
    {"RAG_TRACE_HMAC_KEY": "short"},
    {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://8.8.8.8/v1/traces"},
    {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://user:pw@127.0.0.1/v1/traces"},
    {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "ftp://127.0.0.1/v1/traces"},
])
def test_bad_settings_turn_tracing_off_but_still_answer(monkeypatch, variables):
    monkeypatch.setenv("RAG_TRACING", "1")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    assert graph.run("q", Researcher(DRAFT), Verifier()).answer == "CANARY-ANSWER"
    assert tracing._provider is None


@pytest.mark.parametrize(("addresses", "allowed"), [
    (["172.18.0.5"], True),
    (["8.8.8.8"], False),
    (["10.0.0.1", "8.8.8.8"], False),   # one public address is enough to refuse
])
def test_every_resolved_address_must_be_private(monkeypatch, addresses, allowed):
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(0, 0, 0, "", (ip, 80)) for ip in addresses])
    assert tracing.endpoint_is_private("http://phoenix:6006/v1/traces") is allowed


def test_spans_arrive_at_a_real_local_collector(monkeypatch):
    received: list[tuple[str, bytes]] = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("RAG_TRACING", "1")
        # A proxy that does not exist: if it were used, nothing would arrive.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
                           f"http://127.0.0.1:{server.server_port}/v1/traces")
        graph.run("CANARY-QUESTION", Researcher(DRAFT), Verifier())
        tracing.shutdown()
    finally:
        server.shutdown()
        server.server_close()
    assert [path for path, _ in received] == ["/v1/traces"]
    assert b"invoke_agent supervisor" in received[0][1] and b"CANARY" not in received[0][1]


def test_only_the_tracing_module_imports_opentelemetry():
    root = pathlib.Path(tracing.__file__).parent
    files = [*root.glob("*.py"), *(root / "agents").glob("*.py")]
    offenders = set()
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(n.split(".")[0] == "opentelemetry" for n in names):
                offenders.add(path.name)
    assert offenders == {"tracing.py"}
