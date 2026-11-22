"""Tests del dispatch de backends de inferencia (Fase 1.3).

Herméticos: mockean `ollama` y `httpx`. Verifican que `RAG_*_BACKEND` enruta al
adapter correcto y que el parseo de la respuesta OpenAI-compatible (vLLM/TGI/TEI)
es correcto. NO levantan ningún server real.
"""
import types

import pytest

import backends


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_embed_ollama_es_el_default(monkeypatch):
    monkeypatch.delenv("RAG_EMBED_BACKEND", raising=False)
    monkeypatch.setattr(
        backends.ollama,
        "embed",
        lambda model, input: types.SimpleNamespace(embeddings=[[0.1, 0.2]] * len(input)),
    )
    assert backends.embed(["a", "b"], "nomic") == [[0.1, 0.2], [0.1, 0.2]]


def test_embed_openai_parsea_y_ordena_por_index(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_BACKEND", "openai")
    monkeypatch.setenv("RAG_EMBED_BASE_URL", "http://tei:8080/v1")
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, json=json)
        return _Resp({"data": [{"embedding": [9.0], "index": 1}, {"embedding": [8.0], "index": 0}]})

    monkeypatch.setattr(backends.httpx, "post", fake_post)
    out = backends.embed(["x", "y"], "nomic")
    assert out == [[8.0], [9.0]]  # reordenado por 'index'
    assert captured["url"] == "http://tei:8080/v1/embeddings"
    assert captured["json"]["model"] == "nomic"


def test_chat_ollama_es_el_default(monkeypatch):
    monkeypatch.delenv("RAG_LLM_BACKEND", raising=False)
    monkeypatch.setattr(
        backends.ollama,
        "chat",
        lambda model, messages, options: {"message": {"content": " hola "}},
    )
    assert backends.chat("s", "u", model="m", temperature=0, seed=1) == "hola"


def test_chat_openai_compatible(monkeypatch):
    monkeypatch.setenv("RAG_LLM_BACKEND", "openai")
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://vllm:8000/v1")

    def fake_post(url, headers, json, timeout):
        assert url == "http://vllm:8000/v1/chat/completions"
        assert json["seed"] == 42 and json["temperature"] == 0
        return _Resp({"choices": [{"message": {"content": "respuesta vLLM"}}]})

    monkeypatch.setattr(backends.httpx, "post", fake_post)
    assert backends.chat("sys", "user", model="llama", temperature=0, seed=42) == "respuesta vLLM"


def test_chat_stream_ollama_concatena_fragmentos(monkeypatch):
    monkeypatch.delenv("RAG_LLM_BACKEND", raising=False)
    parts = [
        {"message": {"content": "Hola"}},
        {"message": {"content": ", "}},
        {"message": {"content": "mundo"}},
        {"message": {"content": ""}},  # fragmento vacío: se ignora
    ]

    def fake_chat(model, messages, options, stream):
        assert stream is True
        return iter(parts)

    monkeypatch.setattr(backends.ollama, "chat", fake_chat)
    out = list(backends.chat_stream("s", "u", model="m", temperature=0, seed=1))
    assert "".join(out) == "Hola, mundo"
    assert "" not in out  # los fragmentos vacíos no se emiten


def test_ollama_options_num_predict_y_ctx_son_opt_in(monkeypatch):
    monkeypatch.delenv("RAG_NUM_PREDICT", raising=False)
    monkeypatch.delenv("RAG_NUM_CTX", raising=False)
    # Sin env: comportamiento neutro (sólo temperatura + seed).
    assert backends._ollama_options(0, 42) == {"temperature": 0, "seed": 42}
    # Con env: se agregan los topes que acotan la latencia en CPU.
    monkeypatch.setenv("RAG_NUM_PREDICT", "256")
    monkeypatch.setenv("RAG_NUM_CTX", "4096")
    opts = backends._ollama_options(0, 42)
    assert opts["num_predict"] == 256 and opts["num_ctx"] == 4096


def test_openai_sin_base_url_es_backenderror(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_BACKEND", "openai")
    monkeypatch.delenv("RAG_EMBED_BASE_URL", raising=False)
    with pytest.raises(backends.BackendError):
        backends.embed(["a"], "nomic")


def test_ollama_embed_falla_es_backenderror(monkeypatch):
    monkeypatch.delenv("RAG_EMBED_BACKEND", raising=False)

    def boom(*a, **k):
        raise RuntimeError("ollama caído")

    monkeypatch.setattr(backends.ollama, "embed", boom)
    monkeypatch.setattr(backends.ollama, "embeddings", boom)
    with pytest.raises(backends.BackendError):
        backends.embed(["a"], "nomic")
