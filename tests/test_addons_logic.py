"""Tests de la lógica de los add-ons (búsqueda exhaustiva, comparación de versiones,
multi-formato, stats del dashboard, clear del store). Herméticos: sin Ollama, sin
pgvector, sin Chroma real (colección falsa / corpus monkeypatcheado).
"""
import json
import os

import pytest

import audit
import cache
import corpus
import ingest
import generation
import rag
import retrieval
import vectorstore


# --- _article_key (normalización de clave de artículo) -----------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Artículo 14 bis.- derechos", "art 14 bis"),
        ("[Artículo 9 (cont.)] sigue", "art 9"),
        ("ARTICULO 1º texto", "art 1"),     # ordinal se ignora (1º == 1)
        ("Art. 23.- otra", "art 23"),
        ("Preámbulo sin artículo", None),
    ],
)
def test_article_key(text, expected):
    assert rag._article_key(text) == expected


# --- compare_documents (diff determinístico artículo por artículo) -----------


def _chunk(source, page, text):
    return corpus.make_chunk(f"{source}-{page}", source, page, text)


def test_compare_documents_detecta_cambios(monkeypatch):
    v1 = [
        _chunk("v1.pdf", 1, "Artículo 1.- Texto que no cambia."),
        _chunk("v1.pdf", 2, "Artículo 2.- Versión vieja del artículo."),
        _chunk("v1.pdf", 3, "Artículo 3.- Este se elimina."),
    ]
    v2 = [
        _chunk("v2.pdf", 1, "Artículo 1.- Texto que no cambia."),
        _chunk("v2.pdf", 2, "Artículo 2.- Versión NUEVA y distinta del artículo."),
        _chunk("v2.pdf", 4, "Artículo 4.- Este se agrega."),
    ]
    monkeypatch.setattr(corpus, "load", lambda *a, **k: v1 + v2)
    res = rag.compare_documents("v1.pdf", "v2.pdf")
    assert res["agregados"] == ["art 4"]
    assert res["eliminados"] == ["art 3"]
    assert [m["articulo"] for m in res["modificados"]] == ["art 2"]
    assert res["sin_cambios"] == 1  # art 1 idéntico


def test_abstencion_del_llm_no_trae_fuentes(monkeypatch):
    """Si el gate pasa pero el LLM se abstiene, la respuesta NO debe traer citas."""
    chunk = rag.RetrievedChunk(text="texto", source="a.pdf", page=1, distance=0.1)

    class _Store:
        def count(self):
            return 1

    monkeypatch.setattr(retrieval, "retrieve", lambda q, **k: [chunk])
    monkeypatch.setattr(retrieval, "get_store", lambda: _Store())  # sin hybrid_query → rerank
    monkeypatch.setattr(retrieval, "hybrid_rerank", lambda *a, **k: [chunk])

    # El LLM se abstiene → sources vacío.
    monkeypatch.setattr(generation, "generate_answer", lambda *a, **k: rag.REFUSAL_PHRASE)
    assert rag.answer_question("¿algo puntual?").sources == []

    # El LLM responde normal → sí cita.
    monkeypatch.setattr(generation, "generate_answer", lambda *a, **k: "Respuesta (Fuente: a.pdf, pág. 1).")
    assert len(rag.answer_question("¿algo?").sources) == 1


def test_answer_question_stream_respeta_gate_del_llm(monkeypatch):
    """El streaming respeta el MISMO gate: si el LLM se abstiene, sin fuentes;
    si responde, cita. Espeja test_abstencion_del_llm_no_trae_fuentes."""
    chunk = rag.RetrievedChunk(text="texto", source="a.pdf", page=1, distance=0.1)

    class _Store:
        def count(self):
            return 1

    monkeypatch.setattr(retrieval, "retrieve", lambda q, **k: [chunk])
    monkeypatch.setattr(retrieval, "get_store", lambda: _Store())  # sin hybrid_query → rerank
    monkeypatch.setattr(retrieval, "hybrid_rerank", lambda *a, **k: [chunk])

    # El LLM se abstiene (en fragmentos) → texto = refusal, sin fuentes.
    monkeypatch.setattr(generation, "generate_answer_stream", lambda *a, **k: iter([rag.REFUSAL_PHRASE]))
    out = rag.StreamedAnswer()
    emitido = "".join(rag.answer_question_stream("¿algo puntual?", out=out))
    assert emitido.strip() == rag.REFUSAL_PHRASE
    assert out.sources == []

    # El LLM responde normal (en fragmentos) → sí cita y reconstruye el texto.
    monkeypatch.setattr(
        generation, "generate_answer_stream",
        lambda *a, **k: iter(["Respuesta ", "(Fuente: a.pdf, pág. 1)."]),
    )
    out2 = rag.StreamedAnswer()
    texto = "".join(rag.answer_question_stream("¿algo?", out=out2))
    assert "Respuesta" in texto
    assert len(out2.sources) == 1
    assert out2.text == "Respuesta (Fuente: a.pdf, pág. 1)."


def test_answer_question_stream_abstencion_por_distancia_no_llama_al_llm(monkeypatch):
    """Gate determinístico: distancia peor que el umbral → refusal instantáneo,
    SIN invocar el LLM (igual que el camino bloqueante)."""
    lejano = rag.RetrievedChunk(text="x", source="a.pdf", page=1, distance=0.99)
    monkeypatch.setattr(retrieval, "retrieve", lambda q, **k: [lejano])

    def no_debe_llamarse(*a, **k):
        raise AssertionError("el LLM no debe invocarse si el gate abstiene")

    monkeypatch.setattr(generation, "generate_answer_stream", no_debe_llamarse)
    out = rag.StreamedAnswer()
    texto = "".join(rag.answer_question_stream("trampa fuera de los docs", out=out))
    assert texto == rag.REFUSAL_PHRASE
    assert out.sources == []


def test_answer_question_usa_cache(monkeypatch):
    """La 2da consulta idéntica (mismo tenant) viene del cache, sin recomputar."""
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    calls = {"n": 0}

    def fake(question, top_k, max_distance, tenant, history, source=None, materia=None, excluir_derogadas=False):
        calls["n"] += 1
        return rag.Answer(text="respuesta citada", sources=[])

    monkeypatch.setattr(rag, "_answer_question_uncached", fake)
    a1 = rag.answer_question("¿misma pregunta?")
    a2 = rag.answer_question("¿misma pregunta?")
    assert a1.text == a2.text == "respuesta citada"
    assert calls["n"] == 1  # la 2da NO recomputó (cache hit)

    # Otro tenant NO comparte el cache → recomputa.
    rag.answer_question("¿misma pregunta?", tenant="otro")
    assert calls["n"] == 2


def test_answer_question_no_cachea_abstencion(monkeypatch):
    """Una abstención NO se cachea: al re-consultar lo mismo RECOMPUTA (no sirve la
    abstención vieja que se pegaría por todo el TTL). Una respuesta real SÍ se cachea."""
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    calls = {"n": 0}
    modo = {"refusal": True}
    q = "¿tema del guard anti-cache-abstencion?"  # única → sin colisión con otros tests

    def fake(question, top_k, max_distance, tenant, history, source=None, materia=None, excluir_derogadas=False):
        calls["n"] += 1
        return rag.Answer(text=rag.REFUSAL_PHRASE if modo["refusal"] else "respuesta citada", sources=[])

    monkeypatch.setattr(rag, "_answer_question_uncached", fake)
    rag.answer_question(q); rag.answer_question(q)   # abstiene 2 veces → recomputa AMBAS
    assert calls["n"] == 2                            # la abstención NO se cacheó
    modo["refusal"] = False
    rag.answer_question(q)                            # ahora responde bien (3) y cachea
    rag.answer_question(q)                            # hit: NO recomputa
    assert calls["n"] == 3


def test_summarize_no_cachea_abstencion(monkeypatch):
    """Espejo para summarize: la abstención del resumen no se pega en cache."""
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    chunk = rag.RetrievedChunk(text="texto", source="a.pdf", page=1, distance=0.1)
    monkeypatch.setattr(retrieval, "retrieve", lambda q, **k: [chunk])
    monkeypatch.setattr(retrieval, "get_store", lambda: type("S", (), {"count": lambda s: 1})())
    monkeypatch.setattr(retrieval, "hybrid_rerank", lambda *a, **k: [chunk])
    calls = {"n": 0}
    modo = {"refusal": True}

    def fake_gen(*a, **k):
        calls["n"] += 1
        return rag.REFUSAL_PHRASE if modo["refusal"] else "Resumen (Fuente: a.pdf, pág. 1)."

    monkeypatch.setattr(generation, "generate_answer", fake_gen)
    t = "tema-resumen-guard"
    rag.summarize(t); rag.summarize(t)               # abstiene 2 veces → recomputa AMBAS
    assert calls["n"] == 2
    modo["refusal"] = False
    rag.summarize(t); rag.summarize(t)               # responde (3) y cachea → 2do es hit
    assert calls["n"] == 3


def test_answer_question_acota_por_source(monkeypatch):
    """Con `source`, la consulta se acota a ese documento (retrieve recibe source y
    el contexto NO pasa por la fusión híbrida del corpus completo)."""
    monkeypatch.setenv("RAG_CACHE", "1")
    cache.reset_stats()
    chunk = rag.RetrievedChunk(text="texto", source="constitucion_cordoba.pdf", page=1, distance=0.1)
    cap = {}

    def fake_retrieve(qq, top_k=4, tenant=None, source=None):
        cap["source"] = source
        return [chunk]

    monkeypatch.setattr(retrieval, "retrieve", fake_retrieve)
    monkeypatch.setattr(generation, "generate_answer", lambda *a, **k: "ok (Fuente: constitucion_cordoba.pdf, pág. 1).")
    ans = rag.answer_question("¿gobernador?", source="constitucion_cordoba.pdf")
    assert cap["source"] == "constitucion_cordoba.pdf"
    assert ans.sources and ans.sources[0].source == "constitucion_cordoba.pdf"
    # el scope cachea aparte: misma pregunta sin source NO comparte el hit
    cap["source"] = "SIN_TOCAR"
    rag.answer_question("¿gobernador?")  # sin source → recomputa
    assert cap["source"] is None


def test_chroma_where_multi_clave_usa_and():
    assert vectorstore._chroma_where(None) is None
    assert vectorstore._chroma_where({"tenant": "t"}) == {"tenant": "t"}
    w = vectorstore._chroma_where({"tenant": "t", "source": "x.pdf"})
    assert w == {"$and": [{"tenant": "t"}, {"source": "x.pdf"}]}


def test_delete_document(monkeypatch):
    """delete_document quita el doc del store (delete_source) y del corpus."""
    rec = {}

    class _Store:
        def delete_source(self, source, tenant="default"):
            rec["store"] = (source, tenant)

    monkeypatch.setattr(retrieval, "get_store", lambda: _Store())
    monkeypatch.setattr(corpus, "remove_source", lambda source, tenant=None, **k: rec.update(corpus=(source, tenant)) or 1)
    rag.delete_document("ley.pdf", tenant="t1")
    assert rec["store"] == ("ley.pdf", "t1")
    assert rec["corpus"] == ("ley.pdf", "t1")  # corpus: borra SOLO los chunks de ese tenant


def test_corpus_nivel_default_set_y_legacy(tmp_path, monkeypatch):
    """nivel: default 'otro', set_nivel reasigna, y un chunk legacy sin nivel carga 'otro'."""
    p = tmp_path / "corpus.jsonl"
    monkeypatch.setenv("RAG_CORPUS_STORE", str(p))
    corpus.upsert_source("ley.pdf", [corpus.make_chunk("1", "ley.pdf", 1, "t", nivel="nacional")])
    corpus.upsert_source("ord.pdf", [corpus.make_chunk("2", "ord.pdf", 1, "t")])  # default otro
    assert corpus.niveles() == {"ley.pdf": "nacional", "ord.pdf": "otro"}
    assert corpus.set_nivel("ord.pdf", "municipal") == 1
    assert corpus.niveles()["ord.pdf"] == "municipal"
    # legacy: línea sin 'nivel' → carga con default
    p.write_text(json.dumps({"id": "9", "source": "viejo.pdf", "page": 1, "text": "t",
                             "content_hash": "h", "tenant": "default"}) + "\n", encoding="utf-8")
    assert corpus.load()[0].nivel == "otro"


def test_list_documents_detailed_agrupa_por_nivel(monkeypatch):
    chunks = [
        corpus.make_chunk("1", "ley.pdf", 1, "t", nivel="nacional"),
        corpus.make_chunk("2", "ord.pdf", 1, "t", nivel="municipal"),
        corpus.make_chunk("3", "README.md", 1, "t", nivel="otro"),
    ]
    monkeypatch.setattr(corpus, "load", lambda *a, **k: chunks)
    out = {d["documento"]: d["nivel"] for d in rag.list_documents_detailed()}
    assert out == {"ley.pdf": "nacional", "ord.pdf": "municipal"}  # README excluido


def test_corpus_vigencia_default_y_set(tmp_path, monkeypatch):
    p = tmp_path / "corpus.jsonl"
    monkeypatch.setenv("RAG_CORPUS_STORE", str(p))
    corpus.upsert_source("regl.txt", [corpus.make_chunk("1", "regl.txt", 1, "t")])  # default vigente
    assert corpus.vigencias()["regl.txt"] == "vigente"
    assert corpus.set_vigencia("regl.txt", "derogada") == 1
    assert corpus.vigencias()["regl.txt"] == "derogada"


def test_corpus_materia_default_set_y_legacy(tmp_path, monkeypatch):
    """materia: default 'general', set_materia reasigna, y un chunk legacy carga 'general'."""
    p = tmp_path / "corpus.jsonl"
    monkeypatch.setenv("RAG_CORPUS_STORE", str(p))
    corpus.upsert_source("ley.pdf", [corpus.make_chunk("1", "ley.pdf", 1, "t", materia="laboral")])
    corpus.upsert_source("ord.pdf", [corpus.make_chunk("2", "ord.pdf", 1, "t")])  # default general
    assert corpus.materias() == {"ley.pdf": "laboral", "ord.pdf": "general"}
    assert corpus.set_materia("ord.pdf", "ambiental") == 1
    assert corpus.materias()["ord.pdf"] == "ambiental"
    # legacy: línea sin 'materia' → carga con default
    p.write_text(json.dumps({"id": "9", "source": "viejo.pdf", "page": 1, "text": "t",
                             "content_hash": "h", "tenant": "default"}) + "\n", encoding="utf-8")
    assert corpus.load()[0].materia == "general"


def test_list_documents_detailed_incluye_materia(monkeypatch):
    chunks = [
        corpus.make_chunk("1", "ley.pdf", 1, "t", nivel="nacional", materia="laboral"),
        corpus.make_chunk("2", "ord.pdf", 1, "t", materia="ambiental"),
    ]
    monkeypatch.setattr(corpus, "load", lambda *a, **k: chunks)
    out = {d["documento"]: d["materia"] for d in rag.list_documents_detailed()}
    assert out == {"ley.pdf": "laboral", "ord.pdf": "ambiental"}
    assert rag.document_materias() == {"ley.pdf": "laboral", "ord.pdf": "ambiental"}


def test_retrieve_and_gate_scope_por_materia(monkeypatch):
    """Scope por materia: recupera DENTRO de cada doc de la materia (filtro por source)
    y mergea por distancia. No depende de un pool global (que copan los corpus grandes)."""
    from retrieval import RetrievedChunk
    pool = [
        RetrievedChunk(text="laboral", source="ley_trabajo.pdf", page=1, distance=0.2),
        RetrievedChunk(text="ambiental", source="ley_ambiente.pdf", page=1, distance=0.1),
        RetrievedChunk(text="laboral2", source="ley_trabajo.pdf", page=2, distance=0.3),
    ]

    def fake_retrieve(q, top_k=8, tenant=None, source=None):
        return [c for c in pool if source is None or c.source == source]

    monkeypatch.setattr(rag.retrieval, "retrieve", fake_retrieve)
    monkeypatch.setattr(rag, "document_materias",
                        lambda tenant=None: {"ley_trabajo.pdf": "laboral", "ley_ambiente.pdf": "ambiental"})
    gate = rag._retrieve_and_gate("q", top_k=4, max_distance=0.9, tenant="default", history=None, materia="laboral")
    assert gate.reason == "ok"
    assert {c.source for c in gate.chunks} == {"ley_trabajo.pdf"}  # solo la materia laboral
    assert gate.chunks[0].distance == 0.2  # ordenado por distancia


def test_gate_anota_vigencia_y_excluye_derogadas(monkeypatch):
    """Feature 1+2: el gate anota la vigencia de cada chunk; con excluir_derogadas
    descarta las derogadas antes de generar (y abstiene si solo había derogadas)."""
    from retrieval import RetrievedChunk
    pool = [
        RetrievedChunk(text="vieja", source="derogada.pdf", page=1, distance=0.1),
        RetrievedChunk(text="nueva", source="vigente.pdf", page=1, distance=0.2),
    ]
    monkeypatch.setattr(rag.retrieval, "retrieve", lambda q, top_k=8, tenant=None, source=None: list(pool))
    monkeypatch.setattr(rag, "document_vigencias",
                        lambda tenant=None: {"derogada.pdf": "derogada", "vigente.pdf": "vigente"})
    # source fuerza el path acotado (sin store híbrido real).
    g_all = rag._retrieve_and_gate("q", top_k=4, max_distance=0.9, tenant="t", history=None, source="x")
    assert {c.source for c in g_all.chunks} == {"derogada.pdf", "vigente.pdf"}
    vig = {c.source: c.vigencia for c in g_all.chunks}
    assert vig["derogada.pdf"] == "derogada" and vig["vigente.pdf"] == "vigente"  # anotadas
    g_filt = rag._retrieve_and_gate("q", top_k=4, max_distance=0.9, tenant="t", history=None,
                                    source="x", excluir_derogadas=True)
    assert {c.source for c in g_filt.chunks} == {"vigente.pdf"}  # derogada excluida


def test_gate_abstiene_si_todo_derogado_y_se_excluye(monkeypatch):
    from retrieval import RetrievedChunk
    pool = [RetrievedChunk(text="x", source="derogada.pdf", page=1, distance=0.1)]
    monkeypatch.setattr(rag.retrieval, "retrieve", lambda q, top_k=8, tenant=None, source=None: list(pool))
    monkeypatch.setattr(rag, "document_vigencias", lambda tenant=None: {"derogada.pdf": "derogada"})
    g = rag._retrieve_and_gate("q", top_k=4, max_distance=0.9, tenant="t", history=None,
                               source="x", excluir_derogadas=True)
    assert g.reason == "abstencion" and g.chunks is None  # nada vigente que responda


def test_vigencia_warning_deterministico():
    from retrieval import RetrievedChunk
    def v(vig):
        return [RetrievedChunk(text="t", source="x", page=1, distance=0.1, vigencia=vig)]
    assert rag._vigencia_warning(v("vigente")) == ""          # nada que avisar
    assert "DEROGADA" in rag._vigencia_warning(v("derogada"))
    assert "MODIFICADA" in rag._vigencia_warning(v("modificada"))
    mix = [RetrievedChunk(text="t", source="a", page=1, distance=0.1, vigencia="derogada"),
           RetrievedChunk(text="t", source="b", page=1, distance=0.1, vigencia="modificada")]
    assert "DEROGADA y MODIFICADA" in rag._vigencia_warning(mix)


def test_respuesta_antepone_aviso_determinista_si_cita_derogada(monkeypatch):
    """No dependemos del LLM: si las fuentes están derogadas, el backend antepone el
    aviso al texto de la respuesta (lo que el modelo 1.5B no cumplía de forma confiable)."""
    from retrieval import RetrievedChunk
    chunk = RetrievedChunk(text="art", source="vieja.pdf", page=1, distance=0.1, vigencia="derogada")
    gate = rag._Gate(chunks=[chunk], best_distance=0.1, reason="ok", text=None)
    monkeypatch.setattr(rag, "_retrieve_and_gate", lambda *a, **k: gate)
    monkeypatch.setattr(rag.generation, "generate_answer", lambda q, chunks: "El patacón es la moneda.")
    ans = rag._answer_question_uncached("q", tenant="t")
    assert ans.text.startswith("⚠️") and "DEROGADA" in ans.text
    assert "El patacón es la moneda." in ans.text  # el texto del LLM se conserva


def test_build_prompt_marca_norma_no_vigente():
    import generation
    from retrieval import RetrievedChunk
    chunks = [RetrievedChunk(text="art", source="x.pdf", page=1, distance=0.1, vigencia="derogada")]
    p = generation.build_prompt("q", chunks)
    assert "[NORMA DEROGADA]" in p  # el LLM ve el marcador (regla 4 bis)


def test_scope_key_separa_excluir_derogadas():
    # Una consulta normal y una "solo vigente" NO deben compartir entrada de cache.
    assert rag._scope_key("q", None, None, False) != rag._scope_key("q", None, None, True)


def test_list_documents_excluye_readme(monkeypatch):
    chunks = [_chunk("README.md", 1, "proyecto"), _chunk("ley.pdf", 1, "norma")]
    monkeypatch.setattr(corpus, "load", lambda *a, **k: chunks)
    assert rag.list_documents() == ["ley.pdf"]  # README fuera


def test_list_documents(monkeypatch):
    chunks = [_chunk("a.pdf", 1, "x"), _chunk("a.pdf", 2, "y"), _chunk("b.pdf", 1, "z")]
    monkeypatch.setattr(corpus, "load", lambda *a, **k: chunks)
    assert rag.list_documents() == ["a.pdf", "b.pdf"]


# --- lexical_search (fallback Chroma) y clear --------------------------------


class FakeCollection:
    def __init__(self):
        self.deleted = None
        self._docs = {
            "1": ("La ley protege los datos personales sensibles.", {"source": "ley.pdf", "page": 1}),
            "2": ("El procedimiento administrativo general.", {"source": "ley.pdf", "page": 2}),
            "3": ("Datos, datos y más datos en este fragmento.", {"source": "x.pdf", "page": 5}),
        }

    def get(self, include=None):
        ids = list(self._docs)
        if include == []:
            return {"ids": ids}
        return {
            "ids": ids,
            "documents": [self._docs[i][0] for i in ids],
            "metadatas": [self._docs[i][1] for i in ids],
        }

    def delete(self, ids):
        self.deleted = ids
        for i in ids:
            self._docs.pop(i, None)


def test_lexical_search_fallback_rankea_por_frecuencia():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    hits = store.lexical_search("datos", top_k=10)
    assert hits, "debe encontrar menciones de 'datos'"
    # El fragmento con más ocurrencias ('datos' x3) va primero.
    assert hits[0].metadata["source"] == "x.pdf"
    assert all(h.distance > 0 for h in hits)


def test_lexical_search_filtra_por_termino_corto():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    assert store.lexical_search("de", top_k=10) == []  # términos <=2 chars se ignoran


# --- operadores booleanos (+obligatorio, -excluir, prefijo*) ------------------


def test_parse_search_query_reconoce_modificadores():
    terms = vectorstore.parse_search_query("+datos -sensibles banc*")
    by_text = {t.text: t for t in terms}
    assert by_text["datos"].required and not by_text["datos"].excluded
    assert by_text["sensibles"].excluded and not by_text["sensibles"].required
    assert by_text["banc"].prefix and not by_text["banc"].required and not by_text["banc"].excluded


def test_lexical_search_operador_requerido_exige_ambos_terminos():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    # doc "1" tiene datos Y sensibles; doc "3" tiene datos pero NO sensibles.
    hits = store.lexical_search("+datos +sensibles", top_k=10)
    assert {h.metadata["source"] for h in hits} == {"ley.pdf"}


def test_lexical_search_operador_excluir_descarta_coincidencias():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    # doc "1" (ley.pdf) tiene "sensibles"; doc "3" (x.pdf) no lo tiene.
    hits = store.lexical_search("datos -sensibles", top_k=10)
    assert {h.metadata["source"] for h in hits} == {"x.pdf"}


def test_lexical_search_prefijo_se_comporta_como_substring():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    # "dat*" sin la estrella matchea igual que "datos" (substring ya es prefijo).
    con_estrella = {h.metadata["source"] for h in store.lexical_search("dat*", top_k=10)}
    sin_estrella = {h.metadata["source"] for h in store.lexical_search("datos", top_k=10)}
    assert con_estrella == sin_estrella == {"ley.pdf", "x.pdf"}


def test_lexical_search_solo_exclusion_sin_positivo_devuelve_vacio():
    store = vectorstore.ChromaVectorStore(FakeCollection())
    assert store.lexical_search("-datos", top_k=10) == []


# --- sinónimos (sigla ↔ nombre completo, sinonimos.yaml) ----------------------


class FakeCollectionSiglas:
    """Un doc sólo con la sigla, otro sólo con el nombre completo — separados a
    propósito para que un match cruzado sólo sea posible vía sinónimos."""

    def __init__(self):
        self._docs = {
            "1": ("La AAIP dictó una resolución sobre sanciones.", {"source": "sigla.pdf"}),
            "2": ("La Agencia de Acceso a la Información Pública informó plazos.",
                  {"source": "nombre.pdf"}),
            "3": ("Un documento sin relación con ninguno de los dos.", {"source": "otro.pdf"}),
        }

    def get(self, include=None):
        ids = list(self._docs)
        if include == []:
            return {"ids": ids}
        return {
            "ids": ids,
            "documents": [self._docs[i][0] for i in ids],
            "metadatas": [self._docs[i][1] for i in ids],
        }


@pytest.fixture
def synonym_group(monkeypatch):
    """Aísla un grupo de sinónimos de prueba, sin depender del sinonimos.yaml real."""
    group = frozenset({"aaip", "agencia de acceso a la información pública"})
    monkeypatch.setattr(vectorstore, "_SYNONYM_GROUPS", [group])
    monkeypatch.setattr(vectorstore, "_SYNONYM_INDEX", {"aaip": group})
    return group


def test_searchterm_variants_expande_sigla_conocida(synonym_group):
    term = vectorstore.SearchTerm(text="aaip")
    assert term.variants == synonym_group


def test_searchterm_variants_sin_sinonimo_es_solo_si_mismo():
    term = vectorstore.SearchTerm(text="banco")
    assert term.variants == frozenset({"banco"})


def test_parse_search_query_expande_frase_completa_a_sigla(synonym_group):
    terms = vectorstore.parse_search_query("agencia de acceso a la información pública")
    texts = {t.text for t in terms}
    assert "aaip" in texts  # boost inverso: nombre completo → sigla


def test_lexical_search_sigla_encuentra_doc_con_solo_nombre_completo(synonym_group):
    store = vectorstore.ChromaVectorStore(FakeCollectionSiglas())
    hits = store.lexical_search("aaip", top_k=10)
    fuentes = {h.metadata["source"] for h in hits}
    assert fuentes == {"sigla.pdf", "nombre.pdf"}  # ambos, no sólo el literal


def test_lexical_search_nombre_completo_encuentra_doc_con_solo_sigla(synonym_group):
    store = vectorstore.ChromaVectorStore(FakeCollectionSiglas())
    hits = store.lexical_search("agencia de acceso a la información pública", top_k=10)
    fuentes = {h.metadata["source"] for h in hits}
    assert "sigla.pdf" in fuentes  # el boost inverso trae el doc que sólo tiene "AAIP"


def test_lexical_search_requerido_con_sinonimo_ok_con_cualquier_variante(synonym_group):
    store = vectorstore.ChromaVectorStore(FakeCollectionSiglas())
    # +aaip obligatorio: lo satisface "aaip" O el nombre completo (OR interno).
    hits = store.lexical_search("+aaip", top_k=10)
    fuentes = {h.metadata["source"] for h in hits}
    assert fuentes == {"sigla.pdf", "nombre.pdf"}


def test_clear_borra_todos_los_ids():
    fc = FakeCollection()
    store = vectorstore.ChromaVectorStore(fc)
    store.clear()
    assert set(fc.deleted) == {"1", "2", "3"}
    assert store.ids() == []  # tras clear, la colección queda vacía


# --- audit.stats (dashboard) -------------------------------------------------


def test_audit_stats_agrega(tmp_path, monkeypatch):
    path = tmp_path / "audit.log"
    monkeypatch.setenv("RAG_AUDIT_LOG", str(path))
    rows = [
        {"ts": "2026-06-20T10:00:00", "usuario": "u1", "rol": "consultor", "tenant": "t",
         "consulta": "pregunta", "abstuvo": False, "fuentes": [{"documento": "a.pdf", "pagina": 1}]},
        {"ts": "2026-06-20T11:00:00", "usuario": "u1", "rol": "consultor", "tenant": "t",
         "consulta": "[búsqueda] x", "abstuvo": False, "fuentes": [{"documento": "a.pdf", "pagina": 2}]},
        {"ts": "2026-06-21T09:00:00", "usuario": "admin", "rol": "admin", "tenant": "t",
         "consulta": "trampa", "abstuvo": True, "fuentes": []},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    s = audit.stats()
    assert s["total"] == 3
    assert s["consultas"] == 2 and s["busquedas"] == 1
    assert s["abstenciones"] == 1 and s["tasa_abstencion"] == pytest.approx(33.3, abs=0.1)
    assert dict(s["por_rol"])["consultor"] == 2
    assert dict(s["por_dia"])["2026-06-20"] == 2
    assert dict(s["top_documentos"])["a.pdf"] == 2


def test_audit_hash_chain_ok_y_detecta_tamper(tmp_path, monkeypatch):
    """La cadena de hashes valida entradas íntegras y detecta una alteración."""
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "audit.log"))
    audit._reset_chain_cache()
    for i in range(3):
        audit.write_audit(audit.make_entry(
            usuario=f"u{i}", rol="consultor", consulta=f"q{i}", abstuvo=False, sources=[]))
    v = audit.verify_chain()
    assert v["ok"] is True and v["total"] == 3 and v["rota_en"] is None

    # Alterar una entrada pasada (sin recalcular su hash) rompe la cadena.
    p = tmp_path / "audit.log"
    lines = p.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[1])
    rec["consulta"] = "ALTERADO POR UN ATACANTE"
    lines[1] = json.dumps(rec, ensure_ascii=False)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    v2 = audit.verify_chain()
    assert v2["ok"] is False
    assert v2["rota_en"] == 2  # la 2ª línea (1-indexed) es la alterada


def test_audit_verify_tolera_entradas_legacy(tmp_path, monkeypatch):
    """Escenario de prod: el log ya tiene entradas viejas (sin hash) y se le
    agregan nuevas encadenadas. La verificación no debe romper por las legacy."""
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "audit.log"))
    audit._reset_chain_cache()
    p = tmp_path / "audit.log"
    p.write_text(
        json.dumps({"ts": "2026-01-01T00:00:00", "usuario": "u", "rol": "consultor",
                    "tenant": "t", "consulta": "vieja", "abstuvo": False, "fuentes": []}) + "\n",
        encoding="utf-8",
    )
    audit.write_audit(audit.make_entry(
        usuario="u2", rol="consultor", consulta="nueva", abstuvo=False, sources=[]))
    v = audit.verify_chain()
    assert v["ok"] is True
    assert v["legacy"] == 1 and v["total"] == 2


def test_audit_stats_vacio(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AUDIT_LOG", str(tmp_path / "noexiste.log"))
    s = audit.stats()
    assert s["total"] == 0 and s["por_rol"] == []


# --- Multi-formato (extractores) ---------------------------------------------


def test_extract_txt(tmp_path):
    f = tmp_path / "n.txt"
    f.write_text("Artículo 1.- Norma en texto plano.", encoding="utf-8")
    pages = ingest.extract_any(str(f))
    assert pages and "texto plano" in pages[0][1]


def test_extract_html_descarta_script(tmp_path):
    f = tmp_path / "n.html"
    f.write_text(
        "<html><body><p>Contenido válido.</p><script>malo()</script></body></html>",
        encoding="utf-8",
    )
    pages = ingest.extract_any(str(f))
    assert pages and "Contenido válido." in pages[0][1]
    assert "malo" not in pages[0][1]


def test_extract_docx(tmp_path):
    docx = pytest.importorskip("docx")
    f = tmp_path / "n.docx"
    d = docx.Document()
    d.add_paragraph("Resolución sobre presupuesto.")
    d.save(str(f))
    pages = ingest.extract_any(str(f))
    assert pages and "presupuesto" in pages[0][1]


def test_extract_xlsx_una_pagina_por_hoja(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    f = tmp_path / "n.xlsx"
    wb = openpyxl.Workbook()
    wb.active.append(["Partida", "Monto"])
    wb.active.append(["Salud", 1000])
    wb.save(str(f))
    pages = ingest.extract_any(str(f))
    assert pages and "Partida" in pages[0][1] and "Salud" in pages[0][1]


def test_extract_any_formato_desconocido(tmp_path):
    f = tmp_path / "n.xyz"
    f.write_text("algo", encoding="utf-8")
    assert ingest.extract_any(str(f)) == []
