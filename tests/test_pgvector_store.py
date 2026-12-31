"""Adapter pgvector contra un Postgres REAL.

Se saltean sin `RAG_TEST_PG_DSN`. Cada test usa un esquema propio y lo borra al
terminar: nunca toca la tabla `chunks` de un índice existente.
"""
import os
import uuid

import pytest

import vectorstore

DSN = os.environ.get("RAG_TEST_PG_DSN", "").strip()
pytestmark = pytest.mark.skipif(not DSN, reason="falta RAG_TEST_PG_DSN")


@pytest.fixture
def store():
    import psycopg
    from psycopg.conninfo import make_conninfo

    import pgvector_store

    schema = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield pgvector_store.PgVectorStore(
            dsn=make_conninfo(DSN, options=f"-csearch_path={schema},public"), dim=3
        )
    finally:
        with psycopg.connect(DSN, autocommit=True) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def _load(store, rows):
    """rows: (id, texto, source, tenant, embedding)"""
    store.upsert(
        [r[0] for r in rows],
        [r[1] for r in rows],
        [r[4] for r in rows],
        [{"source": r[2], "page": 1, "tenant": r[3]} for r in rows],
    )


def _sources(hits):
    return {h.metadata["source"] for h in hits}


LEY = [
    ("1", "La ley protege los datos personales sensibles.", "ley.pdf", "default", [1, 0, 0]),
    ("2", "El procedimiento administrativo general.", "ley.pdf", "default", [0, 1, 0]),
    ("3", "Datos, datos y más datos en este fragmento.", "x.pdf", "default", [0, 0, 1]),
]


def test_query_mapea_a_queryhit_y_ordena_por_distancia(store):
    _load(store, LEY)
    hits = store.query([1, 0, 0], top_k=2)
    assert len(hits) == 2
    assert hits[0].document.startswith("La ley") and hits[0].distance == pytest.approx(0)
    assert hits[0].metadata == {"source": "ley.pdf", "page": 1, "tenant": "default"}
    assert hits[1].distance > hits[0].distance


def test_ids_count_all_records_y_upsert_idempotente(store):
    _load(store, LEY)
    _load(store, LEY)
    assert store.count() == 3
    assert set(store.ids()) == {"1", "2", "3"}
    ids, docs, metas = store.all_records()
    assert len(ids) == len(docs) == len(metas) == 3


def test_ninguna_busqueda_devuelve_documentos_de_otro_tenant(store):
    _load(store, LEY + [("4", "Datos sensibles del organismo B.", "privado_b.pdf", "orgB", [1, 0, 0])])
    where = {"tenant": ["default", "orgA"]}
    assert "privado_b.pdf" not in _sources(store.query([1, 0, 0], top_k=10, where=where))
    assert "privado_b.pdf" not in _sources(store.lexical_search("datos", where=where))
    assert "privado_b.pdf" not in _sources(store.hybrid_query([1, 0, 0], "datos", 10, where=where))
    assert "privado_b.pdf" in _sources(store.lexical_search("datos", where={"tenant": "orgB"}))


def test_busquedas_acotadas_por_source(store):
    _load(store, LEY)
    where = {"tenant": "default", "source": "ley.pdf"}
    assert _sources(store.lexical_search("datos", where=where)) == {"ley.pdf"}
    assert _sources(store.query([0, 0, 1], top_k=10, where=where)) == {"ley.pdf"}


def test_lexical_rankea_por_relevancia_e_ignora_terminos_cortos(store):
    _load(store, LEY)
    hits = store.lexical_search("datos")
    assert hits[0].metadata["source"] == "x.pdf"
    assert all(h.distance > 0 for h in hits)
    assert store.lexical_search("de") == []


def test_lexical_operadores(store):
    _load(store, LEY)
    assert _sources(store.lexical_search("+datos +sensibles")) == {"ley.pdf"}
    assert _sources(store.lexical_search("datos -sensibles")) == {"x.pdf"}
    assert _sources(store.lexical_search("dat*")) == {"ley.pdf", "x.pdf"}


def test_lexical_expande_sinonimos_en_las_dos_direcciones(store, monkeypatch):
    group = frozenset({"aaip", "agencia de acceso a la información pública"})
    monkeypatch.setattr(vectorstore, "_SYNONYM_GROUPS", [group])
    monkeypatch.setattr(vectorstore, "_SYNONYM_INDEX", {"aaip": group})
    _load(store, [
        ("1", "La AAIP dictó una resolución sobre sanciones.", "sigla.pdf", "default", [1, 0, 0]),
        ("2", "La Agencia de Acceso a la Información Pública informó plazos.", "nombre.pdf", "default", [0, 1, 0]),
        ("3", "Un documento sin relación con ninguno de los dos.", "otro.pdf", "default", [0, 0, 1]),
    ])
    both = {"sigla.pdf", "nombre.pdf"}
    assert _sources(store.lexical_search("aaip")) == both
    assert _sources(store.lexical_search("+aaip")) == both
    assert "sigla.pdf" in _sources(
        store.lexical_search("agencia de acceso a la información pública")
    )


def test_delete_source_solo_borra_ese_documento_de_ese_tenant(store):
    _load(store, LEY + [("4", "Copia privada.", "ley.pdf", "orgB", [1, 0, 0])])
    store.delete_source("ley.pdf", tenant="default")
    assert set(store.ids()) == {"3", "4"}


def test_clear_vacia_el_indice(store):
    _load(store, LEY)
    store.clear()
    assert store.ids() == []
