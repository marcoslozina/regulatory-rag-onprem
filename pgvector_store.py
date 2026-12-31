"""Adapter pgvector para VectorStore (Fase 2.1 — escala).

Vectorial y full-text en **Postgres + pgvector + full-text (tsvector)**:
vectorial Y léxico en UN motor, transaccional y auditable — elimina el BM25 en RAM
que no escala. Se activa con `RAG_VECTOR_STORE=pgvector` + `RAG_PG_DSN`. Requiere
`psycopg` y la extensión `pgvector` en la base.

Implementa la interfaz `VectorStore`. El
filtro por `tenant` va en el WHERE (aislamiento multi-tenant nativo). La distancia
es coseno (`<=>`, rango [0,2]), la escala con la que se calibró `MAX_DISTANCE`.

⚠️CAL: migrar de backend con el MISMO modelo de embeddings no mueve las distancias.
Migrar los datos = re-ingestar (o importar el corpus + reindex) contra este store.
"""
from __future__ import annotations

import os

from vectorstore import QueryHit, parse_search_query


def _ddl(dim: int) -> str:
    # `dim` es int (no input de usuario) → interpolación segura para el tipo vector.
    return f"""
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS chunks (
        id        text PRIMARY KEY,
        tenant    text NOT NULL DEFAULT 'default',
        source    text,
        page      int,
        doc       text,
        embedding vector({dim})
    );
    CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks (tenant);
    CREATE INDEX IF NOT EXISTS idx_chunks_emb
        ON chunks USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS idx_chunks_fts
        ON chunks USING gin (to_tsvector('spanish', doc));
    """


def _tenant_list(where) -> list[str]:
    """Normaliza `where['tenant']` a una LISTA de tenants para el `= ANY(%s)`.

    Acepta str (un tenant) o lista/tupla/set (varios: base + privado del organismo).
    Es el sustrato del modelo "base general + privados": una consulta de un organismo
    recupera de tenant IN ('default', '<su_org>'). Default 'default' si no se pasa."""
    t = (where or {}).get("tenant", "default")
    return list(t) if isinstance(t, (list, tuple, set)) else [t]


class PgVectorStore:
    """VectorStore sobre Postgres + pgvector. Aislamiento por tenant en el WHERE."""

    def __init__(self, dsn: str | None = None, dim: int = 768):
        import psycopg  # import perezoso: solo si se usa este backend

        self._psycopg = psycopg
        self.dsn = dsn or os.environ.get("RAG_PG_DSN", "").strip()
        if not self.dsn:
            raise RuntimeError(
                "Falta RAG_PG_DSN: el índice vive en Postgres + pgvector (ver README)."
            )
        self.dim = dim
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute(_ddl(dim))
            conn.commit()

    def count(self) -> int:
        with self._psycopg.connect(self.dsn) as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def ids(self) -> list[str]:
        with self._psycopg.connect(self.dsn) as conn:
            return [r[0] for r in conn.execute("SELECT id FROM chunks").fetchall()]

    def query(self, embedding, top_k, where=None):
        w = where or {}
        tenants = _tenant_list(w)  # base + privado del organismo (o uno solo)
        source = w.get("source")  # opcional: acota la consulta a un documento
        vec = "[" + ",".join(str(x) for x in embedding) + "]"
        sql = ("SELECT doc, source, page, tenant, embedding <=> %s::vector AS dist "
               "FROM chunks WHERE tenant = ANY(%s)")
        params = [vec, tenants]
        if source:
            sql += " AND source = %s"
            params.append(source)
        sql += " ORDER BY dist ASC LIMIT %s"
        params.append(top_k)
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            QueryHit(
                document=doc,
                metadata={"source": source, "page": page, "tenant": tnt},
                distance=float(dist),
            )
            for doc, source, page, tnt, dist in rows
        ]

    def hybrid_query(self, embedding, query_text, top_k, where=None):
        """Híbrido NATIVO (vector + full-text) en un solo motor — reemplaza BM25-RAM.

        Fusiona por Reciprocal Rank Fusion dentro de Postgres. Sólo de los tenants
        del scope (base + privado del organismo).
        """
        tenants = _tenant_list(where)
        vec = "[" + ",".join(str(x) for x in embedding) + "]"
        sql = """
        WITH v AS (
            SELECT id, doc, source, page, tenant,
                   row_number() OVER (ORDER BY embedding <=> %(vec)s::vector) AS r
            FROM chunks WHERE tenant = ANY(%(t)s) ORDER BY embedding <=> %(vec)s::vector LIMIT 50
        ),
        l AS (
            SELECT id, doc, source, page, tenant,
                   row_number() OVER (
                       ORDER BY ts_rank(to_tsvector('spanish', doc),
                                        plainto_tsquery('spanish', %(q)s)) DESC) AS r
            FROM chunks
            WHERE tenant = ANY(%(t)s)
              AND to_tsvector('spanish', doc) @@ plainto_tsquery('spanish', %(q)s)
            LIMIT 50
        )
        SELECT doc, source, page, tenant,
               sum(1.0/(60+r)) AS score
        FROM (SELECT * FROM v UNION ALL SELECT * FROM l) u
        GROUP BY doc, source, page, tenant
        ORDER BY score DESC LIMIT %(k)s
        """
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute(
                sql, {"vec": vec, "t": tenants, "q": query_text, "k": top_k}
            ).fetchall()
        return [
            QueryHit(document=doc, metadata={"source": s, "page": p, "tenant": t}, distance=float("nan"))
            for doc, s, p, t, _score in rows
        ]

    def all_records(self):
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute("SELECT id, doc, source, page, tenant FROM chunks").fetchall()
        ids = [r[0] for r in rows]
        docs = [r[1] for r in rows]
        metas = [{"source": r[2], "page": r[3], "tenant": r[4]} for r in rows]
        return ids, docs, metas

    def clear(self) -> None:
        # Vacía la tabla (para --reset). DELETE en vez de TRUNCATE: no requiere
        # locks elevados y respeta la transacción.
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute("DELETE FROM chunks")
            conn.commit()

    def delete_source(self, source: str, tenant: str = "default") -> None:
        # Borra todos los chunks de un documento (source) del tenant dado.
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute(
                "DELETE FROM chunks WHERE source=%s AND tenant=%s", (source, tenant)
            )
            conn.commit()

    def lexical_search(self, query_text, top_k=200, where=None):
        """Búsqueda EXHAUSTIVA léxica (full-text nativo). Devuelve TODAS las menciones
        del tenant ordenadas por relevancia (ts_rank). `distance` = score (mayor=mejor).
        Sin LLM ni gate: es listado de ocurrencias, no respuesta generada.

        Operadores tipo SAIJ (`parse_search_query`): `+término` obligatorio (AND),
        `-término` excluido (NOT), `término*` prefijo (`to_tsquery ... :*` en vez de
        `plainto_tsquery`, que no soporta prefijo). Los términos SIN modificador
        mantienen la semántica OR previa entre sí (no exigen todos juntos); si además
        hay obligatorios, el resultado exige TODOS los obligatorios Y AL MENOS UNO de
        los opcionales. Cada palabra va parametrizada (seguro ante inyección).

        Sinónimos (sigla ↔ nombre completo, `SearchTerm.variants` / sinonimos.yaml):
        cada término se expande a un OR interno entre sus variantes ANTES de entrar
        en el AND/OR/NOT de arriba — un `+aaip` obligatorio lo satisface "aaip" O el
        nombre completo de la Agencia, no exige ambos. El prefijo `*` (to_tsquery
        `:*`) sólo se aplica a la variante EXACTA tipeada por el usuario: las demás
        variantes son frases multi-palabra (nombres completos) y van por
        `plainto_tsquery`, que no acepta el sufijo `:*` sobre más de un lexema.
        """
        tenants = _tenant_list(where)
        parsed = parse_search_query(query_text)
        required = [t for t in parsed if t.required]
        excluded = [t for t in parsed if t.excluded]
        optional = [t for t in parsed if not t.required and not t.excluded]
        if not required and not optional:
            return []  # sólo exclusiones: no hay nada positivo que matchear

        params: dict = {"t": tenants, "k": top_k}
        counter = 0

        def _tsquery_expr(term) -> str:
            nonlocal counter
            variant_exprs = []
            for variant in sorted(term.variants):
                name = f"term{counter}"
                counter += 1
                params[name] = variant
                if term.prefix and variant == term.text:
                    # to_tsquery no tolera espacios/errores del input libre; como
                    # `term.text` viene de `\w+` (un solo token), es seguro
                    # concatenar ':*'. Las variantes-frase NO llevan prefijo.
                    variant_exprs.append(f"to_tsquery('spanish', %({name})s || ':*')")
                else:
                    variant_exprs.append(f"plainto_tsquery('spanish', %({name})s)")
            if len(variant_exprs) == 1:
                return variant_exprs[0]
            return "(" + " || ".join(variant_exprs) + ")"

        req_exprs = [_tsquery_expr(t) for t in required]
        opt_exprs = [_tsquery_expr(t) for t in optional]
        exc_exprs = [_tsquery_expr(t) for t in excluded]

        positive_clauses = []
        if req_exprs:
            positive_clauses.append(" && ".join(req_exprs))
        if opt_exprs:
            positive_clauses.append("(" + " || ".join(opt_exprs) + ")")
        positive_sql = " && ".join(positive_clauses)

        exclusion_clause = ""
        if exc_exprs:
            exclusion_clause = (
                "AND NOT (to_tsvector('spanish', doc) @@ (" + " || ".join(exc_exprs) + "))"
            )

        # `source` (opcional): acota el léxico a UN documento (entity-boost definicional).
        # Sin este filtro, un término genérico traería menciones de OTROS regímenes.
        source = (where or {}).get("source")
        source_clause = ""
        if source is not None:
            params["src"] = source
            source_clause = "AND source = %(src)s"
        sql = f"""
        SELECT doc, source, page, tenant,
               ts_rank(to_tsvector('spanish', doc), ({positive_sql})) AS rank
        FROM chunks
        WHERE tenant = ANY(%(t)s)
          {source_clause}
          AND to_tsvector('spanish', doc) @@ ({positive_sql})
          {exclusion_clause}
        ORDER BY rank DESC LIMIT %(k)s
        """
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            QueryHit(
                document=doc,
                metadata={"source": source, "page": page, "tenant": tnt},
                distance=float(rank),
            )
            for doc, source, page, tnt, rank in rows
        ]

    def upsert(self, ids, documents, embeddings, metadatas) -> None:
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                for i, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
                    vec = "[" + ",".join(str(x) for x in emb) + "]"
                    cur.execute(
                        "INSERT INTO chunks (id, tenant, source, page, doc, embedding) "
                        "VALUES (%s,%s,%s,%s,%s,%s::vector) "
                        "ON CONFLICT (id) DO UPDATE SET "
                        "tenant=EXCLUDED.tenant, source=EXCLUDED.source, "
                        "page=EXCLUDED.page, doc=EXCLUDED.doc, embedding=EXCLUDED.embedding",
                        (i, (meta or {}).get("tenant", "default"),
                         (meta or {}).get("source"), (meta or {}).get("page"), doc, vec),
                    )
            conn.commit()
