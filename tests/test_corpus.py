"""Tests del corpus store model-agnóstico (Fase 2.3).

Herméticos: usan un archivo temporal como store (no tocan el corpus real).
Verifican idempotencia por documento, hash de contenido y export/import portable.
"""
import corpus


def _chunks(source, n, page=1):
    return [corpus.make_chunk(f"{source}-{i}", source, page, f"texto {source} {i}") for i in range(n)]


def test_content_hash_estable_y_sensible():
    assert corpus.content_hash("hola") == corpus.content_hash("hola")
    assert corpus.content_hash("hola") != corpus.content_hash("holA")


def test_save_y_load_roundtrip(tmp_path):
    p = str(tmp_path / "c.jsonl")
    corpus.upsert_source("a.pdf", _chunks("a.pdf", 3), path=p)
    out = corpus.load(p)
    assert len(out) == 3
    assert out[0].source == "a.pdf" and out[0].content_hash


def test_subcategoria_geografica_roundtrip_y_setters(tmp_path):
    p = str(tmp_path / "c.jsonl")
    # Ingesta con provincia+municipio (caso municipal).
    ch = corpus.make_chunk("o-1", "ordenanza.pdf", 1, "texto", nivel="municipal",
                           provincia="misiones", municipio="posadas")
    corpus.upsert_source("ordenanza.pdf", [ch], path=p)
    # Sobrevive al save/load (no se pierde el campo nuevo).
    out = corpus.load(p)[0]
    assert out.provincia == "misiones" and out.municipio == "posadas"
    assert corpus.provincias(p) == {"ordenanza.pdf": "misiones"}
    assert corpus.municipios(p) == {"ordenanza.pdf": "posadas"}
    # Reasignar (recategorizar) toca todos los chunks del doc; "" limpia.
    assert corpus.set_provincia("ordenanza.pdf", "corrientes", path=p) == 1
    assert corpus.set_municipio("ordenanza.pdf", "", path=p) == 1
    assert corpus.provincias(p) == {"ordenanza.pdf": "corrientes"}
    assert corpus.municipios(p) == {"ordenanza.pdf": ""}


def test_set_nivel_limpia_geo_huerfana(tmp_path):
    # Un doc municipal con provincia+municipio recategorizado a nacional NO debe
    # dejar la subcategoría geográfica colgada (invisible pero guardada).
    p = str(tmp_path / "c.jsonl")
    ch = corpus.make_chunk("o-1", "ord.pdf", 1, "t", nivel="municipal",
                           provincia="misiones", municipio="posadas")
    corpus.upsert_source("ord.pdf", [ch], path=p)
    # municipal → provincial: provincia queda, municipio se limpia.
    corpus.set_nivel("ord.pdf", "provincial", path=p)
    assert corpus.provincias(p) == {"ord.pdf": "misiones"}
    assert corpus.municipios(p) == {"ord.pdf": ""}
    # provincial → nacional: se limpia todo.
    corpus.set_nivel("ord.pdf", "nacional", path=p)
    assert corpus.provincias(p) == {"ord.pdf": ""}
    assert corpus.municipios(p) == {"ord.pdf": ""}


def test_mutacion_y_borrado_acotados_a_tenant(tmp_path):
    # Colisión de nombre: 'reg.pdf' existe en la base y en un organismo. Una mutación
    # o borrado del organismo NO debe tocar el doc homónimo de la base.
    p = str(tmp_path / "c.jsonl")
    base = corpus.make_chunk("x-1", "reg.pdf", 1, "t", tenant="default", nivel="nacional")
    org = corpus.make_chunk("y-1", "reg.pdf", 1, "t", tenant="orgA", nivel="municipal")
    corpus._write_all([base, org], p)
    # set_nivel acotado a orgA: solo cambia el del organismo.
    assert corpus.set_nivel("reg.pdf", "provincial", path=p, tenant="orgA") == 1
    by = {c.tenant: c for c in corpus.load(p)}
    assert by["orgA"].nivel == "provincial"
    assert by["default"].nivel == "nacional"  # base intacta
    # remove_source acotado a orgA: solo borra el del organismo.
    assert corpus.remove_source("reg.pdf", tenant="orgA", path=p) == 1
    left = corpus.load(p)
    assert len(left) == 1 and left[0].tenant == "default"


def test_chunk_viejo_sin_geo_toma_default(tmp_path):
    # Retrocompatibilidad: una línea del corpus sin provincia/municipio carga con "".
    p = str(tmp_path / "c.jsonl")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write('{"id":"x-1","source":"x.pdf","page":1,"text":"t","content_hash":"h"}\n')
    out = corpus.load(p)[0]
    assert out.provincia == "" and out.municipio == "" and out.nivel == "otro"


def test_upsert_source_reemplaza_solo_ese_documento(tmp_path):
    p = str(tmp_path / "c.jsonl")
    corpus.upsert_source("a.pdf", _chunks("a.pdf", 3), path=p)
    corpus.upsert_source("b.pdf", _chunks("b.pdf", 2), path=p)
    # Re-ingestar a.pdf con menos chunks: no deben quedar los viejos de a.pdf.
    corpus.upsert_source("a.pdf", _chunks("a.pdf", 1), path=p)
    out = corpus.load(p)
    sources = sorted(c.source for c in out)
    assert sources == ["a.pdf", "b.pdf", "b.pdf"]  # 1 de a + 2 de b


def test_clear(tmp_path):
    p = str(tmp_path / "c.jsonl")
    corpus.upsert_source("a.pdf", _chunks("a.pdf", 2), path=p)
    corpus.clear(p)
    assert corpus.load(p) == []
    assert corpus.count(p) == 0


def test_export_import_roundtrip(tmp_path):
    src = str(tmp_path / "store.jsonl")
    dest = str(tmp_path / "export.jsonl")
    corpus.upsert_source("a.pdf", _chunks("a.pdf", 4), path=src)
    n = corpus.export_to(dest, path=src)
    assert n == 4

    # Importar a un store nuevo reproduce los chunks (portable, sin lock-in).
    nuevo = str(tmp_path / "nuevo.jsonl")
    corpus.import_from(dest, path=nuevo)
    assert corpus.count(nuevo) == 4
    assert corpus.load(nuevo)[0].text == corpus.load(src)[0].text


def test_import_es_idempotente_por_id(tmp_path):
    p = str(tmp_path / "c.jsonl")
    dest = str(tmp_path / "e.jsonl")
    corpus.upsert_source("a.pdf", _chunks("a.pdf", 2), path=p)
    corpus.export_to(dest, path=p)
    corpus.import_from(dest, path=p)  # importar lo mismo no duplica
    assert corpus.count(p) == 2


def test_reconstruct_document_dedup_overlap(tmp_path):
    # Chunks con solapamiento (ventana deslizante): el texto comun no debe duplicarse.
    p = str(tmp_path / "c.jsonl")
    c1 = corpus.make_chunk("d-0", "d.pdf", 1, "El articulo uno dice algo importante aca")
    c2 = corpus.make_chunk("d-1", "d.pdf", 1, "importante aca y despues continua el texto")
    corpus.upsert_source("d.pdf", [c1, c2], path=p)
    out = corpus.reconstruct_document("d.pdf", path=p)
    assert out.count("importante aca") == 1          # el overlap aparece UNA vez
    assert out.startswith("El articulo uno")
    assert out.endswith("continua el texto")


def test_reconstruct_document_filtra_por_tenant(tmp_path):
    p = str(tmp_path / "c.jsonl")
    ch = corpus.make_chunk("d-0", "d.pdf", 1, "contenido privado", tenant="orgA")
    corpus.upsert_source("d.pdf", [ch], path=p)
    assert corpus.reconstruct_document("d.pdf", path=p, allowed_tenants={"orgA"})
    assert corpus.reconstruct_document("d.pdf", path=p, allowed_tenants={"otro"}) == ""


def test_reconstruct_document_inexistente(tmp_path):
    assert corpus.reconstruct_document("no-existe.pdf", path=str(tmp_path / "c.jsonl")) == ""


def test_render_document_pdf_produce_pdf_valido():
    # Genera un PDF real (bytes con cabecera %PDF) a partir del texto reconstruido.
    texto = "LEY N 123\nARTICULO 1.- Primera disposicion con acentos: ñ á é.\nARTICULO 2.- Segunda.\n"
    pdf = corpus.render_document_pdf("ley_123.htm", texto, titulo="Ley 123", fuente="infoleg")
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 800
