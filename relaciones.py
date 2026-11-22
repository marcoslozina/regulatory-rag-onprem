"""Grafo de relaciones normativas (deroga / modifica) — capa Core de la cascada.

Análoga a `corpus.py`: store JSON-lines model-agnóstico (una línea por relación),
portable y diffeable. Detecta desde el TEXTO qué norma deroga/modifica a cuál y deja
la relación en estado `propuesta`. **Regla de oro: el sistema propone, el humano
dispone** — acá NO se aplica vigencia; eso lo hace la cascada bajo confirmación
admin (Fase 3).

Pipeline:
  extraer(texto)  → regex de fórmulas legales (confianza 1.0) + fallback LLM (≤0.7)
  resolver(ref)   → mapea "Ley 1234" al `source` real del MISMO tenant
  upsert/set_estado → persistencia idempotente por `id` estable

Ruta del store por `RAG_RELACIONES_STORE` (default ./relaciones.jsonl). El regex es
la fuente CONFIABLE; el LLM (1.5B acá) es asistencia marcada con baja confianza y
nunca rompe el flujo si devuelve basura.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field

import logging_setup

log = logging_setup.get_logger("relaciones")


# --- Modelo ------------------------------------------------------------------


@dataclass
class Relacion:
    """Una relación entre dos normas detectada desde el texto del documento ORIGEN.

    `id` es un hash estable de (tenant+origen+accion+destino_ref) → re-extraer el
    mismo documento no duplica. `destino_source` queda "" hasta que `resolver` lo
    ata a un `source` real; `articulos` vacío = la norma entera. Default mutables
    vía `field(default_factory)` (NO `[]` directo)."""

    id: str
    tenant: str
    origen_source: str
    accion: str                                   # "deroga" | "modifica" | "reglamenta"
    destino_ref: str                              # "Ley 1234" (texto normalizado)
    destino_source: str = ""                      # resuelto; "" si pendiente
    articulos: list[str] = field(default_factory=list)  # ["5", "5 bis"]; vacío = norma entera
    fragmento: str = ""                           # texto origen de la relación (auditoría)
    confianza: float = 0.0                        # 1.0 regex, ≤0.7 LLM
    metodo: str = "regex"                         # "regex" | "llm"
    estado: str = "propuesta"                     # propuesta | confirmada | rechazada | pendiente_sin_resolver
    fecha: str = ""
    curador: str = ""
    notificada: bool = False                      # alertas.py: True una vez avisada (idempotencia, no re-spamea)


def _rel_id(tenant: str, origen: str, accion: str, destino_ref: str) -> str:
    """Hash estable (sha256) de la identidad de la relación. Misma tupla → mismo id
    → idempotencia del store. Truncado a 16 hex (legible para la API, colisión despreciable)."""
    base = f"{tenant}|{origen}|{accion}|{destino_ref}".encode("utf-8")
    return hashlib.sha256(base).hexdigest()[:16]


# --- Store (patrón corpus.py) ------------------------------------------------


def store_path() -> str:
    return os.environ.get("RAG_RELACIONES_STORE", "relaciones.jsonl")


def load(path: str | None = None) -> list[Relacion]:
    """Lee todas las relaciones del store (lista vacía si el archivo no existe).
    `getattr`-style vía defaults del dataclass: relaciones viejas sin algún campo
    cargan sin romper."""
    path = path or store_path()
    if not os.path.exists(path):
        return []
    out: list[Relacion] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Relacion(**json.loads(line)))
    return out


def _write_all(rels: list[Relacion], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rels:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def upsert(rel: Relacion, path: str | None = None) -> None:
    """Inserta/actualiza una relación idempotente por `id`. Re-extraer el mismo
    documento (misma origen+accion+destino) reemplaza en vez de duplicar.

    Descarta AUTO-REFERENCIAS (destino resuelto == origen): son ruido del extractor
    cuando el documento menciona su propio número (p. ej. la Ley 25.326 dice 'Ley
    25.326' en su texto → 'reglamenta/deroga a sí misma'). Una norma no se deroga/
    modifica/reglamenta a sí misma; nunca es una relación válida. Choke-point único:
    cubre API, CLI y alertas. Las pendientes (destino_source == "") NO se tocan."""
    if rel.destino_source and rel.destino_source == rel.origen_source:
        return
    path = path or store_path()
    kept = [r for r in load(path) if r.id != rel.id]
    kept.append(rel)
    _write_all(kept, path)


def set_estado(rel_id: str, estado: str, path: str | None = None) -> int:
    """Cambia el estado de una relación (propuesta|confirmada|rechazada|pendiente_sin_resolver).
    Reescribe el store. Devuelve cuántas tocó (0 si el id no existe)."""
    path = path or store_path()
    rels = load(path)
    n = 0
    for r in rels:
        if r.id == rel_id:
            r.estado = estado
            n += 1
    if n:
        _write_all(rels, path)
    return n


# --- Extracción (regex + fallback LLM) ---------------------------------------

# Separador tolerante para el número: "N°", "Nº", "Nro", "Nro.", "Núm", o nada.
# Alternativas largas primero para no comerse sólo la "n" de "Nro".
_NUM_SEP = r"(?:nro\.?|n[uú]mero|n[uú]m\.?|n[°ºo]?\.?)?"
# Captura el tipo (grupo) y tolera el plural de la fórmula ("los Decretos", "las Leyes").
_TIPO = r"(ley|decreto|resoluci[oó]n|ordenanza)(?:es|s)?"
# Número de norma COMPLETO: dígitos con separadores internos reales del Boletín Oficial:
# punto de miles ("25.326") o barra de año ("206/17", "1558/2001"). Antes era `\d+`, que
# cortaba en el primer separador ("25.326" → "25") y rompía la resolución. La parte de año
# se descarta al comparar (ver `_num_key`): lo que identifica la norma es el nro base.
_NUMERO = r"\d+(?:[.\/]\d+)*"

# Building blocks de artículos y conector — definidos ANTES de _DEROGA/_MODIFICA porque
# ambos los usan.
# Un artículo suelto: número + ordinal opcional ("8º"/"1°") + sufijo opcional
# (bis/ter/quáter). "6  bis" tolera espacios. El ordinal lo limpia `_norm_articulo`.
_ART = r"\d+[°º]?(?:\s*(?:bis|ter|qu[aá]ter))?"
# Separador de lista de artículos: coma, ';', "y", "e" (con espacios alrededor).
_ART_SEP = r"(?:\s*,\s*|\s*;\s*|\s+y\s+|\s+e\s+)"
# Lista de artículos: "5" | "5, 6 y 7" | "1 e 2" | "5, 6 bis y 7".
_LISTA_ART = _ART + r"(?:" + _ART_SEP + _ART + r")*"
_ART_SEP_RE = re.compile(_ART_SEP, re.IGNORECASE)
# Conector "norma": "de la|los|las", contracción "del", o "al" (para "...al Anexo I del...").
_CONECTOR = r"(?:de\s+l[ao]s?|del|al)"

# deroga: "Deróguese/Deróganse/Derógase [el/los/la/las] ... Ley N° X". Captura OPCIONALMENTE
# una lista de artículos ("Derógase el artículo 25 de la Ley 23.737") → derogación PARCIAL;
# sin esa lista = derogación TOTAL de la norma. `der[oó]g\w*se` cubre las conjugaciones; el
# cuerpo `[^.;:\n]*?` no cruza fin de oración. Grupos: (1) artículos opc, (2) tipo, (3) número.
_DEROGA = re.compile(
    r"der[oó]g\w*se\b"
    r"(?:\s+(?:el|los|la|las)\s+art[íi]culos?\s+(" + _LISTA_ART + r")\s+" + _CONECTOR + r")?"
    r"[^.;:\n]*?"
    r"\b" + _TIPO + r"\b"
    r"\s*" + _NUM_SEP + r"\s*"
    r"(" + _NUMERO + r")",
    re.IGNORECASE,
)

# modifica: "(Modifícase|Sustitúyese|Incorpórase) [+plural -nse] el/los artículo(s) <lista> de la Ley N° Y".
# Verbo en singular (…se) o plural (…nse); <lista> captura UNO o VARIOS artículos (ver _LISTA_ART).
_MODIFICA = re.compile(
    r"((?:modif[ií]ca|sustit[uú]ye|incorp[oó]ra)n?se)\b"
    # "el/los/la/las artículo(s)" o "como artículo" (caso incorporación).
    r"\s+(?:el|los|la|las|como)\s+art[íi]culos?\s+"
    r"(" + _LISTA_ART + r")"
    # Tramo OPCIONAL "del/al Anexo I" (texto ordenado: el artículo vive en un Anexo del decreto).
    r"(?:\s+" + _CONECTOR + r"\s+anexo\s+[\w°º]+)?"
    r"\s+" + _CONECTOR + r"\s+"
    r"\b" + _TIPO + r"\b"
    r"\s*" + _NUM_SEP + r"\s*"
    r"(" + _NUMERO + r")",
    re.IGNORECASE,
)

# reglamenta: "Reglaméntase/Reglaméntanse [el/los artículo(s) X de la] Ley N° Y". A
# diferencia de deroga/modifica, NO cambia la vigencia del destino (reglamentar no
# deroga ni modifica) — la cascada lo trata como informativo. Sirve para contestar
# "¿qué reglamenta a la Ley X?". Grupos: (1) artículos opc, (2) tipo, (3) número.
_REGLAMENTA = re.compile(
    r"(?:"
    # Forma operativa: "Reglaméntase [el/los artículo(s) X de la] ... Ley N° Y".
    r"reglam[eé]nta(?:n)?se"
    r"(?:\s+(?:el|los|la|las)\s+art[íi]culos?\s+(" + _LISTA_ART + r")\s+" + _CONECTOR + r")?"
    r"[^.;:\n]*?"
    r"|"
    # Forma sustantiva: "(Apruébase la) reglamentación de la Ley N° Y" (tighteneada:
    # exige el conector inmediato, para no matchear el preámbulo "una reglamentación que...").
    r"reglamentaci[oó]n\s+" + _CONECTOR + r"\s+"
    r")"
    r"\b" + _TIPO + r"\b"
    r"\s*" + _NUM_SEP + r"\s*"
    r"(" + _NUMERO + r")",
    re.IGNORECASE,
)

# Verbos que disparan el fallback LLM si el regex no matcheó (redacción atípica).
_VERBOS_LLM = ("derog", "modif", "sustit", "incorpór", "incorpor", "reglam")


def _fmt_ref(tipo_word: str, numero: str) -> str:
    """Normaliza el destino_ref a 'Ley 1234' (tipo capitalizado + número)."""
    return f"{tipo_word.strip().capitalize()} {numero}"


def _norm_articulo(raw: str) -> str:
    """Normaliza un artículo: colapsa espacios, baja a minúsculas el sufijo y quita el
    ordinal: '5  BIS' → '5 bis'; '8º' → '8'."""
    s = re.sub(r"\s+", " ", raw.strip()).lower()
    return s.replace("°", "").replace("º", "").strip()


def _split_articulos(raw: str) -> list[str]:
    """Parte la lista capturada en artículos normalizados: '5, 6 bis y 7' →
    ['5', '6 bis', '7']. Separadores: coma, ';', 'y', 'e' (ver _ART_SEP).
    Preserva bis/ter/quáter; descarta vacíos."""
    return [_norm_articulo(p) for p in _ART_SEP_RE.split(raw) if p.strip()]


def extraer(texto: str, origen_source: str, tenant: str) -> list[Relacion]:
    """Extrae relaciones deroga/modifica del `texto` del documento ORIGEN.

    Determinístico primero (regex de fórmulas legales, confianza 1.0); si NO hubo
    match pero el texto trae verbos derogatorios/modificatorios, cae al LLM como
    asistencia (confianza ≤0.7, `metodo=llm`). Toda relación queda `propuesta` y sin
    `destino_source` (lo ata `resolver` después). Dedup por `id` dentro de la corrida."""
    texto = texto or ""
    rels: dict[str, Relacion] = {}

    def _add(accion: str, destino_ref: str, fragmento: str,
             articulos: list[str], confianza: float, metodo: str) -> None:
        rid = _rel_id(tenant, origen_source, accion, destino_ref)
        # El primero gana (regex tiene prioridad sobre re-matches); no pisamos confianza alta.
        if rid not in rels:
            rels[rid] = Relacion(
                id=rid, tenant=tenant, origen_source=origen_source, accion=accion,
                destino_ref=destino_ref, articulos=articulos, fragmento=fragmento,
                confianza=confianza, metodo=metodo, estado="propuesta",
            )

    for m in _DEROGA.finditer(texto):
        arts_raw, tipo_word, numero = m.group(1), m.group(2), m.group(3)
        articulos = _split_articulos(arts_raw) if arts_raw else []  # parcial si hay artículos; total si no
        _add("deroga", _fmt_ref(tipo_word, numero), m.group(0).strip(), articulos, 1.0, "regex")

    for m in _MODIFICA.finditer(texto):
        _verbo, lista, tipo_word, numero = m.group(1), m.group(2), m.group(3), m.group(4)
        _add("modifica", _fmt_ref(tipo_word, numero), m.group(0).strip(),
             _split_articulos(lista), 1.0, "regex")

    for m in _REGLAMENTA.finditer(texto):
        arts_raw, tipo_word, numero = m.group(1), m.group(2), m.group(3)
        articulos = _split_articulos(arts_raw) if arts_raw else []
        _add("reglamenta", _fmt_ref(tipo_word, numero), m.group(0).strip(), articulos, 1.0, "regex")

    if rels:
        return list(rels.values())

    # Sin match regex: ¿hay verbos que justifiquen el fallback LLM?
    bajo = texto.lower()
    if any(v in bajo for v in _VERBOS_LLM):
        # Opt-in regex-only (RAG_RELACIONES_NO_LLM=1): para barridos masivos/baseline donde
        # NO queremos el ruido de baja confianza del modelo chico. Default: LLM como antes.
        if os.environ.get("RAG_RELACIONES_NO_LLM", "").strip().lower() in ("1", "true", "yes"):
            return []
        return _extraer_llm(texto, origen_source, tenant)
    return []


def _extraer_llm(texto: str, origen_source: str, tenant: str) -> list[Relacion]:
    """Fallback LLM para redacción atípica. Pide JSON estricto y parsea DEFENSIVAMENTE:
    cualquier falla (backend caído, JSON inválido, tipos raros) → lista vacía, NUNCA
    rompe. El modelo de este server es chico (1.5B): por eso confianza fija ≤0.7 y el
    regex manda. Import perezoso de `backends`/`ragconfig` para no encarecer el módulo
    ni arriesgar ciclos."""
    try:
        import backends
        from ragconfig import LLM_MODEL, LLM_SEED, LLM_TEMPERATURE
    except Exception as exc:  # noqa: BLE001
        log.warning("fallback LLM no disponible (import): %s", exc)
        return []

    system = (
        "Sos un extractor de relaciones normativas. Devolvés SOLO un array JSON, sin "
        "texto adicional. Cada elemento: {\"accion\": \"deroga\"|\"modifica\"|\"reglamenta\", "
        "\"destino_ref\": \"Ley 1234\", \"articulos\": [\"5\"]}. Si no hay ninguna "
        "relación derogatoria, modificatoria o reglamentaria explícita, devolvé []."
    )
    user = f"Texto:\n{texto[:4000]}"
    try:
        raw = backends.chat(system, user, model=LLM_MODEL,
                            temperature=LLM_TEMPERATURE, seed=LLM_SEED)
    except Exception as exc:  # noqa: BLE001
        log.warning("fallback LLM falló en chat(): %s", exc)
        return []

    data = _parse_json_array(raw)
    out: list[Relacion] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        accion = str(item.get("accion", "")).strip().lower()
        destino_ref = str(item.get("destino_ref", "")).strip()
        if accion not in ("deroga", "modifica", "reglamenta") or not destino_ref:
            continue
        arts_raw = item.get("articulos", [])
        articulos = [str(a).strip() for a in arts_raw if str(a).strip()] \
            if isinstance(arts_raw, list) else []
        rid = _rel_id(tenant, origen_source, accion, destino_ref)
        if rid in seen:
            continue
        seen.add(rid)
        out.append(Relacion(
            id=rid, tenant=tenant, origen_source=origen_source, accion=accion,
            destino_ref=destino_ref, articulos=articulos,
            fragmento="(propuesta por LLM)", confianza=0.7, metodo="llm",
            estado="propuesta",
        ))
    return out


def _parse_json_array(raw: str) -> list:
    """Extrae el primer array JSON del texto del LLM. Tolerante a basura alrededor
    (```json fences, prosa). Devuelve [] ante cualquier problema."""
    if not raw:
        return []
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        parsed = json.loads(raw[start:end + 1])
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


# --- Resolución de referencia ------------------------------------------------


def _norm_tipo(t: str) -> str:
    """Normaliza el tipo para comparar: minúsculas sin acentos → ley/decreto/resolucion/ordenanza."""
    t = (t or "").strip().lower()
    return t.replace("ó", "o").replace("í", "i").replace("é", "e")


def _num_key(numero: str) -> str:
    """Clave canónica para COMPARAR números de norma, tolerante al formato del Boletín
    Oficial. Toma el nro base (antes de la barra de año) y quita el punto de miles:
    '206/2017'→'206', '206/17'→'206', '25.326'→'25326', '1234'→'1234'. Así una referencia
    'Decreto 206/17' resuelve contra un corpus que guarda numero='206/2017'."""
    s = str(numero or "").strip().split("/")[0]
    return s.replace(".", "").replace(" ", "")


def _parse_ref(ref: str) -> tuple[str, str]:
    """Parsea (tipo_normalizado, numero) de un destino_ref crudo como 'Ley 1234'. El
    `numero` se captura COMPLETO (con punto/barra); la normalización para comparar la
    hace `_num_key` en `resolver`."""
    s = ref or ""
    tm = re.search(_TIPO, s, re.IGNORECASE)
    tipo = _norm_tipo(tm.group(1)) if tm else ""
    nm = re.search(_NUMERO, s)
    numero = nm.group(0) if nm else ""
    return tipo, numero


def _anio_key(anio: str) -> int:
    """Clave de orden por año: extrae el primer número del texto libre ('t.o. 1998'
    → 1998); sin dígitos → 0 (queda último al ordenar descendente)."""
    m = re.search(r"\d{4}", str(anio or ""))
    return int(m.group(0)) if m else 0


def resolver(ref: str, identidades: dict, origen_meta: dict) -> tuple[str, str]:
    """Resuelve `destino_ref` → (destino_source, estado) contra `identidades`.

    `identidades`: dict source → {tipo_norma, numero, nivel, provincia, anio}. Se asume
    YA ACOTADO al tenant del origen por el llamador (resolución ESTRICTA por tenant; el
    corpus base se trata como un tenant más — decisión de Phase 0).

    Heurística de desambiguación (spec R3, escenario "número duplicado entre jurisdicciones"):
      1. filtra candidatos por `numero` igual al de `ref`;
         · 0 candidatos          → ("", "pendiente_sin_resolver")
         · 1 candidato           → (source, "propuesta")
      2. con >1, desambigua en orden:
         a. por `tipo_norma` coincidente con el de `ref` (si lo conocemos);
         b. por jurisdicción (`nivel` + `provincia`) coincidente con `origen_meta`;
         c. por `anio` más reciente (desempate final).
    Siempre devuelve "propuesta" cuando hay al menos un candidato: el humano confirma."""
    tipo, numero = _parse_ref(ref)
    key = _num_key(numero)
    if not key:
        return ("", "pendiente_sin_resolver")

    # Comparación por clave canónica (nro base sin año ni punto de miles): tolera que el
    # corpus guarde '206/2017' y la referencia diga '206/17'. Varios años del mismo nro
    # ('206/2017' vs '206/2024') caen al desambiguador de abajo (y siempre queda 'propuesta').
    cands = [(src, meta) for src, meta in (identidades or {}).items()
             if _num_key(meta.get("numero", "")) == key]
    if not cands:
        return ("", "pendiente_sin_resolver")
    if len(cands) == 1:
        return (cands[0][0], "propuesta")

    # 2a. tipo de norma
    if tipo:
        tipo_match = [c for c in cands if _norm_tipo(c[1].get("tipo_norma", "")) == tipo]
        if len(tipo_match) == 1:
            return (tipo_match[0][0], "propuesta")
        if tipo_match:
            cands = tipo_match

    # 2b. jurisdicción del origen (nivel + provincia)
    o_nivel = (origen_meta or {}).get("nivel", "")
    o_prov = (origen_meta or {}).get("provincia", "")
    juris = [c for c in cands
             if c[1].get("nivel", "") == o_nivel and c[1].get("provincia", "") == o_prov]
    if len(juris) == 1:
        return (juris[0][0], "propuesta")
    if juris:
        cands = juris

    # 2c. más reciente por año
    cands.sort(key=lambda c: _anio_key(c[1].get("anio", "")), reverse=True)
    return (cands[0][0], "propuesta")


# --- Barrido de ALTA RECALL — Hueco 1: derogación en silencio ------------------
#
# El extractor de arriba es de PRECISIÓN (regex de fórmulas legales + LLM). Su talón:
# si la redacción no matchea NINGÚN patrón y el LLM también la pierde, la derogación
# NO produce relación → NO hay alerta → la norma derogada queda "vigente" en silencio
# y el sistema puede citar ley muerta. Ese es el ÚNICO modo de falla que rompe la
# fiabilidad. Esta red lo cierra: barre en ALTA RECALL y marca lo que el extractor
# preciso NO convirtió en relación, como `metodo='sospecha'` para revisión humana.

# Verbos OPERATIVOS de derogación/modificación (los que CAMBIAN vigencia), en las formas
# reales del Boletín Oficial: enclítico "-se" (derógase/modifícase/sustitúyese/incorpórase)
# o pasiva con auxiliar ("queda/resulta/fue … derogado/modificado/…"). Familia deroga+modifica
# SOLO — reglamentar no cambia vigencia, un miss ahí no rompe nada.
#
# CLAVE (anti-ruido): NO matchea el ADJETIVO referencial "y sus modificatorias/derogatorias"
# — ubicuo en CADA cita legal ("la Ley X y sus modificatorias") y que NO es modificar la
# norma, sólo citarla. Si lo matcheáramos, ahogaríamos la señal real con un FP por referencia.
_ENCLITICO = (r"der[oó]g\w*se|abr[oó]g\w*se|modif[ií]ca(?:n)?se|"
              r"sustit[uú]ye(?:n)?se|reempl[aá]za(?:n)?se|incorp[oó]ra(?:n)?se")
_SIN_EFECTO = r"(?:d[eé]ja\w*|qued\w*)\s+sin\s+efecto"
# Pasiva: auxiliar + (hasta 2 palabras) + participio operativo. "queda derogada",
# "resulta modificado", "fue sustituida", "será reemplazado".
_AUX = r"(?:queda|quedan|resulta|resultan|fue|fueron|es|son|ser[aá]n?|ha\s+sido|han\s+sido)"
_PART = r"(?:derogad|abrogad|modificad|sustituid|reemplazad)[oa]s?"
_SOSPECHA_VERBO = re.compile(
    r"\b(" + _ENCLITICO + r"|" + _SIN_EFECTO + r"|"
    + _AUX + r"\s+(?:\w+\s+){0,2}" + _PART + r")",
    re.IGNORECASE,
)
# Clasificación deroga vs modifica: la familia deroga tiene raíz derog/abrog o "sin efecto".
_ES_DEROGA_RE = re.compile(r"der[oó]g|abr[oó]g|sin\s+efecto", re.IGNORECASE)
# Referencia a una norma con número, para pescar el destino dentro de la oración sospechosa.
_REF_NORMA = re.compile(r"\b" + _TIPO + r"\b\s*" + _NUM_SEP + r"\s*(" + _NUMERO + r")", re.IGNORECASE)
# Oraciones: cortamos en ;:\n y en el punto final, PERO nunca en el punto de miles de un
# número ("26.993" no se parte) — si no, capturaríamos "Ley 26" en vez de "Ley 26.993".
_SENT_SPLIT = re.compile(r"[;:\n]+|(?<!\d)\.(?!\d)")
_ACCIONES_VIGENCIA = ("deroga", "modifica")


def _accion_de_verbo(verbo: str) -> str:
    """Clasifica el verbo operativo detectado en 'deroga' | 'modifica'."""
    return "deroga" if _ES_DEROGA_RE.search(verbo or "") else "modifica"


def detectar_sospechas(texto: str, origen_source: str, tenant: str,
                       ya_extraidas: list | None = None) -> list[Relacion]:
    """Red de ALTA RECALL contra el 'miss silencioso' (Hueco 1).

    Recorre las oraciones con verbo derogatorio/modificatorio; por cada norma nombrada
    (Ley/Decreto/Resolución/Ordenanza N°X) que el extractor PRECISO no cubrió, emite una
    `Relacion` marcada `metodo='sospecha'` (confianza 0.3, estado 'propuesta') para que un
    humano la revise en /documents/relations. Fluye por el MISMO resolver→alertas→cascada:
    sólo se AVISA de las que resuelven a un doc del corpus (las que no, no son riesgo).

    Determinístico y OFFLINE (no llama al LLM → no depende de que el modelo esté vivo).
    Precisión sacrificada A PROPÓSITO: mejor una sospecha falsa (el humano la descarta) que
    una derogación real que nadie ve. Sólo familia deroga/modifica (reglamentar no cambia
    vigencia). NO flaggea cláusulas genéricas sin destino ('deróganse las normas que se
    opongan'): no hay norma accionable que revisar → sería ruido sin valor."""
    texto = texto or ""
    ya_extraidas = ya_extraidas or []
    # (accion, num_key) que el extractor preciso YA cubrió → no re-flaggear.
    cubiertas = {(r.accion, _num_key(_parse_ref(r.destino_ref)[1]))
                 for r in ya_extraidas if r.accion in _ACCIONES_VIGENCIA}
    ids_previos = {r.id for r in ya_extraidas}
    out: dict[str, Relacion] = {}
    for sent in _SENT_SPLIT.split(texto):
        refs = list(_REF_NORMA.finditer(sent))
        if not refs:
            continue  # verbo sin norma nombrada = cláusula genérica → nada accionable
        for vm in _SOSPECHA_VERBO.finditer(sent):
            accion = _accion_de_verbo(vm.group(1))
            # El verbo rige la norma MÁS CERCANA en la oración, no cualquiera citada:
            # en "la Ley 100 y sus modificatorias, la Ley 200 queda derogada" el verbo
            # aplica a la 200 (adyacente), no a la 100 (cita lejana). Evita el FP de
            # arrastrar toda norma nombrada en una oración con un verbo operativo.
            vpos = (vm.start() + vm.end()) // 2
            rm = min(refs, key=lambda r, p=vpos: abs((r.start() + r.end()) // 2 - p))
            tipo_word, numero = rm.group(1), rm.group(2)
            key = _num_key(numero)
            if not key or (accion, key) in cubiertas:
                continue  # sin número útil, o el extractor preciso ya lo agarró
            destino_ref = _fmt_ref(tipo_word, numero)
            rid = _rel_id(tenant, origen_source, accion, destino_ref)
            if rid in out or rid in ids_previos:
                continue
            out[rid] = Relacion(
                id=rid, tenant=tenant, origen_source=origen_source, accion=accion,
                destino_ref=destino_ref, articulos=[],
                fragmento=re.sub(r"\s+", " ", sent).strip()[:200],
                confianza=0.3, metodo="sospecha", estado="propuesta",
            )
    return list(out.values())
