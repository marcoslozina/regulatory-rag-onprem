"""alertas.py — Centinela de cambios normativos sobre el corpus vivo.

Cuando una norma ORIGEN deroga o modifica una norma que YA está en el corpus del
MISMO tenant, emite UN aviso por el canal on-prem existente (`watchdog.send_alert`:
webhook interno / SMTP del organismo). Convierte el buscador en un centinela: te
avisa ANTES de que cites o apliques una norma que dejó de estar vigente.

Dos disparadores, UN núcleo (el mismo `procesar_ingesta`):
  · #1 INGESTA (on-prem):  `ingest.py` lo llama con los documentos recién cargados.
    Reactivo a lo que VOS cargás. Opt-in vía `RAG_ALERTAS=1` (neutro si no se setea).
  · #2 CURADURÍA (online): un cron del PROVEEDOR corre `python alertas.py --tenant X`
    tras sumar normas nuevas. NO corre dentro del organismo air-gapped: el proveedor
    vigila el mundo y empuja el aviso/parche por soporte. Acá NO se scrapea InfoLEG
    (fragil y rompería el air-gap): el curador baja la norma oficial y la ingesta;
    este módulo solo DETECTA el impacto sobre el corpus y avisa.

Regla de oro del producto: acá se PROPONE y se AVISA; la cascada de vigencia la
confirma un humano admin en `/documents/relations`. Idempotente: cada `Relacion`
lleva `notificada`, así re-ingestar o re-escanear NO re-spamea (mismo patrón
"solo en el cambio de estado" de `watchdog.py`).
"""
from __future__ import annotations

import relaciones

_ACCIONES = ("deroga", "modifica")


# --- Núcleo PURO (sin IO → testeable sin red ni backend) ----------------------


def relaciones_a_avisar(rels: list, tenant: str) -> list:
    """Relaciones del `tenant` que afectan un documento DEL CORPUS (destino resuelto)
    y todavía no fueron avisadas. Una relación cuyo destino NO está en el corpus no
    afecta al organismo → no se avisa (igual que watchdog no avisa de algo que nunca
    estuvo arriba)."""
    return [
        r for r in rels
        if r.tenant == tenant
        and r.accion in _ACCIONES
        and r.destino_source                      # resolvió a un `source` real del corpus
        and not getattr(r, "notificada", False)
    ]


def formatear(rel) -> str:
    """Mensaje humano de una alerta. PURO."""
    verbo = "DEROGÓ" if rel.accion == "deroga" else "MODIFICÓ"
    arts = ""
    if rel.accion == "modifica" and rel.articulos:
        arts = f" (art. {', '.join(rel.articulos)})"
    if getattr(rel, "metodo", "") == "sospecha":
        aviso_conf = ("  [🔎 SOSPECHA (red de alta-recall): el extractor no la parseó "
                      "estructuralmente. Puede ser un falso positivo — verificá el texto "
                      "oficial antes de aplicar la cascada.]")
    elif getattr(rel, "confianza", 1.0) < 1.0:
        aviso_conf = "  [⚠️ propuesta automática de baja confianza: verificá la fuente oficial]"
    else:
        aviso_conf = ""
    return (
        f"⚠️ CAMBIO NORMATIVO — «{rel.origen_source}» {verbo} a "
        f"«{rel.destino_source}»{arts}. Revisá y confirmá la vigencia en "
        f"/documents/relations (id {rel.id}).{aviso_conf}"
    )


# --- Orquestación (deps inyectables; defaults = watchdog/audit/relaciones) -----


def _audit_default(rel, tenant: str) -> None:
    """Auditoría append-only de la alerta (best-effort; nunca rompe el flujo)."""
    try:
        import audit
        audit.write_audit(audit.make_entry(
            usuario="system", rol="system", tenant=tenant,
            consulta=(f"[alertas:cambio-normativo] {rel.origen_source} {rel.accion} "
                      f"{rel.destino_source} (id {rel.id})"),
            abstuvo=False, sources=[rel.origen_source, rel.destino_source],
        ))
    except Exception:  # noqa: BLE001 - la auditoría no debe bloquear la alerta
        pass


def emitir(tenant: str, *, rels=None, send=None, upsert=None,
           audit_fn=_audit_default, dry_run: bool = False) -> int:
    """Emite alertas por las relaciones pendientes del `tenant`. Marca `notificada` y
    persiste (idempotencia) salvo en `dry_run`. Devuelve cuántas emitió.

    `rels` permite pasar relaciones en memoria (las recién extraídas); si es None se
    cargan del store. Deps (`send`, `upsert`, `audit_fn`) inyectables para test."""
    if rels is None:
        rels = relaciones.load()
    pendientes = relaciones_a_avisar(rels, tenant)
    if dry_run:
        for rel in pendientes:
            print(formatear(rel))
        return len(pendientes)
    if send is None:
        import watchdog
        send = watchdog.send_alert
    if upsert is None:
        upsert = relaciones.upsert
    for rel in pendientes:
        send(formatear(rel))
        rel.notificada = True
        upsert(rel)
        if audit_fn:
            audit_fn(rel, tenant)
    return len(pendientes)


def procesar_ingesta(sources, tenant=None, *, identidades=None, fulltext=None,
                     extraer=None, resolver=None, upsert=None, cargar=None,
                     sospechar=None, send=None, audit_fn=_audit_default,
                     dry_run: bool = False) -> int:
    """Para cada `source` recién ingestado: extrae relaciones del texto, las resuelve
    contra el corpus del tenant y persiste; luego emite alertas por las que tocan un
    documento YA existente. Deps inyectables (defaults = `rag` + `relaciones`).

    `sospechar` (Hueco 1): red de alta-recall que agrega relaciones `metodo='sospecha'`
    por derogaciones/modificaciones que el extractor preciso NO parseó, para que un
    humano las revise. Default = `relaciones.detectar_sospechas`; pasá `lambda *a: []`
    para desactivarla."""
    extraer = extraer or relaciones.extraer
    resolver = resolver or relaciones.resolver
    upsert = upsert or relaciones.upsert
    cargar = cargar or relaciones.load
    sospechar = sospechar or relaciones.detectar_sospechas
    if identidades is None or fulltext is None:
        import rag
        if tenant is None:
            tenant = rag.TENANT
        if identidades is None:
            identidades = rag.document_identities(tenant)
        if fulltext is None:
            fulltext = lambda s: rag.document_fulltext(s, tenant=tenant)  # noqa: E731

    # Mapa id→notificada del store: re-ingestar un doc ya avisado NO re-dispara
    # (preserva idempotencia, porque upsert reemplaza el registro entero).
    ya_avisadas = {r.id: getattr(r, "notificada", False) for r in cargar()}

    producidas = []
    for source in sources:
        origen_meta = identidades.get(source, {})
        texto = fulltext(source)
        extraidas = list(extraer(texto, source, tenant))
        # Hueco 1 — red de alta-recall: sospechas que el extractor preciso no convirtió
        # en relación (pasadas `ya_extraidas` para no re-flaggear lo ya cubierto).
        extraidas += sospechar(texto, source, tenant, extraidas)
        for rel in extraidas:
            destino, estado = resolver(rel.destino_ref, identidades, origen_meta)
            rel.destino_source = destino
            rel.estado = estado
            rel.notificada = ya_avisadas.get(rel.id, False)
            if not dry_run:
                upsert(rel)
            producidas.append(rel)

    return emitir(tenant, rels=producidas, send=send, upsert=upsert,
                  audit_fn=audit_fn, dry_run=dry_run)


def escanear(tenant: str, *, dry_run: bool = False, send=None,
             audit_fn=_audit_default) -> int:
    """Barrido COMPLETO del tenant (todos los documentos del corpus). Motor del runner
    periódico de curaduría (#2) y del barrido manual post-ingesta. Idempotente: solo
    avisa lo no notificado."""
    import rag
    identidades = rag.document_identities(tenant)
    return procesar_ingesta(list(identidades.keys()), tenant, identidades=identidades,
                            send=send, audit_fn=audit_fn, dry_run=dry_run)


def _main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Alertas de cambio normativo (deroga/modifica) sobre el corpus de "
                    "un tenant. Trigger #2 (curaduría): correr tras sumar normas nuevas.")
    p.add_argument("--tenant", required=True, help="Tenant a escanear.")
    p.add_argument("--dry-run", action="store_true",
                   help="Muestra las alertas sin enviarlas ni marcarlas como avisadas.")
    p.add_argument("--baseline", action="store_true",
                   help="Línea base: persiste las relaciones actuales y las marca como "
                        "avisadas SIN enviar (silencioso). Correr UNA vez al onboardear un "
                        "corpus; después el centinela avisa solo los cambios NUEVOS. "
                        "Tip: combinar con RAG_RELACIONES_NO_LLM=1 para un baseline regex-only.")
    args = p.parse_args(argv)
    if args.baseline:
        # send no-op + sin auditoría: poblar y silenciar el estado actual.
        n = escanear(args.tenant, send=lambda _m: None, audit_fn=None)
        print(f"Línea base establecida para tenant '{args.tenant}': {n} relación(es) "
              f"registrada(s) y marcada(s) como avisadas (silencioso).")
        return 0
    n = escanear(args.tenant, dry_run=args.dry_run)
    verbo = "detectada(s) (dry-run)" if args.dry_run else "emitida(s)"
    print(f"{n} alerta(s) de cambio normativo {verbo} para tenant '{args.tenant}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
