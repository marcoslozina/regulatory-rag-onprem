"""Interfaz web self-contained (CSP/air-gap safe) — landing, estado, docs y demo.

Todo se sirve desde el MISMO origen, sin CDNs ni recursos externos: el JS va en
`/app.js` (no inline → cumple `script-src 'self'`), el CSS va inline (permitido por
`style-src 'unsafe-inline'`) y los fetch son al propio backend (`connect-src 'self'`).
Así funciona aun detrás de una CSP estricta o en una red sin internet.

El login NO expone Keycloak: el navegador habla solo con la API, y la API hace el
`password grant` contra el IdP por la red interna. Keycloak sigue privado.
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

import logging_setup
import ratelimit
import rag

log = logging_setup.get_logger("webui")
router = APIRouter()

# --- Identidad visual (sin recursos externos) --------------------------------
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#1e40af"/>'
    '<circle cx="14" cy="14" r="6" fill="none" stroke="#fff" stroke-width="2.5"/>'
    '<line x1="18.5" y1="18.5" x2="24" y2="24" stroke="#fff" stroke-width="2.5" stroke-linecap="round"/>'
    "</svg>"
)

_CSS = """
*{box-sizing:border-box}
body{margin:0;min-height:100vh;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
 background:#f8fafc;color:#0f172a;line-height:1.55}
.wrap{max-width:860px;margin:0 auto;padding:40px 24px}
.wrap.wide{max-width:1120px}
.wrap.xwide{max-width:1340px}
.center{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px}
.card{width:100%;max-width:560px;margin:0 auto;background:#fff;border:1px solid #e2e8f0;border-radius:16px;
 padding:36px;box-shadow:0 10px 30px rgba(15,23,42,.06)}
#dash>.card{max-width:none}   /* Panel de uso: la card llena el contenedor ancho (como Documentos) */
.logo{width:44px;height:44px;margin-bottom:18px}
h1{font-size:1.5rem;margin:0 0 6px}
h2{font-size:1.05rem;margin:28px 0 10px}
p.sub{color:#475569;margin:0 0 22px}
.badges{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:26px}
.badge{font-size:.76rem;padding:4px 10px;border-radius:999px;background:#eff6ff;color:#1e40af;font-weight:600}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
a.btn,button.btn{text-decoration:none;font-weight:600;font-size:.92rem;padding:10px 18px;border-radius:10px;
 border:0;cursor:pointer;font-family:inherit}
.primary{background:#1e40af;color:#fff}
.ghost{background:#fff;border:1px solid #e2e8f0;color:#0f172a}
/* Jerarquía visual de modos (P1 feedback ago-2026): Consultar es el modo
   protagonista (botón .btn.primary de siempre); Auditar/Resumir quedan como
   link chico SIEMPRE, incluso cuando están activos, para que la gente no
   tipee a ciegas en el modo equivocado por verlos con el mismo peso. */
.mode-link{background:none;border:0;padding:6px 4px;font-size:.82rem;font-weight:600;
 color:#64748b;cursor:pointer;font-family:inherit;border-bottom:2px solid transparent}
.mode-link:hover{color:#1e40af}
.mode-link.active{color:#1e40af;border-bottom-color:#1e40af}
label{display:block;font-size:.85rem;font-weight:600;margin:14px 0 6px;color:#334155}
input,textarea{width:100%;padding:11px 13px;border:1px solid #cbd5e1;border-radius:10px;font-size:1rem;
 font-family:inherit;background:#fff;color:#0f172a}
input:focus,textarea:focus{outline:2px solid #1e40af;border-color:#1e40af}
textarea{min-height:88px;resize:vertical}
.muted{color:#64748b;font-size:.85rem}
.err{color:#b91c1c;font-size:.9rem;margin-top:10px;min-height:1.1em}
.topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:22px}
.pill{background:#f1f5f9;border-radius:999px;padding:4px 12px;font-size:.82rem;color:#334155}
.answer{margin-top:20px}
.loading{color:#64748b;display:inline-flex;align-items:center;gap:9px;font-size:.95rem}
.loading .dots{display:inline-flex;gap:5px;flex:0 0 auto}
.loading .dots i{width:7px;height:7px;border-radius:50%;background:#2563eb;animation:ld 1.1s infinite ease-in-out both}
.loading .dots i:nth-child(2){animation-delay:.15s}
.loading .dots i:nth-child(3){animation-delay:.3s}
.loading #load-msg{background:linear-gradient(90deg,#64748b 30%,#cbd5e1 50%,#64748b 70%);background-size:200% 100%;-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:shine 1.8s linear infinite}
@keyframes ld{0%,80%,100%{transform:scale(.5);opacity:.35}40%{transform:scale(1);opacity:1}}
@keyframes shine{to{background-position:-200% 0}}
.abst{background:#fffbeb;border:1px solid #fde68a;color:#92400e;padding:12px 14px;border-radius:10px;margin-bottom:14px}
.warn{background:#fef2f2;border:1px solid #fecaca;color:#991b1b;padding:12px 14px;border-radius:10px;margin-bottom:14px;font-size:.95rem}
.vig{font-size:.68rem;font-weight:700;padding:1px 7px;border-radius:999px;vertical-align:middle}
.vig-der{background:#fee2e2;color:#b91c1c}
.vig-mod{background:#fef3c7;color:#92400e}
.resp{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:16px 18px;font-size:1.02rem;line-height:1.6}
.resp p{margin:0 0 10px}.resp p:last-child{margin-bottom:0}
.resp ul,.resp ol{margin:8px 0 12px;padding-left:24px}.resp li{margin:3px 0}
.resp h3{font-size:1.05rem;margin:14px 0 8px;color:#1e293b}
.resp strong{font-weight:700}
.resp code{background:#eef2ff;color:#3730a3;padding:1px 5px;border-radius:5px;font-size:.9em}
.resp pre{background:#0f172a;color:#e2e8f0;padding:12px 14px;border-radius:8px;overflow:auto;font-size:.85rem;line-height:1.45}
.resp pre code{background:none;color:inherit;padding:0}
.ans-tools{display:flex;gap:8px;margin:10px 0 0}
.tool-btn{font-size:.8rem;padding:5px 12px;border-radius:8px;border:1px solid #e2e8f0;background:#fff;color:#334155;cursor:pointer;font-family:inherit}
.hist{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.hist-chip{background:#f1f5f9;border:1px solid #e2e8f0;border-radius:14px;padding:4px 10px;font-size:.8rem;color:#334155;cursor:pointer;font-family:inherit}
.hist-chip:hover{background:#e2e8f0}
.hist-clear{color:#94a3b8;padding:4px 8px}
.cita-btn{background:none;border:1px solid #e2e8f0;border-radius:6px;padding:1px 6px;font-size:.72rem;color:#64748b;cursor:pointer;margin-left:4px;font-family:inherit}
.cita-btn:hover{background:#f1f5f9;color:#334155}
.tool-btn:hover{background:#f1f5f9}
/* Copiar/Exportar ARRIBA de las citas (tras la respuesta), resaltados */
.ans-tools-top{margin:14px 0 6px}
.ans-tools-foot{margin-top:14px}
.tool-hl{background:#eff6ff;border-color:#bfdbfe;color:#1e40af;font-weight:600}
.tool-hl:hover{background:#dbeafe;border-color:#1e40af;color:#1e3a8a}
.src-title{font-weight:700;font-size:.9rem;margin:20px 0 8px;color:#334155}
.src{border-left:3px solid #1e40af;background:#fff;padding:8px 14px;margin-bottom:8px;border-radius:0 8px 8px 0}
.src.expandable{cursor:pointer}.src.expandable:hover{background:#f8fafc}
.src-doc{display:block;font-weight:600;font-size:.85rem;color:#1e40af}
.src-tx{display:block;font-size:.85rem;color:#475569;margin-top:2px}
.src.expandable .src-tx{max-height:3.4em;overflow:hidden}
.src.expandable.open .src-tx{max-height:none}
.src-more{display:inline-block;margin-top:4px;font-size:.78rem;color:#1e40af;cursor:pointer}
.src-why{margin-top:4px;font-size:.78rem;color:#475569}
.src-why summary{cursor:pointer;color:#1e40af;list-style:none}
.src-why summary::-webkit-details-marker{display:none}
.src-why summary:before{content:'❓ '}
.src-why[open] summary{margin-bottom:3px}
.examples{margin:18px 0 0;display:flex;flex-direction:column;gap:9px}
.chat-layout{display:flex;gap:18px;align-items:flex-start}
.chat-main{flex:1 1 auto;min-width:0;max-width:none}
/* Showcases al costado (panel derecho) en 2 columnas internas: compacto, menos scroll */
.examples-side{flex:0 0 340px;position:sticky;top:20px}
/* Columnas tipo masonry: cada grupo entero en una columna, sin filas disparejas */
.examples-grid2{column-count:2;column-gap:10px}
.examples-grid2 .ex-group{break-inside:avoid;margin:0 0 10px;display:flex;flex-direction:column;gap:5px;align-items:stretch;background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:10px 11px}
.examples-grid2 .ex-lab{min-width:0;padding-top:0;font-size:.7rem}
.examples-grid2 .ex-chip{text-align:left;font-size:.78rem;padding:5px 10px;line-height:1.3}
@media(max-width:1100px){.chat-layout{flex-direction:column}.examples-side{flex:1 1 auto;width:100%;position:static}.chat-main{order:-1}}
@media(max-width:560px){.examples-grid2{column-count:1}}
.ex-title{font-size:.85rem;color:#334155;font-weight:700;margin-bottom:2px}
.ex-group{display:flex;gap:10px;align-items:flex-start}
.ex-lab{font-size:.72rem;color:#64748b;font-weight:700;min-width:96px;padding-top:7px;text-transform:uppercase;letter-spacing:.03em}
.ex-chips{display:flex;flex-wrap:wrap;gap:8px;flex:1}
.ex-chip{font-size:.82rem;padding:6px 12px;border-radius:999px;border:1px solid #cbd5e1;background:#fff;color:#1e40af;cursor:pointer;font-family:inherit;text-decoration:none;font-weight:600}
@media(max-width:600px){.ex-group{flex-direction:column;gap:3px}.ex-lab{min-width:0;padding-top:0}}
.ex-chip:hover{background:#eff6ff;border-color:#1e40af}
.cite-ref{font-size:.68em;line-height:0;vertical-align:super}
.cite-ref a{color:#1e40af;text-decoration:none;font-weight:700;background:#eff6ff;padding:1px 5px;border-radius:6px;margin-left:2px}
.cite-ref a:hover{background:#dbeafe}
.refs{margin:12px 0 0;display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.refs-lab{font-size:.82rem;color:#64748b;font-weight:600;margin-right:2px}
.ref-num{display:inline-flex;align-items:center;justify-content:center;min-width:24px;height:24px;background:#eff6ff;color:#1e40af;border:1px solid #bfdbfe;border-radius:7px;font-size:.82rem;font-weight:700;text-decoration:none}
.ref-num:hover{background:#1e40af;color:#fff;border-color:#1e40af}
.src-n{display:inline-flex;align-items:center;justify-content:center;min-width:19px;height:19px;background:#1e40af;color:#fff;border-radius:50%;font-size:.72rem;font-weight:700;margin-right:7px}
.src{scroll-margin-top:16px}
.src:target{animation:cite-flash 1.6s ease}
.src.expandable:target .src-tx{max-height:none}
@keyframes cite-flash{0%,30%{background:#dbeafe;border-left-color:#f59e0b}100%{background:#fff}}
@media(max-width:600px){.wrap{padding:24px 14px}.topbar{flex-direction:column;align-items:flex-start;gap:10px}.kpis{grid-template-columns:1fr 1fr}}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:6px 0 18px}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #e2e8f0;vertical-align:top}
th{color:#64748b;font-weight:600;font-size:.8rem;text-transform:uppercase;letter-spacing:.03em}
code{background:#f1f5f9;padding:1px 6px;border-radius:5px;font-size:.88em}
.method{font-weight:700;font-size:.78rem;padding:2px 8px;border-radius:6px;color:#fff}
.get{background:#0369a1}.post{background:#15803d}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}
.ok{background:#16a34a}.bad{background:#dc2626}
.statline{display:flex;align-items:center;padding:11px 0;border-bottom:1px solid #f1f5f9;font-size:.95rem}
.statline b{margin-left:auto;font-variant-numeric:tabular-nums}
footer{margin-top:30px;color:#94a3b8;font-size:.8rem}
.legal-disclaimer{margin-top:16px;padding:10px 13px;background:#fffbeb;border:1px solid #fde68a;border-radius:9px;color:#92400e;font-size:.8rem;line-height:1.45}
.legal-disclaimer b{color:#78350f}
.legal-disclaimer.login{margin-top:18px;text-align:left}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin-bottom:8px}
.kpi{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:16px}
.kpi .n{font-size:1.7rem;font-weight:700;color:#1e40af;font-variant-numeric:tabular-nums}
.kpi .t{font-size:.78rem;color:#64748b;margin-top:2px}
.bar-row{display:flex;align-items:center;gap:10px;margin:6px 0;font-size:.88rem}
.bar-lab{width:130px;flex-shrink:0;color:#334155;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar-track{flex:1;background:#f1f5f9;border-radius:6px;height:18px;overflow:hidden}
.bar-fill{height:100%;background:#1e40af;border-radius:6px}
.bar-val{width:42px;text-align:right;color:#475569;font-variant-numeric:tabular-nums}
"""

_LOGO = (
    '<svg class="logo" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="32" height="32" rx="7" fill="#1e40af"/>'
    '<circle cx="14" cy="14" r="6" fill="none" stroke="#fff" stroke-width="2.5"/>'
    '<line x1="18.5" y1="18.5" x2="24" y2="24" stroke="#fff" stroke-width="2.5" stroke-linecap="round"/>'
    "</svg>"
)


def _page(title: str, body: str, *, center: bool = False, wide: bool = False, xwide: bool = False) -> str:
    cls = "center" if center else ("wrap xwide" if xwide else ("wrap wide" if wide else "wrap"))
    return (
        f"<!doctype html><html lang=\"es\"><head><meta charset=\"utf-8\">"
        f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{title}</title>"
        f"<link rel=\"icon\" type=\"image/svg+xml\" href=\"/favicon.svg\">"
        f"<style>{_CSS}</style></head><body><div class=\"{cls}\">{body}</div></body></html>"
    )


# --- Favicon -----------------------------------------------------------------
@router.get("/favicon.svg", include_in_schema=False)
@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(_FAVICON_SVG, media_type="image/svg+xml")


# --- Landing -----------------------------------------------------------------
@router.get("/", include_in_schema=False)
def landing() -> HTMLResponse:
    body = f"""<div class="card">{_LOGO}
 <h1>Digesto IA</h1>
 <p class="sub">Consultá tu normativa en lenguaje natural, <strong>100% on-premise</strong>.
  Responde sólo con la documentación cargada y <strong>cita la fuente</strong>;
  se abstiene cuando no tiene el dato.</p>
 <div class="badges"><span class="badge">On-premise</span><span class="badge">Sin egress</span>
  <span class="badge">Ley 25.326</span><span class="badge">Respuestas citadas</span></div>
 <div class="row">
  <a class="btn primary" href="/app">Probar la demo →</a>
  <a class="btn ghost" href="/status">Estado del servicio</a>
  <a class="btn ghost" href="/docs">Documentación de la API</a>
 </div>
 <footer>Operación 100% dentro de la red interna. Las consultas requieren autenticación.</footer>
</div>"""
    return HTMLResponse(_page("Consulta de Normativa — Digesto IA", body, center=True))


# --- Estado del servicio (server-rendered, con auto-refresh) -----------------
@router.get("/status", include_in_schema=False)
def status_page() -> HTMLResponse:
    backend = os.environ.get("RAG_VECTOR_STORE", "chroma")
    modelo = os.environ.get("RAG_LLM_MODEL", "—")
    embed = os.environ.get("RAG_EMBED_MODEL", "—")
    try:
        chunks = rag.get_store().count()
        store_ok = True
    except Exception as exc:  # noqa: BLE001
        log.error("/status: store no disponible: %s", exc)
        chunks, store_ok = 0, False
    listo = store_ok and chunks > 0
    version = os.environ.get("RAG_GIT_SHA", "dev") or "dev"
    try:
        import corpus
        ndocs = len({c.source for c in corpus.load()})
    except Exception as exc:  # noqa: BLE001
        log.error("/status: corpus no disponible: %s", exc)
        ndocs = 0

    def line(label, value, ok=None):
        dot = "" if ok is None else f'<span class="dot {"ok" if ok else "bad"}"></span>'
        return f'<div class="statline">{dot}{label}<b>{value}</b></div>'

    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">Estado del servicio</strong></div>
   <a class="btn ghost" href="/">← Inicio</a></div>
 <div class="card">
  {line("API (proceso)", "operativa", True)}
  {line("Listo para responder", "sí" if listo else "no (índice vacío)", listo)}
  {line("Almacén vectorial", backend, store_ok)}
  {line("Documentos indexados", f"{ndocs}", ndocs > 0)}
  {line("Fragmentos indexados", f"{chunks:,}".replace(",", "."), chunks > 0)}
  {line("Modelo de generación", modelo)}
  {line("Modelo de embeddings", embed)}
  {line("Versión del build", version)}
  <footer>Se actualiza solo cada 15 s · 100% on-premise, sin telemetría externa.</footer>
 </div>"""
    html = _page("Estado — Digesto IA", body).replace(
        "</head>", '<meta http-equiv="refresh" content="15"></head>'
    )
    return HTMLResponse(html)


# --- Documentación de la API (custom, sin Swagger/CDN) -----------------------
@router.get("/docs", include_in_schema=False)
def docs_page() -> HTMLResponse:
    def ep(method, path, desc, auth="", body_ex="", resp_ex=""):
        cls = method.lower()
        a = f'<tr><td>Auth</td><td>{auth}</td></tr>' if auth else ""
        b = f'<tr><td>Body</td><td><code>{body_ex}</code></td></tr>' if body_ex else ""
        r = f'<tr><td>Respuesta</td><td><code>{resp_ex}</code></td></tr>' if resp_ex else ""
        return (
            f'<h2><span class="method {cls}">{method}</span> <code>{path}</code></h2>'
            f'<p class="muted">{desc}</p><table>{a}{b}{r}</table>'
        )

    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">Documentación de la API</strong></div>
   <a class="btn ghost" href="/">← Inicio</a></div>
 <p class="sub">API REST de <strong>Digesto IA</strong>. Spec OpenAPI cruda en
  <a href="/openapi.json">/openapi.json</a>. Para probar interactivamente, usá la
  <a href="/app">demo con login</a>.</p>
 {ep("POST", "/login", "Autentica usuario/contraseña contra el IdP interno y devuelve un token.",
     body_ex='{"usuario":"...","password":"..."}', resp_ex='{"access_token":"...","expires_in":300}')}
 {ep("POST", "/query", "Pregunta en lenguaje natural → respuesta citada (o abstención).",
     auth="Bearer (rol admin/consultor/readonly)", body_ex='{"pregunta":"..."}',
     resp_ex='{"respuesta":"...","abstuvo":false,"fuentes":[{"documento":"...","pagina":6,"texto":"...","razon":"..."}]}')}
 {ep("GET", "/health", "Liveness: el proceso responde. No toca dependencias.", resp_ex='{"status":"ok"}')}
 {ep("GET", "/ready", "Readiness: hay índice con documentos (503 si está vacío).",
     resp_ex='{"status":"ready","chunks":727}')}
 {ep("GET", "/metrics", "Métricas Prometheus (protegible con RAG_METRICS_TOKEN).")}
 {ep("GET", "/audit/tail", "Últimas entradas del registro de auditoría (Art. 9).", auth="Bearer (rol admin)")}
 <footer>Documentación servida por el propio backend — sin CDNs ni recursos externos (air-gap).</footer>"""
    return HTMLResponse(_page("Docs — Digesto IA", body))


# --- Demo: login + chat ------------------------------------------------------
@router.get("/app", include_in_schema=False)
def app_page() -> HTMLResponse:
    body = """<div id="login-view" style="display:none">
  <div class="card">""" + _LOGO + """
   <h1>Ingresar</h1>
   <p class="sub">Consultá la normativa interna. Demo: <code>consultor.demo</code> / <code>demo</code>.</p>
   <form id="login-form">
    <label for="usuario">Usuario</label>
    <input id="usuario" autocomplete="username" autofocus>
    <label for="password">Contraseña</label>
    <input id="password" type="password" autocomplete="current-password">
    <div class="err" id="login-error"></div>
    <div class="row" style="margin-top:16px">
     <button class="btn primary" id="login-btn" type="submit">Ingresar</button>
     <a class="btn ghost" href="/">← Inicio</a>
    </div>
   </form>
   <div class="legal-disclaimer login">⚖️ Herramienta de apoyo informativo. <b>No constituye asesoramiento jurídico.</b> Verificá siempre contra el texto oficial vigente.</div>
  </div></div>

 <div id="chat-view" style="display:none">
  <div class="topbar">
   <div class="row">""" + _LOGO + """<strong style="margin-left:10px">Digesto IA</strong></div>
   <div class="row"><span class="pill">👤 <span id="whoami"></span></span>
    <a class="btn ghost" href="/comparar">📑 Comparar</a>
    <a class="btn ghost" href="/documentos">📁 Documentos</a>
    <a class="btn ghost" href="/relaciones">🔗 Relaciones</a>
    <a class="btn ghost" href="/novedades">📰 Novedades</a>
    <a class="btn ghost" href="/dashboard">📊 Panel</a>
    <button class="btn ghost" id="btn-calidad" type="button" title="Descargá la Prueba de Control de Calidad (reporte de confiabilidad).">📋 Calidad</button>
    <button class="btn ghost" id="logout" type="button">Salir</button></div>
  </div>
  <div class="chat-layout">
   <aside class="examples-side">
    <div class="ex-title" style="margin:0 0 8px">Verticales reguladas</div>
    <div class="examples-grid2" id="examples-left"></div>
   </aside>
   <div class="card chat-main">
   <div class="row" style="margin-bottom:16px;gap:8px">
    <button class="btn primary" id="mode-query" type="button">💬 Consultar</button>
    <button class="mode-link" id="mode-search" type="button">🔎 Auditar</button>
    <button class="mode-link" id="mode-summary" type="button">📝 Resumir</button>
   </div>
   <form id="chat-form">
    <label for="pregunta" id="campo-label">Tu pregunta</label>
    <textarea id="pregunta" placeholder="Ej.: ¿Qué derechos asegura el Artículo 14 bis de la Constitución Nacional?"></textarea>
    <div class="row" id="scope-row" style="margin-top:12px;gap:8px;align-items:center;flex-wrap:wrap">
     <label for="scope" class="muted" style="margin:0;font-weight:600">Consultar en:</label>
     <select id="scope"><option value="">Todos los documentos</option></select>
     <label class="muted" style="margin:0;display:flex;gap:5px;align-items:center;cursor:pointer" title="Excluye del retrieval la normativa marcada como derogada (responde solo con lo vigente).">
      <input type="checkbox" id="excl-derog" checked> Excluir derogadas</label>
    </div>
    <div class="row" style="margin-top:14px">
     <button class="btn primary" id="ask-btn" type="submit">Consultar</button>
     <button class="btn ghost" id="stop-btn" type="button" style="display:none" aria-label="Detener la respuesta">⏹ Detener</button>
     <span class="muted" id="modo-hint">Responde sólo con la normativa cargada, citando la fuente.</span>
    </div>
   </form>
   <div id="historial" class="hist" style="margin-top:10px"></div>
   <div class="answer" id="answer" aria-live="polite" aria-atomic="false"></div>
   <div class="legal-disclaimer">⚖️ <b>Aviso legal:</b> Herramienta de apoyo informativo. <b>No constituye asesoramiento jurídico.</b> Las respuestas se generan automáticamente sobre la normativa cargada y pueden contener errores u omisiones. Verificá siempre contra el texto oficial vigente antes de tomar decisiones.</div>
   </div>
   <aside class="examples-side">
    <div class="ex-title" style="margin:0 0 8px">Base nacional + búsquedas</div>
    <div class="examples-grid2" id="examples-right"></div>
   </aside>
  </div>
 </div>
 <script src="/app.js"></script>"""
    return HTMLResponse(_page("Demo — Digesto IA", body, xwide=True))


_APP_JS = r"""
(function(){
  var $ = function(s){ return document.querySelector(s); };
  var token = sessionStorage.getItem('rag_token') || '';
  var user = sessionStorage.getItem('rag_user') || '';

  function show(v){
    $('#login-view').style.display = (v==='login')?'block':'none';
    $('#chat-view').style.display  = (v==='chat')?'block':'none';
  }
  function esc(s){ return (''+(s==null?'':s)).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }

  // Mini-renderer Markdown XSS-safe (escapa SIEMPRE primero, formatea después).
  // Cubre lo que produce el LLM: **negrita**, `código`, ```bloques```, listas
  // numeradas/viñetas, encabezados y párrafos. Sin librerías (CSP/air-gap).
  function mdToHtml(src){
    var s = esc(src);
    s = s.replace(/```([\s\S]*?)```/g, function(_,c){ return '<pre><code>'+c.replace(/^\n/,'')+'</code></pre>'; });
    s = s.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    var lines = s.split('\n'), out = [], lt = null;
    function close(){ if(lt){ out.push('</'+lt+'>'); lt = null; } }
    for(var i=0;i<lines.length;i++){
      var ln = lines[i],
          mh = ln.match(/^(#{1,4})\s+(.*)$/),
          mo = ln.match(/^\s*\d+\.\s+(.*)$/),
          mu = ln.match(/^\s*[-*]\s+(.*)$/);
      if(/<pre>|<\/pre>/.test(ln)){ close(); out.push(ln); }
      else if(mh){ close(); out.push('<h3>'+mh[2]+'</h3>'); }
      else if(mo){ if(lt!=='ol'){ close(); out.push('<ol>'); lt='ol'; } out.push('<li>'+mo[1]+'</li>'); }
      else if(mu){ if(lt!=='ul'){ close(); out.push('<ul>'); lt='ul'; } out.push('<li>'+mu[1]+'</li>'); }
      else if(ln.trim()===''){ close(); }
      else { close(); out.push('<p>'+ln+'</p>'); }
    }
    close();
    return out.join('');
  }

  // Tarjeta de fuente numerada (id ancla src-N), expandible si el texto es largo.
  var VIG_BADGE = {derogada:' <span class="vig vig-der">⛔ DEROGADA</span>',
                   modificada:' <span class="vig vig-mod">⚠️ MODIFICADA</span>'};
  function srcCard(n, doc, pag, texto, vigencia, razon){
    texto = texto || ''; var more = texto.length > 240;
    var badge = VIG_BADGE[vigencia] || '';
    // Explicación aproximada de retrieval (P1 feedback ago-2026): opcional, el
    // backend puede no mandarla (best-effort) sin que rompa la tarjeta.
    var why = razon ? '<details class="src-why"><summary>¿por qué esta fuente?</summary>'
      + esc(razon) + '</details>' : '';
    return '<div class="src'+(more?' expandable':'')+'" id="src-'+n+'">'
      + '<span class="src-doc"><span class="src-n">'+n+'</span>'+esc(doc)+' · pág. '+pag+badge
      + ' <button class="cita-btn" type="button" data-doc="'+esc(doc)+'" data-pag="'+esc(pag)+'" title="Copiar la cita de esta fuente">📋 cita</button></span>'
      + '<span class="src-tx">'+esc(texto)+'</span>'
      + (more ? '<span class="src-more">ver más ▾</span>' : '') + why + '</div>';
  }

  // Convierte las citas inline "(Fuente: doc, pág. N)" en un SUPERÍNDICE numerado
  // estilo académico (tesis/paper): "...derecho a huelga.¹", donde el número linkea
  // a la tarjeta de fuente (ancla #src-N) y muestra doc+pág en el tooltip. Matchea
  // por documento+página (fallback a documento); si no encuentra, deja el texto.
  function linkCitations(html, fuentes){
    if(!fuentes || !fuentes.length) return html;
    var byDocPage = {}, byDoc = {};
    for(var i=0;i<fuentes.length;i++){
      var d = (fuentes[i].documento||'').trim().toLowerCase();
      byDocPage[d+'|'+fuentes[i].pagina] = i+1;
      if(byDoc[d]===undefined) byDoc[d] = i+1;
    }
    // \s* inicial: absorbe el espacio previo para que el superíndice quede pegado
    // al punto/palabra ("huelga.¹", no "huelga. ¹").
    // Estandariza TODAS las citas a superíndice numerado. Acepta paréntesis O
    // corchetes (el modelo 1.5B a veces escribe "[Fuente: ...]" en vez de "(...)"),
    // con o sin "Fuente:" y con "pág"/"pag" con o sin punto. Así nunca quedan
    // corchetes crudos en la respuesta.
    return html.replace(/\s*[\(\[]\s*(?:Fuente:\s*)?([^,()\[\]]+?),\s*p[aá]g\.?\s*(\d+)\s*[\)\]]/gi, function(m, doc, pag){
      var d = doc.trim().toLowerCase();
      var n = byDocPage[d+'|'+pag] || byDoc[d];
      if(!n) return m;  // no matchea ninguna fuente conocida: dejar como estaba
      return '<sup class="cite-ref"><a href="#src-'+n+'" title="'+doc.trim()+', pág. '+pag+'">'+n+'</a></sup>';
    });
  }

  // Línea de referencias numeradas al final de la respuesta (estilo bibliografía):
  // "Fuentes: 1 2 3", cada número linkea a su tarjeta. Siempre visible cuando hay
  // fuentes, así la cita numerada aparece aunque el modelo no haya citado inline.
  function refsLine(fuentes){
    if(!fuentes || !fuentes.length) return '';
    var h = '<div class="refs"><span class="refs-lab">Fuentes:</span>';
    for(var i=0;i<fuentes.length;i++){
      h += '<a class="ref-num" href="#src-'+(i+1)+'" title="'+esc(fuentes[i].documento||'')+', pág. '+fuentes[i].pagina+'">'+(i+1)+'</a>';
    }
    return h + '</div>';
  }

  // Atribución por GROUNDING (honesta, verificable): a cada ítem/párrafo de la
  // respuesta le pone el superíndice de la fuente más cercana por sus palabras.
  // Es honesto porque TODA la respuesta se genera SOLO con los fragmentos
  // recuperados (el LLM no ve nada más), así que cada bloque proviene de alguna de
  // esas fuentes. Umbral bajo (0.2) para que NO queden afirmaciones sin citar; solo
  // se omite un bloque sin ninguna coincidencia (un conector, no una afirmación).
  // Se salta los bloques que el modelo YA citó inline (esos tienen prioridad).
  function attributeCitations(box, fuentes){
    if(!box || !fuentes || !fuentes.length) return;
    function words(s){
      return ((s||'').toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'')
        .match(/[a-z0-9]{4,}/g)) || [];
    }
    var srcSets = [];
    for(var i=0;i<fuentes.length;i++){ srcSets.push(new Set(words(fuentes[i].texto))); }
    var blocks = box.querySelectorAll('li, p');
    for(var b=0;b<blocks.length;b++){
      var el = blocks[b];
      if(el.querySelector('.cite-ref')) continue;     // ya citado por el modelo
      var w = words(el.textContent); if(w.length < 3) continue;
      var best = -1, bestScore = 0;
      for(var s=0;s<srcSets.length;s++){
        var hit = 0; for(var k=0;k<w.length;k++){ if(srcSets[s].has(w[k])) hit++; }
        var score = hit / w.length;
        if(score > bestScore){ bestScore = score; best = s; }
      }
      if(best >= 0 && bestScore >= 0.2){
        var f = fuentes[best];
        var sup = document.createElement('sup');
        sup.className = 'cite-ref';
        sup.innerHTML = '<a href="#src-'+(best+1)+'" title="'+esc(f.documento||'')+', pág. '+f.pagina+'">'+(best+1)+'</a>';
        el.appendChild(sup);
      }
    }
  }

  // Showcases EMBEBIDOS: ejemplos verificados, un click los carga y ejecuta.
  // Pensados para demo (cero tipeo en vivo). El de "NO inventa" es una trampa a
  // propósito (muestra la abstención, que es EL diferencial).
  // Categorías = MISMAS ÁREAS que el toggle "Área temática" de Documentos (files),
  // para que home y gestión de docs usen la misma taxonomía. Auditar/Resumir son
  // modos (no áreas) y van como grupos funcionales al final del panel derecho.
  var EXAMPLES = [
    {cat:'📂 Cooperativas y mutuales', mode:'query', fuente:'ley_20337_cooperativas.htm', q:'¿Cómo se distribuyen los excedentes repartibles en una cooperativa?', label:'💰 Excedentes (Ley 20.337)'},
    {cat:'📂 Cooperativas y mutuales', mode:'query', fuente:'ley_20321_mutuales.htm', q:'¿Qué es una asociación mutual según la ley?', label:'🛟 Mutual (Ley 20.321)'},
    {cat:'📂 Cooperativas y mutuales', mode:'query', fuente:'res_inaes_1000_2021_constitucion.htm', q:'¿Qué exige la resolución para constituir una cooperativa de trabajo?', label:'📋 Constitución (Res. 1000/2021)'},
    {cat:'🛡️ Seguros', mode:'query', fuente:'ley_17418_seguros.html', q:'¿Qué es el contrato de seguro según la ley?', label:'📄 Contrato de seguro (17.418)'},
    {cat:'🛡️ Seguros', mode:'query', fuente:'ley_20091_aseguradores.html', q:'¿Qué requisitos exige la ley para operar como entidad de seguros?', label:'🏛️ Entidades (Ley 20.091)'},
    {cat:'🛡️ Seguros', mode:'query', fuente:'ley_22400_productores_asesores_seguros.htm', q:'¿Qué obligaciones tiene el productor asesor de seguros?', label:'🧑‍💼 Productores (22.400)'},
    {cat:'🛡️ Seguros', mode:'query', fuente:'ssn_rgaa_38708_2014.pdf', q:'¿Qué capital mínimo deben acreditar las entidades aseguradoras?', label:'📊 Capital mínimo (RGAA)'},
    {cat:'🏦 Bancos', mode:'query', fuente:'ley_21526_entidades_financieras.htm', q:'¿Qué entidades pueden operar como bancos según la ley?', label:'🏦 Entidades financieras (21.526)'},
    {cat:'🏦 Bancos', mode:'query', fuente:'ley_24144_carta_organica_bcra.htm', q:'¿Qué funciones tiene el Banco Central según su Carta Orgánica?', label:'🏛️ Carta Orgánica BCRA (24.144)'},
    {cat:'🏦 Bancos', mode:'query', fuente:'ley_25065_tarjetas_credito.htm', q:'¿Qué debe contener el resumen mensual de la tarjeta de crédito?', label:'💳 Tarjetas (Ley 25.065)'},
    {cat:'🏦 Bancos', mode:'query', fuente:'bcra_cajas_credito_cooperativas.pdf', q:'¿Qué requisitos exige el BCRA para autorizar una caja de crédito cooperativa?', label:'🤝 Cajas de crédito coop. (Ley 26.173)'},
    {cat:'🏦 Bancos', mode:'query', fuente:'bcra_cajas_credito_cooperativas.pdf', q:'¿Qué exigencia de capital mínimo establece el BCRA para una caja de crédito cooperativa?', label:'💵 Capital mínimo (cajas de crédito)'},
    {cat:'📲 Fintech / Pagos', mode:'query', fuente:'bcra_psp_proveedores_servicios_pago.pdf', q:'¿Qué es un proveedor de servicios de pago?', label:'📲 PSP / Fintech (BCRA)'},
    {cat:'📲 Fintech / Pagos', mode:'query', fuente:'bcra_psp_proveedores_servicios_pago.pdf', q:'¿Cómo deben resguardarse los fondos de los clientes en las cuentas de pago?', label:'🔐 Fondos de clientes (BCRA)'},
    {cat:'🕵️ Compliance / PLA-FT', mode:'query', fuente:'ley_25246_lavado_activos.htm', q:'¿Quiénes son sujetos obligados a informar a la UIF?', label:'🕵️ Sujetos obligados (25.246)'},
    {cat:'🕵️ Compliance / PLA-FT', mode:'query', fuente:'ley_27401_resp_penal_pers_juridicas.htm', q:'¿Qué debe contener un programa de integridad?', label:'✅ Integridad (Ley 27.401)'},
    {cat:'🕵️ Compliance / PLA-FT', mode:'query', fuente:'uif_126_2023_plaft_seguros.htm', q:'¿Qué obligaciones de prevención de lavado tiene el sector asegurador?', label:'🛡️ PLA/FT seguros (UIF 126/2023)'},
    {cat:'🕵️ Compliance / PLA-FT', mode:'query', q:'¿Qué pena prevé el Código Penal por el delito de estafa?', label:'🚫 Trampa: Código Penal (abstiene)'},
    {cat:'🧉 Agro / Yerba', mode:'query', fuente:'ley_25564_inym.htm', q:'¿Cuál es el objeto del Instituto Nacional de la Yerba Mate?', label:'🧉 INYM (Ley 25.564)'},
    {cat:'🧉 Agro / Yerba', mode:'query', fuente:'protocolo_calidad_yerba_mate.htm', q:'¿Qué parámetros de calidad debe cumplir la yerba mate?', label:'🌿 Calidad (Protocolo)'},
    {cat:'🧉 Agro / Yerba', mode:'query', fuente:'senasa_res_conjunta_5_2018_bpa.htm', q:'¿Qué exigen las buenas prácticas agrícolas obligatorias?', label:'🚜 BPA (SENASA 5/2018)'},
    {cat:'🧉 Agro / Yerba', mode:'query', fuente:'caa_cap_xv_yerba_mate.pdf', q:'¿Qué se entiende por yerba mate según el Código Alimentario?', label:'📖 Yerba (CAA art. 1193)'},
    {cat:'🧉 Agro / Yerba', mode:'query', fuente:'caa_cap_v_rotulacion.pdf', q:'¿Qué información obligatoria debe contener el rótulo de un alimento envasado?', label:'🏷️ Rotulación (CAA Cap. V)'},
    {cat:'🧉 Agro / Yerba', mode:'query', fuente:'caa_cap_v_rotulacion.pdf', q:'¿Cómo debe declararse la lista de ingredientes de un alimento?', label:'📋 Ingredientes (CAA Cap. V)'},
    {cat:'🔐 Datos personales', mode:'query', q:'¿Qué son los datos sensibles según la ley?', label:'🔐 Datos sensibles (25.326)'},
    {cat:'🔐 Datos personales', mode:'query', q:'¿Qué derechos tiene el titular de los datos personales?', label:'👤 Derechos del titular'},
    {cat:'🔐 Datos personales', mode:'query', fuente:'decreto_1558_2001_regl_datos.htm', q:'¿Qué establece la reglamentación sobre el consentimiento para el tratamiento de datos?', label:'⚙️ Reglamentación (Decreto 1558/2001)'},
    {cat:'🔐 Datos personales', mode:'query', fuente:'aaip_res_126_2024_datos_sanciones.htm', q:'¿Cómo se gradúan las sanciones por infracciones a la ley de protección de datos?', label:'⚖️ Sanciones (AAIP 126/2024)'},
    {cat:'📋 Administrativo', mode:'query', q:'¿Qué requisitos esenciales tiene un acto administrativo?', label:'📋 Acto administrativo'},
    {cat:'👷 Laboral', mode:'query', q:'¿Qué es el contrato de trabajo?', label:'👷 Contrato de trabajo'},
    {cat:'🧾 Tributario', mode:'query', q:'¿Qué es la determinación de oficio de un impuesto?', label:'🧾 Determinación de oficio'},
    {cat:'🏛️ Constituciones', mode:'query', fuente:'constitucion_buenos_aires.pdf', q:'¿Qué establece esta Constitución sobre el gobernador?', label:'🏙️ Buenos Aires'},
    {cat:'🏛️ Constituciones', mode:'query', fuente:'constitucion_cordoba.pdf', q:'¿Qué establece esta Constitución sobre el gobernador?', label:'🌆 Córdoba'},
    {cat:'🏛️ Constituciones', mode:'query', fuente:'constitucion_misiones.pdf', q:'¿Qué establece esta Constitución sobre el gobernador?', label:'📍 Misiones'},
    {cat:'🏛️ Constituciones', mode:'query', fuente:'constitucion_caba.pdf', q:'¿Qué derechos reconoce esta Constitución?', label:'🏙️ CABA'},
    {cat:'🔎 Auditar', mode:'search', q:'datos sensibles', label:'🔎 datos sensibles'},
    {cat:'🔎 Auditar', mode:'search', q:'asamblea', label:'🔎 asamblea'},
    {cat:'🔎 Auditar', mode:'search', q:'seguro', label:'🔎 seguro'},
    {cat:'🔎 Auditar', mode:'search', q:'banco', label:'🔎 banco'},
    {cat:'🔎 Auditar', mode:'search', q:'lavado de activos', label:'🔎 lavado de activos'},
    {cat:'🔎 Auditar', mode:'search', q:'yerba mate', label:'🔎 yerba mate'},
    {cat:'📝 Resumir', mode:'summary', q:'protección de datos personales', label:'📝 protección de datos'},
    {cat:'📝 Resumir', mode:'summary', q:'régimen de las cooperativas', label:'📝 régimen cooperativo'},
    {cat:'📝 Resumir', mode:'summary', q:'régimen de las entidades financieras', label:'📝 entidades financieras'},
    {cat:'📝 Resumir', mode:'summary', fuente:'ley_25246_lavado_activos.htm', q:'¿qué es el delito de lavado de activos?', label:'📝 lavado de activos'},
    {cat:'📝 Resumir', mode:'summary', q:'defensa del consumidor', label:'📝 defensa del consumidor'}
  ];
  function renderInto(box, cats, title){
    if(!box) return;
    var groups = {};
    EXAMPLES.forEach(function(ex,i){ (groups[ex.cat]=groups[ex.cat]||[]).push(i); });
    var h = title ? '<div class="ex-title">'+title+'</div>' : '';
    cats.forEach(function(cat){
      var g = groups[cat]; if(!g) return;
      h += '<div class="ex-group"><span class="ex-lab">'+cat+'</span><span class="ex-chips">';
      g.forEach(function(i){ h += '<button class="ex-chip" type="button" data-i="'+i+'">'+esc(EXAMPLES[i].label)+'</button>'; });
      h += '</span></div>';
    });
    box.innerHTML = h;
  }
  function renderExamples(){
    // Áreas (las MISMAS que Documentos) repartidas: verticales + compliance a la
    // IZQUIERDA; base nacional + Auditar/Resumir a la DERECHA. Cada panel = 2 columnas.
    renderInto($('#examples-left'),
      ['📂 Cooperativas y mutuales','🛡️ Seguros','🏦 Bancos','📲 Fintech / Pagos','🕵️ Compliance / PLA-FT','🧉 Agro / Yerba'], '');
    var r = $('#examples-right'); if(!r) return;
    renderInto(r,
      ['🔐 Datos personales','📋 Administrativo','👷 Laboral','🧾 Tributario','🏛️ Constituciones','🔎 Auditar','📝 Resumir'], '');
    r.innerHTML += '<div class="ex-group"><span class="ex-lab">Más</span><span class="ex-chips">'
       + '<a class="ex-chip" href="/comparar">📑 Comparar versiones</a>'
       + '<a class="ex-chip" href="/documentos">📁 Cargar documentos</a></span></div>';
  }

  if(token){ $('#whoami').textContent = user; show('chat'); } else { show('login'); }

  $('#login-form').addEventListener('submit', async function(e){
    e.preventDefault();
    var btn=$('#login-btn'); btn.disabled=true; $('#login-error').textContent='';
    try{
      var r = await fetch('/login',{method:'POST',headers:{'Content-Type':'application/json'},
        body: JSON.stringify({usuario:$('#usuario').value, password:$('#password').value})});
      var d = await r.json().catch(function(){return {};});
      if(!r.ok){ throw new Error(d.detail || 'No se pudo ingresar'); }
      token = d.access_token; user = $('#usuario').value;
      sessionStorage.setItem('rag_token', token); sessionStorage.setItem('rag_user', user);
      $('#whoami').textContent = user; $('#pregunta').focus(); show('chat'); loadScope();
    }catch(err){ $('#login-error').textContent = err.message; }
    finally{ btn.disabled=false; }
  });

  $('#logout').addEventListener('click', function(){
    token=''; user=''; convHistory=[]; sessionStorage.removeItem('rag_token'); sessionStorage.removeItem('rag_user');
    $('#answer').innerHTML=''; $('#usuario').value=''; $('#password').value=''; show('login');
  });

  // Descarga la Prueba de Control de Calidad (reporte de confiabilidad). Fetch autenticado
  // (admin o consultor) → blob → descarga. Un 403 avisa que el rol no tiene acceso.
  $('#btn-calidad').addEventListener('click', function(){
    if(!token){ return; }
    var btn = $('#btn-calidad'); var prev = btn.textContent; btn.textContent = '⏳ Generando…';
    fetch('/confiabilidad?formato=pdf', {headers:{'Authorization':'Bearer '+token}}).then(function(r){
      if(r.status === 403){ throw new Error('Tu rol no puede generar el reporte (requiere admin o consultor).'); }
      if(!r.ok){ throw new Error('No se pudo generar el reporte ('+r.status+').'); }
      return r.blob();
    }).then(function(blob){
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a'); a.href = url; a.download = 'reporte_confiabilidad.pdf';
      document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
    }).catch(function(e){ alert(e.message || 'Error generando el reporte.'); })
      .finally(function(){ btn.textContent = prev; });
  });

  // Modos: 'query' (responde+cita) · 'search' (lista menciones) · 'summary' (resumen)
  var mode = 'query';
  var convHistory = [];  // memoria conversacional (solo modo Consultar)
  var currentAborter = null;  // AbortController del stream en curso (botón Detener)
  var currentQ = '';          // última consulta (para Copiar/Exportar en todos los modos)

  // Markup de Copiar/Exportar (resaltados). Se insertan AL LADO de las citas, en el
  // encabezado de "Fuentes citadas". render()/renderSearch() los embeben ahí.
  function toolsButtons(){
    return '<button class="tool-btn tool-hl" id="copy-btn" type="button">📋 Copiar</button>'
         + '<button class="tool-btn tool-hl" id="export-btn" type="button">📄 Exportar (.docx)</button>'
         + '<span id="fb-wrap" style="margin-left:auto;display:flex;gap:6px;align-items:center">'
         + '<span class="muted" style="font-size:.8em">¿Te sirvió?</span>'
         + '<button class="tool-btn" id="fb-up" type="button" title="Respuesta útil">👍</button>'
         + '<button class="tool-btn" id="fb-down" type="button" title="Respuesta no útil">👎</button></span>';
  }
  // Cablea Copiar/Exportar — en TODAS las operaciones (consulta, resumen, búsqueda).
  // Si no hay citas (abstención), crea una fila al pie como fallback.
  function attachTools(pregunta, texto, fuentes){
    if(!texto) return;
    if(!$('#copy-btn')){
      var div = document.createElement('div');
      div.className = 'ans-tools ans-tools-foot';
      div.innerHTML = toolsButtons();
      $('#answer').appendChild(div);
    }
    $('#copy-btn').addEventListener('click', function(){
      navigator.clipboard.writeText(texto).then(function(){
        var cb=$('#copy-btn'); cb.textContent='✓ Copiado'; setTimeout(function(){ cb.textContent='📋 Copiar'; }, 1500);
      });
    });
    $('#export-btn').addEventListener('click', function(){ exportDocx($('#export-btn'), pregunta||'', texto, fuentes||[]); });
    // Feedback 👍/👎: señal de calidad (no re-consulta el LLM). Un voto cierra el widget.
    var up=$('#fb-up'), down=$('#fb-down');
    function vota(voto, btn){
      fetch('/feedback',{method:'POST',
        headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
        body: JSON.stringify({voto:voto, pregunta:pregunta||'', respuesta:texto||'',
          fuentes:(fuentes||[]).map(function(f){ return f.documento||''; })})}).catch(function(){});
      var w=$('#fb-wrap'); if(w) w.innerHTML='<span class="muted" style="font-size:.8em">'+(voto==='up'?'👍':'👎')+' ¡Gracias por tu feedback!</span>';
    }
    if(up) up.addEventListener('click', function(){ vota('up', up); });
    if(down) down.addEventListener('click', function(){ vota('down', down); });
  }

  // Botón Detener: aborta el stream en curso (el server limpia el slot al desconectar).
  $('#stop-btn').addEventListener('click', function(){ if(currentAborter){ currentAborter.abort(); } });

  // Fuentes expandibles + copiar cita (delegado; #answer no se reemplaza, solo su contenido).
  $('#answer').addEventListener('click', function(e){
    // Copiar cita de una fuente puntual (formato estándar para pegar en un informe).
    var cb = e.target.closest ? e.target.closest('.cita-btn') : null;
    if(cb){
      var cita = '(Fuente: '+cb.getAttribute('data-doc')+', pág. '+cb.getAttribute('data-pag')+')';
      navigator.clipboard.writeText(cita).then(function(){
        var o=cb.textContent; cb.textContent='✓ copiada'; setTimeout(function(){ cb.textContent=o; }, 1200);
      });
      return;
    }
    // No togglear la card entera (expandir/colapsar el fragmento citado) cuando el
    // click abre/cierra el detalle de "¿por qué esta fuente?" — son dos affordances
    // independientes superpuestas en la misma tarjeta.
    if(e.target.closest && e.target.closest('.src-why')) return;
    var card = e.target.closest ? e.target.closest('.src.expandable') : null;
    if(!card) return;
    card.classList.toggle('open');
    var m = card.querySelector('.src-more');
    if(m){ m.textContent = card.classList.contains('open') ? 'ver menos ▴' : 'ver más ▾'; }
  });

  // Showcase de un click: setea el modo, llena la pregunta y la ejecuta.
  function onExampleClick(e){
    var b = e.target.closest ? e.target.closest('.ex-chip[data-i]') : null;
    if(!b) return;
    var ex = EXAMPLES[+b.getAttribute('data-i')];
    setMode(ex.mode);
    // Un showcase es una demo ENLATADA, no una continuación del hilo: reseteamos la
    // memoria conversacional. Sin esto, el `historial` no-vacío hace que el stream
    // SALTEE el cache (rag.answer_question_stream sólo cachea si `not history`) → el
    // showcase, aunque esté prewarmeado, regenera 15s en vez de servirse instantáneo.
    convHistory = [];
    // Acota la consulta al documento del showcase (clave en provinciales: sin scope,
    // "¿gobernador de Córdoba?" mezcla con otras provincias y cita la equivocada).
    var sc = $('#scope'); if(sc) sc.value = ex.fuente || '';
    $('#pregunta').value = ex.q;
    if($('#chat-form').requestSubmit){ $('#chat-form').requestSubmit(); } else { $('#ask-btn').click(); }
  }
  // Showcases distribuidos en dos sidebars (izq/der): enganchar el click en ambos.
  ['#examples-left','#examples-right'].forEach(function(sel){
    var el = $(sel); if(el) el.addEventListener('click', onExampleClick);
  });
  renderExamples();

  // Selector "Consultar en:" — acota la consulta a un documento (agrupado por nivel)
  // o a un ÁREA TEMÁTICA (materia). Las opciones de materia usan value "materia:<x>".
  function loadScope(){
    var sel = $('#scope'); if(!sel || !token) return;
    fetch('/documents/detailed',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
      return r.ok ? r.json() : null;
    }).then(function(d){
      if(!d) return;
      var docs = d.documentos || [], groups = {}, mats = {};
      docs.forEach(function(x){
        (groups[x.nivel]=groups[x.nivel]||[]).push(x);  // objeto completo (necesito provincia/municipio)
        var m = x.materia || 'general';
        if(m && m !== 'general') mats[m] = (mats[m]||0) + 1;
      });
      var order = ['nacional','provincial','municipal','otro'];
      var lbl = {nacional:'Nacional', provincial:'Provincial', municipal:'Municipal', otro:'Otro'};
      var h = '<option value="">Todos los documentos</option>';
      // Áreas temáticas primero (lo que pide un abogado: "todo lo laboral").
      var matNames = Object.keys(mats).sort();
      if(matNames.length){
        h += '<optgroup label="Por área temática">'
          + matNames.map(function(m){
              var cap = m.charAt(0).toUpperCase()+m.slice(1);
              return '<option value="materia:'+esc(m)+'">📂 '+esc(cap)+' ('+mats[m]+')</option>';
            }).join('') + '</optgroup>';
      }
      function opts(items){ return items.map(function(x){ return '<option value="'+esc(x.documento)+'">'+esc(x.documento)+'</option>'; }).join(''); }
      order.forEach(function(niv){ var g=groups[niv]; if(!g) return;
        if(niv==='provincial' || niv==='municipal'){
          // HTML no anida optgroups → un optgroup por subcategoría con label "Nivel · Prov · Muni".
          var sub = {};
          g.forEach(function(x){
            // El label SOLO incluye las partes geográficas cargadas (sin "sin provincia").
            var parts = [lbl[niv]||niv];
            var prov = (x.provincia||'').trim(), muni = (x.municipio||'').trim();
            if(prov) parts.push(prov);
            if(niv==='municipal' && muni) parts.push(muni);
            var label = parts.join(' · ');
            (sub[label]=sub[label]||[]).push(x);
          });
          Object.keys(sub).sort().forEach(function(label){
            h += '<optgroup label="'+esc(label)+'">'+opts(sub[label])+'</optgroup>';
          });
        } else {
          h += '<optgroup label="'+(lbl[niv]||niv)+'">'+opts(g)+'</optgroup>';
        }
      });
      sel.innerHTML = h;
    }).catch(function(){});
  }
  // Traduce el scope (fuente|materia) + el filtro de derogadas a campos del request.
  function scopeFields(){
    var f = {};
    var v = ($('#scope') && $('#scope').value) || '';
    if(v.indexOf('materia:') === 0) f.materia = v.slice(8);
    else if(v) f.fuente = v;
    var ed = $('#excl-derog'); if(ed && ed.checked) f.excluir_derogadas = true;
    return f;
  }
  loadScope();
  var MODES = {
    query:   {btn:'mode-query',   ask:'Consultar', label:'Tu pregunta', kind:'btn',
              ph:'Ej.: ¿Qué derechos asegura el Artículo 14 bis de la Constitución Nacional?',
              hint:'Responde sólo con la normativa cargada, citando la fuente. Recuerda el hilo de la conversación.'},
    search:  {btn:'mode-search',  ask:'Auditar',   label:'Término a auditar', kind:'link',
              ph:'Ej.: datos +sensibles -penal banc*',
              hint:'Verificación literal: lista menciones de las PALABRAS EXACTAS que escribas (no interpreta preguntas). +obligatoria · -excluir · palabra* (prefijo). Reconoce siglas de organismos (AAIP, INAES, BCRA…) ↔ nombre completo. ¿Tenés una pregunta o duda? Usá Consultar.'},
    summary: {btn:'mode-summary', ask:'Resumir',   label:'Tema a resumir', kind:'link',
              ph:'Ej.: protección de datos personales',
              hint:'Resume el tema citando las fuentes; se abstiene si no hay contexto.'}
  };
  function setMode(m){
    mode = m;
    for(var k in MODES){
      var active = (k===m);
      $('#'+MODES[k].btn).className = (MODES[k].kind==='link')
        ? ('mode-link'+(active?' active':''))
        : ('btn '+(active?'primary':'ghost'));
    }
    $('#ask-btn').textContent = MODES[m].ask;
    $('#campo-label').textContent = MODES[m].label;
    $('#pregunta').placeholder = MODES[m].ph;
    $('#modo-hint').textContent = MODES[m].hint;
    var sr = $('#scope-row'); if(sr){ sr.style.display = (m==='query') ? 'flex' : 'none'; }  // acotar solo en Consultar
    var scEl = $('#scope'); if(scEl && m!=='query') scEl.value='';  // no arrastrar scope viejo a resumen/búsqueda (el showcase lo re-setea después)
    $('#answer').innerHTML='';
  }
  Object.keys(MODES).forEach(function(k){
    $('#'+MODES[k].btn).addEventListener('click', function(){ setMode(k); });
  });

  // --- Historial de consultas (localStorage, por navegador): re-ejecutar con 1 click ---
  var HIST_KEY='rag_hist';
  function getHist(){ try{ return JSON.parse(localStorage.getItem(HIST_KEY)||'[]'); }catch(e){ return []; } }
  function saveHistory(q){
    q=(q||'').trim(); if(!q) return;
    var h=getHist().filter(function(x){ return x!==q; }); h.unshift(q); h=h.slice(0,8);
    try{ localStorage.setItem(HIST_KEY, JSON.stringify(h)); }catch(e){}
    renderHistory();
  }
  function renderHistory(){
    var el=$('#historial'); if(!el) return;
    var h=getHist();
    if(!h.length){ el.innerHTML=''; return; }
    el.innerHTML='<span class="muted" style="font-size:.8em;margin-right:6px">🕘 Recientes:</span>'
      + h.map(function(q){ return '<button class="hist-chip" type="button" data-q="'+esc(q)+'">'+esc(q.length>52?q.slice(0,52)+'…':q)+'</button>'; }).join('')
      + '<button class="hist-chip hist-clear" type="button" title="Borrar historial">✕</button>';
  }
  $('#historial').addEventListener('click', function(e){
    var c=e.target.closest ? e.target.closest('.hist-chip') : null; if(!c) return;
    if(c.classList.contains('hist-clear')){ try{ localStorage.removeItem(HIST_KEY); }catch(e2){} renderHistory(); return; }
    var q=c.getAttribute('data-q'); if(!q) return;
    setMode('query'); convHistory=[]; var sc=$('#scope'); if(sc) sc.value='';
    $('#pregunta').value=q;
    if($('#chat-form').requestSubmit){ $('#chat-form').requestSubmit(); } else { $('#ask-btn').click(); }
  });
  renderHistory();

  $('#chat-form').addEventListener('submit', async function(e){
    e.preventDefault();
    var q = $('#pregunta').value.trim(); if(!q) return;
    currentQ = q;
    if(mode==='query'){ saveHistory(q); }   // solo consultas al historial
    var btn=$('#ask-btn'); btn.disabled=true;
    var url = mode==='search' ? '/search' : (mode==='summary' ? '/summarize' : '/query');
    var body;
    if(mode==='search') body = {consulta:q, limite:50};
    else if(mode==='summary'){ body = {pregunta:q}; var sf=scopeFields(); if(sf.fuente) body.fuente=sf.fuente; }  // acota el resumen al doc del showcase
    else body = {pregunta:q, historial:convHistory.slice(-4)};
    var lmsg = mode==='search' ? 'Buscando en el corpus…'
      : (mode==='summary' ? 'Resumiendo…' : 'Consultando la normativa…');
    $('#answer').innerHTML='<div class="loading"><span class="dots"><i></i><i></i><i></i></span><span id="load-msg">'+lmsg+'</span></div>';
    startCycler(mode);
    try{
      if(mode==='query'){
        await streamQuery(q);          // SSE: el texto aparece a medida que se genera
        convHistory.push(q);
      }else{
        var r = await fetch(url,{method:'POST',
          headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
          body: JSON.stringify(body)});
        if(r.status===401){ throw new Error('__expired__'); }
        var d = await r.json().catch(function(){return {};});
        if(!r.ok){ throw new Error(d.detail || ('Error '+r.status)); }
        if(mode==='search'){ renderSearch(d); } else { render(d); }
      }
    }catch(err){
      if(err.message==='__expired__'){
        token=''; sessionStorage.removeItem('rag_token');
        $('#answer').innerHTML=''; show('login');
        $('#login-error').textContent='La sesión venció. Ingresá de nuevo.';
      }else{
        $('#answer').innerHTML='<div class="err">'+esc(err.message)+'</div>';
      }
    }finally{ btn.disabled=false; $('#stop-btn').style.display='none'; currentAborter=null; clearInterval(loadTimer); loadTimer=null; }
  });

  // Cicla el mensaje de carga por las etapas reales del pipeline (retrieval →
  // generación). Se auto-limpia cuando #load-msg desaparece (primer token / render).
  var loadTimer=null;
  function startCycler(kind){
    clearInterval(loadTimer);
    var msgs = kind==='search' ? ['Buscando en el corpus…','Recopilando menciones…','Ordenando resultados…']
      : (kind==='summary' ? ['Resumiendo…','Analizando el documento…','Redactando…']
      : ['Buscando en el corpus…','Analizando la normativa…','Redactando la respuesta…']);
    var i=0;
    loadTimer=setInterval(function(){
      var el=document.getElementById('load-msg');
      if(!el){ clearInterval(loadTimer); loadTimer=null; return; }
      i=(i+1)%msgs.length; el.textContent=msgs[i];
    }, 2000);
  }

  // Modo Consultar: consume el stream SSE de /query/stream y pinta el texto a
  // medida que llega; al cerrar (evento 'done') re-renderiza con abstención/fuentes.
  async function streamQuery(q){
    currentAborter = new AbortController();
    var r = await fetch('/query/stream',{method:'POST',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify(Object.assign({pregunta:q, historial:convHistory.slice(-4)}, scopeFields())), signal: currentAborter.signal});
    if(r.status===401){ throw new Error('__expired__'); }
    if(!r.ok){ var e=await r.json().catch(function(){return {};}); throw new Error(e.detail || ('Error '+r.status)); }
    $('#answer').innerHTML = '<div class="resp" id="resp-box"><div class="loading"><span class="dots"><i></i><i></i><i></i></span><span id="load-msg">Consultando la normativa…</span></div></div>';
    startCycler('query');
    $('#stop-btn').style.display = '';            // habilitar "Detener" durante el stream
    var box = $('#resp-box');
    var reader = r.body.getReader(), dec = new TextDecoder();
    var buf='', acc='', started=false, done=null;
    while(true){
      var ch;
      try{ ch = await reader.read(); }
      catch(e){ if(e.name==='AbortError'){ break; } throw e; }   // Detener = corte limpio
      if(ch.done) break;
      buf += dec.decode(ch.value, {stream:true});
      var parts = buf.split('\n\n'); buf = parts.pop();   // último trozo puede quedar incompleto
      for(var i=0;i<parts.length;i++){
        var ix = parts[i].indexOf('data: '); if(ix<0) continue;
        var ev; try{ ev = JSON.parse(parts[i].slice(ix+6)); }catch(e){ continue; }
        if(ev.error){ throw new Error(ev.error); }
        if(typeof ev.delta==='string'){
          if(!started){ started=true; }
          acc += ev.delta; box.innerHTML = mdToHtml(acc);   // Markdown en vivo (XSS-safe)
        }
        if(ev.done){ done = ev; }
      }
    }
    finishQuery(done, acc, q);
  }

  // Exporta la consulta + respuesta + fuentes a un .docx (para el expediente).
  function exportDocx(btn, pregunta, respuesta, fuentes){
    btn.disabled = true; var prev = btn.textContent; btn.textContent = 'Generando…';
    fetch('/export',{method:'POST',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify({pregunta:pregunta, respuesta:respuesta, fuentes:fuentes||[]})})
      .then(function(r){ if(!r.ok) throw new Error('export'); return r.blob(); })
      .then(function(blob){
        var url = URL.createObjectURL(blob);
        var a = document.createElement('a'); a.href = url; a.download = 'consulta-normativa.docx';
        document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
        btn.textContent = '✓ Descargado'; setTimeout(function(){ btn.textContent = prev; }, 1500);
      }).catch(function(){ btn.textContent = '✗ error'; setTimeout(function(){ btn.textContent = prev; }, 1500); })
      .finally(function(){ btn.disabled = false; });
  }

  // Deduplica fuentes por documento+página: la recuperación (top_k) trae varios
  // chunks del MISMO doc/página; listarlos como fuentes separadas (1,2,3,4 = misma
  // ley) confunde y rompe la coherencia con las citas inline. Una fuente = doc+página.
  function dedupeFuentes(fs){
    if(!fs || !fs.length) return [];
    var seen={}, out=[];
    for(var i=0;i<fs.length;i++){
      var k=(fs[i].documento||'')+'|'+(fs[i].pagina);
      if(seen[k]) continue;
      seen[k]=1; out.push(fs[i]);
    }
    return out;
  }
  function finishQuery(done, acc, pregunta){
    done = done || {abstuvo:false, fuentes:[]};
    done.fuentes = dedupeFuentes(done.fuentes);
    if(done.abstuvo){
      $('#answer').innerHTML = '<div class="abst">⚠️ El sistema se <strong>abstuvo</strong>: no encontró el dato en la normativa cargada. <strong>No inventa.</strong></div>';
      return;
    }
    var html='';
    // Alerta de vigencia: si alguna fuente citada NO está vigente, avisar arriba.
    var noVig = (done.fuentes||[]).filter(function(f){ return f.vigencia && f.vigencia!=='vigente'; });
    if(noVig.length){
      var der = noVig.some(function(f){ return f.vigencia==='derogada'; });
      html += '<div class="warn">⚠️ <strong>Atención:</strong> esta respuesta cita normativa '
            + (der?'<strong>DEROGADA</strong>':'<strong>MODIFICADA</strong>')
            + '. Verificá la versión vigente antes de usarla.</div>';
    }
    html += '<div class="resp">'+linkCitations(mdToHtml(acc), done.fuentes)+'</div>';
    html += '<div class="ans-tools ans-tools-top">'+toolsButtons()+'</div>';
    html += refsLine(done.fuentes);
    if(done.fuentes && done.fuentes.length){
      html += '<div class="src-title">Fuentes citadas ('+done.fuentes.length+')</div>';
      for(var i=0;i<done.fuentes.length;i++){ var f=done.fuentes[i]; html += srcCard(i+1, f.documento, f.pagina, f.texto, f.vigencia, f.razon); }
    }
    $('#answer').innerHTML = html;
    attributeCitations($('#answer').querySelector('.resp'), done.fuentes);
    attachTools(pregunta, acc, done.fuentes);
  }

  function renderSearch(d){
    var n = d.total || (d.resultados ? d.resultados.length : 0);
    var nota = d.nota ? '<div class="abst">ℹ️ '+esc(d.nota)+'</div>' : '';
    if(!n){ $('#answer').innerHTML = nota || '<div class="abst">Sin menciones del término en el corpus.</div>'; return; }
    var pd = d.por_documento || {}, pa = d.por_articulo || {};
    var html = nota + '<div class="ans-tools ans-tools-top">'+toolsButtons()+'</div>'
             + '<div class="src-title">'+n+' coincidencia(s) en '+Object.keys(pd).length+' documento(s) · por artículo:</div>';
    var keys = Object.keys(pa).sort(function(a,b){ return pa[b]-pa[a]; });
    for(var i=0;i<keys.length;i++){ html += '<div class="muted" style="margin:2px 0">• '+esc(keys[i])+': '+pa[keys[i]]+'</div>'; }
    var rs = d.resultados || [];
    for(var j=0;j<rs.length;j++){ var f=rs[j]; html += srcCard(j+1, f.documento, f.pagina, f.texto); }
    $('#answer').innerHTML = html;
    var txt='Búsqueda: "'+(currentQ||'')+'" — '+n+' coincidencia(s)';
    for(var k=0;k<rs.length;k++){ txt += '\n\n• '+(rs[k].documento||'')+' (pág. '+rs[k].pagina+'): '+(rs[k].texto||''); }
    attachTools(currentQ, txt, rs);
  }

  function render(d){
    var html='';
    if(d.abstuvo){ html += '<div class="abst">⚠️ El sistema se <strong>abstuvo</strong>: no encontró el dato en la normativa cargada.</div>'; }
    html += '<div class="resp">'+linkCitations(mdToHtml(d.respuesta||''), d.fuentes)+'</div>';
    html += refsLine(d.fuentes);
    if(d.fuentes && d.fuentes.length){
      html += '<div class="src-title">Fuentes citadas ('+d.fuentes.length+')</div>';
      for(var i=0;i<d.fuentes.length;i++){ var f=d.fuentes[i]; html += srcCard(i+1, f.documento, f.pagina, f.texto, f.vigencia, f.razon); }
    }
    $('#answer').innerHTML = html;
    attributeCitations($('#answer').querySelector('.resp'), d.fuentes);
    if(!d.abstuvo) attachTools(currentQ, d.respuesta||'', d.fuentes);
  }
})();
"""


@router.get("/app.js", include_in_schema=False)
def app_js() -> Response:
    return Response(_APP_JS, media_type="application/javascript")


# --- Dashboard de uso (admin) ------------------------------------------------
@router.get("/dashboard", include_in_schema=False)
def dashboard_page() -> HTMLResponse:
    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">Panel de uso</strong></div>
   <a class="btn ghost" href="/app">← Volver</a></div>
 <div id="dash"><div class="card"><div class="loading">Cargando métricas…</div></div></div>
 <script src="/dashboard.js"></script>"""
    return HTMLResponse(_page("Panel de uso — Digesto IA", body, wide=True))


_DASH_JS = r"""
(function(){
  var token = sessionStorage.getItem('rag_token') || '';
  if(!token){ location.href='/app'; return; }
  var dash = document.getElementById('dash');
  function esc(s){ return (''+s).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function bars(items){
    items = items || [];
    if(!items.length) return '<p class="muted">Sin datos todavía.</p>';
    var max = 1; for(var i=0;i<items.length;i++){ if(items[i][1]>max) max=items[i][1]; }
    var h='';
    for(var i=0;i<items.length;i++){ var k=items[i][0], v=items[i][1];
      h += '<div class="bar-row"><span class="bar-lab" title="'+esc(k)+'">'+esc(k)+'</span>'
        +  '<span class="bar-track"><span class="bar-fill" style="width:'+Math.round(v/max*100)+'%"></span></span>'
        +  '<span class="bar-val">'+v+'</span></div>';
    }
    return h;
  }
  function section(t, items){ return '<h2>'+t+'</h2>'+bars(items); }
  fetch('/stats',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
    if(r.status===401){ sessionStorage.removeItem('rag_token'); location.href='/app'; return null; }
    if(r.status===403){ dash.innerHTML='<div class="card"><div class="abst">Necesitás rol <b>admin</b> para ver el panel. Ingresá como <code>admin.demo</code>.</div></div>'; return null; }
    if(!r.ok){ throw new Error('error'); }
    return r.json();
  }).then(function(d){
    if(!d) return;
    var kpi = '<div class="kpis">'
      + '<div class="kpi"><div class="n">'+d.total+'</div><div class="t">Consultas totales</div></div>'
      + '<div class="kpi"><div class="n">'+d.consultas+'</div><div class="t">Preguntas</div></div>'
      + '<div class="kpi"><div class="n">'+d.busquedas+'</div><div class="t">Búsquedas</div></div>'
      + '<div class="kpi"><div class="n">'+d.tasa_abstencion+'%</div><div class="t">Abstención</div></div>'
      + '</div>';
    dash.innerHTML = '<div class="card">'+kpi
      + section('Actividad por día', d.por_dia)
      + section('Por rol', d.por_rol)
      + section('Por usuario', d.por_usuario)
      + section('Documentos más citados', d.top_documentos)
      + '<footer>Datos del audit log on-premise (Art. 9). Sin telemetría externa.</footer>'
      + '</div>';
  }).catch(function(){
    dash.innerHTML='<div class="card"><div class="err">No se pudieron cargar las métricas.</div></div>';
  });
})();
"""


@router.get("/dashboard.js", include_in_schema=False)
def dashboard_js() -> Response:
    return Response(_DASH_JS, media_type="application/javascript")


# --- Feed de novedades (cambios normativos + normas no vigentes) -------------
@router.get("/novedades", include_in_schema=False)
def novedades_page() -> HTMLResponse:
    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">📰 Novedades</strong></div>
   <a class="btn ghost" href="/app">← Volver</a></div>
 <p class="sub">Cambios normativos recientes y normas que dejaron de estar vigentes. Para estar al día de un vistazo.</p>
 <div id="nov"><div class="card"><div class="loading">Cargando novedades…</div></div></div>
 <script src="/novedades.js"></script>"""
    return HTMLResponse(_page("Novedades — Digesto IA", body, wide=True))


_NOVEDADES_JS = r"""
(function(){
  var token = sessionStorage.getItem('rag_token') || '';
  if(!token){ location.href='/app'; return; }
  var box = document.getElementById('nov');
  function esc(s){ return (''+s).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  var ACC = {deroga:'derogó a', modifica:'modificó a', reglamenta:'reglamenta a'};
  function cambioRow(c){
    var verbo = ACC[c.accion] || c.accion;
    return '<div class="src"><span class="src-doc">'+esc(c.origen)+' <b>'+esc(verbo)+'</b> '
      + esc(c.destino||c.destino_source||'')+'</span>'
      + '<span class="src-tx muted" style="font-size:.82em">'+esc(c.fecha||'')
      + (c.curador?(' · curó: '+esc(c.curador)):'')+'</span></div>';
  }
  function noVigRow(d){
    return '<div class="src" style="display:flex;justify-content:space-between;gap:12px;align-items:center">'
      + '<span class="src-doc" style="margin:0">'+esc(d.documento)+'</span>'
      + '<span class="badge" style="background:#fee2e2;color:#991b1b">'+esc(d.vigencia)+'</span></div>';
  }
  fetch('/novedades/feed?limite=30',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
    if(r.status===401){ sessionStorage.removeItem('rag_token'); location.href='/app'; return null; }
    if(!r.ok){ throw new Error('error'); }
    return r.json();
  }).then(function(d){
    if(!d) return;
    var h='<div class="card">';
    h += '<h2>🔔 Cambios normativos confirmados</h2>';
    if(d.cambios && d.cambios.length){ h += d.cambios.map(cambioRow).join(''); }
    else { h += '<p class="muted">Todavía no hay cambios confirmados. Aparecen acá cuando un admin confirma una derogación o modificación en 🔗 Relaciones.</p>'; }
    h += '<h2 style="margin-top:22px">⚠️ Normas hoy NO vigentes</h2>';
    if(d.no_vigentes && d.no_vigentes.length){ h += d.no_vigentes.map(noVigRow).join(''); }
    else { h += '<p class="muted">Todas las normas del corpus figuran vigentes.</p>'; }
    h += '<footer>Feed derivado del corpus y las relaciones curadas. On-premise, sin fuentes externas.</footer></div>';
    box.innerHTML = h;
  }).catch(function(){
    box.innerHTML='<div class="card"><div class="err">No se pudieron cargar las novedades.</div></div>';
  });
})();
"""


@router.get("/novedades.js", include_in_schema=False)
def novedades_js() -> Response:
    return Response(_NOVEDADES_JS, media_type="application/javascript")


# --- Comparación de versiones (página) ---------------------------------------
@router.get("/comparar", include_in_schema=False)
def compare_page() -> HTMLResponse:
    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">Comparar versiones</strong></div>
   <a class="btn ghost" href="/app">← Volver</a></div>
 <div class="card">
  <p class="sub">Compará dos documentos <strong>artículo por artículo</strong>. Ideal para
   versiones de una misma norma (ej. reglamento 2023 vs 2024). Diff determinístico, sin IA.</p>
  <div class="row" style="gap:12px;flex-wrap:wrap">
   <div style="flex:1;min-width:200px"><label for="doc-a">Documento A (anterior)</label><select id="doc-a"></select></div>
   <div style="flex:1;min-width:200px"><label for="doc-b">Documento B (nuevo)</label><select id="doc-b"></select></div>
  </div>
  <div class="row" style="margin-top:14px"><button class="btn primary" id="cmp-btn" type="button">Comparar</button></div>
  <div id="cmp-out" style="margin-top:18px"></div>
 </div>
 <script src="/comparar.js"></script>"""
    return HTMLResponse(_page("Comparar versiones — Digesto IA", body))


_CMP_JS = r"""
(function(){
  var token = sessionStorage.getItem('rag_token') || '';
  if(!token){ location.href='/app'; return; }
  var $ = function(s){ return document.querySelector(s); };
  function esc(s){ return (''+s).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function expired(){ sessionStorage.removeItem('rag_token'); location.href='/app'; }

  fetch('/documents/detailed',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
    if(r.status===401){ expired(); return null; }
    return r.json();
  }).then(function(d){
    if(!d) return;
    var docs = d.documentos || [];   // [{documento, nivel}]
    // Selectores AGRUPADOS por jurisdicción (optgroup) → comparás dentro de la
    // misma categoría (nacional con nacional, provincial con provincial, etc.).
    var order = ['nacional','provincial','municipal','otro'];
    var lbl = {nacional:'Nacional', provincial:'Provincial', municipal:'Municipal', otro:'Otro'};
    var groups = {}; docs.forEach(function(x){ (groups[x.nivel]=groups[x.nivel]||[]).push(x); });
    function optList(items){ return items.map(function(x){ return '<option>'+esc(x.documento)+'</option>'; }).join(''); }
    var opts = '';
    order.forEach(function(niv){ var g=groups[niv]; if(!g) return;
      if(niv==='provincial' || niv==='municipal'){
        // HTML no anida optgroups → un optgroup por subcategoría "Nivel · Prov · Muni".
        var sub = {};
        g.forEach(function(x){
          // El label SOLO incluye las partes geográficas cargadas (sin "sin provincia").
          var parts = [lbl[niv]||niv];
          var prov = (x.provincia||'').trim(), muni = (x.municipio||'').trim();
          if(prov) parts.push(prov);
          if(niv==='municipal' && muni) parts.push(muni);
          (sub[parts.join(' · ')]=sub[parts.join(' · ')]||[]).push(x);
        });
        Object.keys(sub).sort().forEach(function(label){
          opts += '<optgroup label="'+esc(label)+'">'+optList(sub[label])+'</optgroup>';
        });
      } else {
        opts += '<optgroup label="'+(lbl[niv]||niv)+'">'+optList(g)+'</optgroup>';
      }
    });
    $('#doc-a').innerHTML = opts; $('#doc-b').innerHTML = opts;
    // Pre-selecciona un par de versiones (2023 vs 2024) para demo de un click.
    var names = docs.map(function(x){ return x.documento; });
    function pick(re){ for(var i=0;i<names.length;i++){ if(re.test(names[i])) return names[i]; } return null; }
    var a = pick(/reglamento.*2023/i) || pick(/2023/);
    var b = pick(/reglamento.*2024/i) || pick(/2024/);
    if(a) $('#doc-a').value = a;
    if(b) $('#doc-b').value = b;
  });

  $('#cmp-btn').addEventListener('click', async function(){
    var a=$('#doc-a').value, b=$('#doc-b').value; if(!a||!b) return;
    var btn=$('#cmp-btn'); btn.disabled=true;
    $('#cmp-out').innerHTML='<div class="loading">Comparando…</div>';
    try{
      var r=await fetch('/compare',{method:'POST',
        headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
        body: JSON.stringify({documento_a:a, documento_b:b})});
      if(r.status===401){ expired(); return; }
      var d=await r.json().catch(function(){return {};});
      if(!r.ok){ throw new Error(d.detail||'Error'); }
      render(d);
    }catch(e){ $('#cmp-out').innerHTML='<div class="err">'+esc(e.message)+'</div>'; }
    finally{ btn.disabled=false; }
  });

  function lst(items){ return (items||[]).map(esc).join(', ') || '—'; }
  function render(d){
    var html='<div class="kpis">'
      + '<div class="kpi"><div class="n">'+d.agregados.length+'</div><div class="t">Nuevos</div></div>'
      + '<div class="kpi"><div class="n">'+d.eliminados.length+'</div><div class="t">Eliminados</div></div>'
      + '<div class="kpi"><div class="n">'+d.modificados.length+'</div><div class="t">Modificados</div></div>'
      + '<div class="kpi"><div class="n">'+d.sin_cambios+'</div><div class="t">Sin cambios</div></div>'
      + '</div>';
    html += '<h2>Artículos nuevos en B</h2><p class="muted">'+lst(d.agregados)+'</p>';
    html += '<h2>Eliminados (estaban en A)</h2><p class="muted">'+lst(d.eliminados)+'</p>';
    if(d.modificados.length){
      html += '<h2>Modificados</h2>';
      for(var i=0;i<d.modificados.length;i++){ var m=d.modificados[i];
        html += '<div class="src"><span class="src-doc">'+esc(m.articulo)+'</span>'
             +  '<span class="src-tx"><b>Antes:</b> '+esc((m.antes||'').slice(0,220))+'…</span>'
             +  '<span class="src-tx"><b>Después:</b> '+esc((m.despues||'').slice(0,220))+'…</span></div>';
      }
    }
    $('#cmp-out').innerHTML = html;
  }
})();
"""


@router.get("/comparar.js", include_in_schema=False)
def compare_js() -> Response:
    return Response(_CMP_JS, media_type="application/javascript")


# --- Gestión de documentos (admin): subir / indexar / borrar ----------------
@router.get("/documentos", include_in_schema=False)
def docs_page() -> HTMLResponse:
    sha = os.environ.get("RAG_GIT_SHA", "dev")  # cache-busting del JS al desplegar
    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">Documentos</strong></div>
   <a class="btn ghost" href="/app">← Volver</a></div>
 <div class="card" style="max-width:none">
  <details style="margin-bottom:14px">
   <summary style="cursor:pointer;font-weight:600;color:#475569">ℹ️ ¿Qué significan los estados? (ayuda)</summary>
   <ul class="muted" style="margin:8px 0 0;padding-left:20px;line-height:1.75;font-size:.92em">
    <li><strong>✅ Vigente</strong>: la norma está en vigor.</li>
    <li><strong>⛔ Derogada</strong>: ya no rige. El sistema lo <strong>aclara al citarla</strong> y podés excluirla de las consultas.</li>
    <li><strong>⚠️ Modificada</strong>: sigue vigente, pero su texto fue cambiado.</li>
    <li><strong>🌐 Base</strong>: la ven todos los organismos · <strong>🔒 Privado</strong>: solo el tuyo.</li>
    <li>Los cambios que hacés en la lista (estado, materia…) <strong>se guardan solos</strong>.</li>
   </ul>
  </details>

  <div class="src-title">Subir un documento</div>
  <p class="sub">PDF, Word, Excel, HTML o TXT — se <strong>indexa automáticamente</strong>. Requiere rol <strong>admin</strong>.</p>
  <div class="row" style="gap:12px;flex-wrap:wrap;align-items:center">
   <input type="file" id="file" accept=".pdf,.docx,.xlsx,.html,.htm,.txt,.md,.csv">
   <select id="up-vis" style="max-width:210px" title="Quién va a ver este documento">
    <option value="privado" selected>🔒 Solo mi organismo</option>
    <option value="base">🌐 Base compartida (todos)</option>
   </select>
   <button class="btn primary" id="up-btn" type="button">Subir e indexar</button>
  </div>
  <details style="margin-top:10px">
   <summary style="cursor:pointer;color:#475569;font-size:.92em">⚙️ Clasificación (opcional) — nivel, vigencia, materia, ubicación</summary>
   <div class="row" style="gap:12px;flex-wrap:wrap;align-items:center;margin-top:10px">
    <select id="up-nivel" style="max-width:160px" title="Jurisdicción de la norma">
     <option value="nacional">🇦🇷 Nacional</option>
     <option value="provincial">🏛️ Provincial</option>
     <option value="municipal">🏢 Municipal</option>
     <option value="otro" selected>📄 Otro</option>
    </select>
    <select id="up-vig" style="max-width:150px" title="Estado de vigencia">
     <option value="vigente" selected>✅ Vigente</option>
     <option value="derogada">⛔ Derogada</option>
     <option value="modificada">⚠️ Modificada</option>
    </select>
    <input id="up-materia" list="mat-list" placeholder="📂 Materia (ej: laboral)" style="max-width:200px" autocomplete="off">
    <input id="up-prov" placeholder="📍 Provincia (prov./munic.)" style="max-width:180px" autocomplete="off">
    <input id="up-muni" placeholder="🏢 Municipio (solo munic.)" style="max-width:180px" autocomplete="off">
    <select id="up-fuente" style="max-width:200px" title="Fuente oficial de la que proviene el documento">
     <option value="" selected>📑 Fuente oficial…</option>
     <option value="boletin_oficial">📜 Boletín Oficial</option>
     <option value="infoleg">⚖️ InfoLeg</option>
     <option value="sitio_organismo">🏛️ Sitio del organismo</option>
     <option value="otro">📄 Otra</option>
    </select>
    <input id="up-fuente-url" placeholder="🔗 URL de la fuente" style="max-width:200px" autocomplete="off">
    <input id="up-anio" placeholder="📅 Año/versión (ej: 2000, t.o. 1998)" style="max-width:200px" autocomplete="off">
   </div>
  </details>
  <datalist id="mat-list">
   <option value="administrativo"></option><option value="laboral"></option>
   <option value="tributario"></option><option value="penal"></option>
   <option value="civil"></option><option value="ambiental"></option>
   <option value="datos personales"></option><option value="contrataciones"></option>
   <option value="presupuesto"></option><option value="constitucional"></option>
   <option value="previsional"></option><option value="municipal"></option>
  </datalist>
  <div class="muted" id="up-msg" style="margin-top:10px;min-height:1.1em"></div>

  <div class="src-title" style="margin-top:18px">Documentos indexados</div>
  <div class="row" style="gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px">
   <input id="doc-search" placeholder="🔎 Buscar por nombre…" style="flex:1;min-width:180px" autocomplete="off">
   <select id="filt-nivel" title="Filtrar por jurisdicción"><option value="">Todos los niveles</option><option value="nacional">🇦🇷 Nacional</option><option value="provincial">🏛️ Provincial</option><option value="municipal">🏢 Municipal</option><option value="otro">📄 Otro</option></select>
   <select id="filt-vig" title="Filtrar por vigencia"><option value="">Toda vigencia</option><option value="vigente">✅ Vigente</option><option value="derogada">⛔ Derogada</option><option value="modificada">⚠️ Modificada</option></select>
   <select id="filt-vis" title="Filtrar por visibilidad"><option value="">Base y privados</option><option value="base">🌐 Solo base</option><option value="privado">🔒 Solo privados</option></select>
   <select id="group-by" title="Agrupar la lista"><option value="nivel">📑 Agrupar: Nivel</option><option value="area">📂 Agrupar: Área temática</option></select>
   <label class="muted" style="display:flex;gap:5px;align-items:center;cursor:pointer" title="Mostrar los controles para editar y borrar"><input type="checkbox" id="edit-mode"> ✏️ Editar</label>
  </div>
  <div id="doc-list"><div class="loading">Cargando…</div></div>
 </div>
 <script src="/documentos.js?v={sha}"></script>"""
    return HTMLResponse(_page("Documentos — Digesto IA", body, wide=True))


_DOCS_JS = r"""
(function(){
  var token = sessionStorage.getItem('rag_token') || '';
  if(!token){ location.href='/app'; return; }
  var $ = function(s){ return document.querySelector(s); };
  function esc(s){ return (''+s).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function expired(){ sessionStorage.removeItem('rag_token'); location.href='/app'; }

  var NIVELES = [['nacional','🇦🇷 Nacional'],['provincial','🏛️ Provincial'],['municipal','🏢 Municipal'],['otro','📄 Otro']];
  function nivelSelect(doc, current){
    var o = NIVELES.map(function(n){ return '<option value="'+n[0]+'"'+(n[0]===current?' selected':'')+'>'+n[1]+'</option>'; }).join('');
    return '<select class="doc-nivel" data-doc="'+esc(doc)+'" title="Cambiar jurisdicción">'+o+'</select>';
  }
  var VIGS = [['vigente','✅ Vigente'],['derogada','⛔ Derogada'],['modificada','⚠️ Modificada']];
  function vigSelect(doc, current){
    var o = VIGS.map(function(v){ return '<option value="'+v[0]+'"'+(v[0]===(current||'vigente')?' selected':'')+'>'+v[1]+'</option>'; }).join('');
    return '<select class="doc-vig" data-doc="'+esc(doc)+'" title="Cambiar vigencia">'+o+'</select>';
  }
  function materiaInput(doc, current){
    var v = (current && current!=='general') ? current : '';
    return '<input class="doc-mat" data-doc="'+esc(doc)+'" list="mat-list" value="'+esc(v)+'" '
      + 'placeholder="📂 materia" title="Área temática (Enter o salir para guardar)" '
      + 'autocomplete="off" style="max-width:150px">';
  }
  function provinciaInput(doc, current){
    return '<input class="doc-prov" data-doc="'+esc(doc)+'" value="'+esc(current||'')+'" '
      + 'placeholder="📍 provincia" title="Provincia (Enter o salir para guardar)" '
      + 'autocomplete="off" style="max-width:130px">';
  }
  function municipioInput(doc, current){
    return '<input class="doc-muni" data-doc="'+esc(doc)+'" value="'+esc(current||'')+'" '
      + 'placeholder="🏢 municipio" title="Municipio (Enter o salir para guardar)" '
      + 'autocomplete="off" style="max-width:130px">';
  }
  // Linaje: origen OFICIAL del documento (vocabulario controlado) + URL verificable.
  // Select y URL viajan juntos al endpoint /documents/fuente (un solo POST).
  var FUENTES = [['','📑 fuente'],['boletin_oficial','📜 Boletín Oficial'],['infoleg','⚖️ InfoLeg'],['sitio_organismo','🏛️ Sitio organismo'],['otro','📄 Otra']];
  function fuenteControls(doc, fuente, url){
    var o = FUENTES.map(function(f){ return '<option value="'+f[0]+'"'+(f[0]===(fuente||'')?' selected':'')+'>'+f[1]+'</option>'; }).join('');
    return '<span class="fuente-wrap" style="display:flex;gap:4px;align-items:center">'
      + '<select class="doc-fuente" data-doc="'+esc(doc)+'" title="Fuente oficial del documento">'+o+'</select>'
      + '<input class="doc-fuente-url" data-doc="'+esc(doc)+'" value="'+esc(url||'')+'" '
      + 'placeholder="🔗 URL fuente" title="Link a la fuente oficial (Enter o salir para guardar)" '
      + 'autocomplete="off" style="max-width:140px"></span>';
  }
  var FUENTE_LBL = {boletin_oficial:'📜 B.O.', infoleg:'⚖️ InfoLeg', sitio_organismo:'🏛️ Organismo', otro:'📄 Fuente'};
  var NIVEL_LBL = {nacional:'🇦🇷 Nacional', provincial:'🏛️ Provincial', municipal:'🏢 Municipal', otro:'📄 Otro'};
  // Área temática (vertical) — MISMA taxonomía que los showcases del home, para
  // que "Agrupar por área" en Documentos sea consistente con la pantalla principal.
  var AREA_LBL = {cooperativas:'📂 Cooperativas y mutuales', seguros:'🛡️ Seguros', agro:'🧉 Agro / Yerba',
    bancos:'🏦 Bancos', fintech:'📲 Fintech / Pagos', compliance:'🕵️ Compliance / PLA-FT',
    datos:'🔐 Datos personales', laboral:'👷 Laboral', tributario:'🧾 Tributario',
    administrativo:'📋 Administrativo', consumidor:'🛒 Consumidor', acceso:'🔓 Acceso a la información',
    jurisprudencia:'⚖️ Jurisprudencia', constitucional:'🏛️ Constituciones', otras:'📄 Otras normas'};
  var MATERIA_AREA = {cooperativas:'cooperativas', mutuales:'cooperativas',
    seguros:'seguros', productores:'seguros',
    yerba_mate:'agro', agro:'agro', alimentario:'agro',
    bancario:'bancos', fintech:'fintech',
    pla_ft:'compliance', lavado:'compliance', integridad:'compliance',
    datos_personales:'datos', laboral:'laboral', tributario:'tributario',
    administrativo:'administrativo', consumidor:'consumidor',
    'acceso a la informacion':'acceso', jurisprudencia:'jurisprudencia'};
  var AREA_ORDER = ['cooperativas','seguros','bancos','fintech','compliance','agro','constitucional','datos','laboral','tributario','administrativo','consumidor','acceso','jurisprudencia','otras'];
  function areaOf(x){
    var m=(x.materia||'').trim().toLowerCase();
    if(MATERIA_AREA[m]) return MATERIA_AREA[m];
    if((x.documento||'').toLowerCase().indexOf('constitucion')===0) return 'constitucional';
    return 'otras';
  }
  var VIG_LBL = {vigente:'✅ Vigente', derogada:'⛔ Derogada', modificada:'⚠️ Modificada'};
  function chip(txt, style){ return '<span class="badge" style="'+(style||'')+'">'+txt+'</span>'; }

  // Vista LECTURA: nombre + chips de estado. Limpia, sin controles (para el que consulta).
  function readRow(x){
    var c = chip(NIVEL_LBL[x.nivel]||x.nivel)
      + chip(VIG_LBL[x.vigencia]||x.vigencia, x.vigencia!=='vigente' ? 'background:#fee2e2;color:#991b1b' : '')
      + (x.visibilidad==='base' ? chip('🌐 Base') : chip('🔒 Privado','background:#fef9c3;color:#854d0e'));
    if(x.materia && x.materia!=='general') c += chip('📂 '+esc(x.materia),'background:#ecfdf5;color:#065f46');
    if(x.fuente){
      var flbl = FUENTE_LBL[x.fuente] || esc(x.fuente);
      if((x.fuente_url||'').trim()){
        c += '<a href="'+esc(x.fuente_url)+'" target="_blank" rel="noopener" class="badge" '
          + 'style="background:#f1f5f9;color:#334155;text-decoration:none" title="Fuente oficial (abrir)">'+flbl+' 🔗</a>';
      } else { c += chip(flbl,'background:#f1f5f9;color:#334155'); }
    }
    if((x.anio||'').trim()) c += chip('📅 '+esc(x.anio),'background:#fffbeb;color:#92400e');
    var geo = [];
    if((x.provincia||'').trim()) geo.push('📍 '+esc(x.provincia));
    if((x.municipio||'').trim()) geo.push('🏢 '+esc(x.municipio));
    if(geo.length) c += chip(geo.join(' · '),'background:#eef2ff;color:#3730a3');
    return '<div class="src" style="display:flex;justify-content:space-between;align-items:center;gap:12px">'
      + '<span class="src-doc" style="margin:0;flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="'+esc(x.documento)+'">'+esc(x.documento)+'</span>'
      + '<span style="display:flex;gap:6px;align-items:center;flex:0 0 auto;flex-wrap:nowrap">'+c
      + '<button class="cita-btn dl-btn" type="button" data-src="'+esc(x.documento)+'" title="Descargar la norma en PDF para analizar">⬇️ descargar PDF</button>'
      + '</span></div>';
  }
  // Vista EDICIÓN: los controles. Los ajenos (base vista por un organismo) son read-only.
  function editRow(x){
    if(x.propio === false){
      return '<div class="src" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;opacity:.85">'
        + '<span class="src-doc" style="margin:0">'+esc(x.documento)+'</span>'
        + '<span style="display:flex;gap:8px;align-items:center">'
        + (x.visibilidad==='base'?chip('🌐 Base'):chip('🔒 Privado','background:#fef9c3;color:#854d0e'))
        + '<span class="muted" style="font-size:.8em">solo lectura</span></span></div>';
    }
    var geo = '';
    if(x.nivel==='provincial' || x.nivel==='municipal') geo += provinciaInput(x.documento, x.provincia);
    if(x.nivel==='municipal') geo += municipioInput(x.documento, x.municipio);
    return '<div class="src" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">'
      + '<span class="src-doc" style="margin:0">'+esc(x.documento)+'</span>'
      + '<span style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
      + nivelSelect(x.documento, x.nivel)+vigSelect(x.documento, x.vigencia)+materiaInput(x.documento, x.materia)+geo
      + fuenteControls(x.documento, x.fuente, x.fuente_url)
      + '<input class="doc-anio" data-doc="'+esc(x.documento)+'" value="'+esc(x.anio||'')+'" placeholder="📅 año/versión" title="Año o versión de la norma (Enter o salir para guardar)" autocomplete="off" style="max-width:130px">'
      + '<button class="tool-btn" data-doc="'+esc(x.documento)+'">🗑 Borrar</button></span></div>';
  }
  function rowHtml(x){ return ($('#edit-mode')&&$('#edit-mode').checked) ? editRow(x) : readRow(x); }

  var ALL = [];  // todos los docs cargados (se filtra en cliente, sin re-fetch)
  function filtrados(){
    var q = ($('#doc-search').value||'').trim().toLowerCase();
    var fn=$('#filt-nivel').value, fv=$('#filt-vig').value, fvis=$('#filt-vis').value;
    return ALL.filter(function(x){
      if(q && x.documento.toLowerCase().indexOf(q)<0) return false;
      if(fn && x.nivel!==fn) return false;
      if(fv && (x.vigencia||'vigente')!==fv) return false;
      if(fvis && x.visibilidad!==fvis) return false;
      return true;
    });
  }
  function render(){
    if(!ALL.length){ $('#doc-list').innerHTML='<p class="muted">No hay documentos indexados todavía.</p>'; return; }
    var docs = filtrados();
    if(!docs.length){ $('#doc-list').innerHTML='<p class="muted">Ningún documento coincide con el filtro.</p>'; return; }
    // Modo "Área temática": agrupa por vertical (misma taxonomía que el home).
    if(($('#group-by')&&$('#group-by').value)==='area'){
      var ga={}; docs.forEach(function(x){ var a=areaOf(x); (ga[a]=ga[a]||[]).push(x); });
      var ha='';
      AREA_ORDER.forEach(function(a){ var g=ga[a]; if(!g||!g.length) return;
        ha += '<div class="src-title">'+(AREA_LBL[a]||a)+' ('+g.length+')</div>';
        g.forEach(function(x){ ha += rowHtml(x); });
      });
      $('#doc-list').innerHTML=ha; return;
    }
    var groups = {};
    docs.forEach(function(x){ (groups[x.nivel]=groups[x.nivel]||[]).push(x); });
    var order = ['nacional','provincial','municipal','otro'];
    function byKey(items, key){ var m={}; items.forEach(function(x){ (m[(x[key]||'').trim()]=m[(x[key]||'').trim()]||[]).push(x); }); return m; }
    var subHdr  = 'margin:8px 0 4px 12px;font-weight:600;color:#475569;font-size:.92em';
    var subHdr2 = 'margin:4px 0 2px 28px;font-weight:600;color:#64748b;font-size:.88em';
    var h='';
    order.forEach(function(niv){
      var g = groups[niv]; if(!g) return;
      h += '<div class="src-title">'+(NIVEL_LBL[niv]||niv)+' ('+g.length+')</div>';
      if(niv==='provincial' || niv==='municipal'){
        // Anidado SOLO cuando hay geo cargada; los docs sin geo van directo bajo el nivel.
        g.filter(function(x){ return !(x.provincia||'').trim(); }).forEach(function(x){ h += rowHtml(x); });
        var byProv = byKey(g.filter(function(x){ return (x.provincia||'').trim(); }), 'provincia');
        Object.keys(byProv).sort().forEach(function(p){
          h += '<div style="'+subHdr+'">📍 '+esc(p)+'</div>';
          var items = byProv[p];
          if(niv==='municipal'){
            items.filter(function(x){ return !(x.municipio||'').trim(); }).forEach(function(x){ h += rowHtml(x); });
            var byMuni = byKey(items.filter(function(x){ return (x.municipio||'').trim(); }), 'municipio');
            Object.keys(byMuni).sort().forEach(function(mu){
              h += '<div style="'+subHdr2+'">🏢 '+esc(mu)+'</div>';
              byMuni[mu].forEach(function(x){ h += rowHtml(x); });
            });
          } else { items.forEach(function(x){ h += rowHtml(x); }); }
        });
      } else {
        g.forEach(function(x){ h += rowHtml(x); });
      }
    });
    $('#doc-list').innerHTML = h;
  }
  function loadList(){
    fetch('/documents/detailed',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
      if(r.status===401){ expired(); return null; }
      return r.json();
    }).then(function(d){ if(!d) return; ALL = d.documentos || []; render(); });
  }
  // Buscador + filtros + toggle de edición → re-render (client-side, sin re-fetch).
  ['#doc-search','#filt-nivel','#filt-vig','#filt-vis','#group-by','#edit-mode'].forEach(function(sel){
    var el=$(sel); if(el) el.addEventListener(el.tagName==='INPUT'&&el.type!=='checkbox'?'input':'change', render);
  });
  loadList();

  // Descargar el texto completo de una norma (fetch con auth → blob → descarga).
  $('#doc-list').addEventListener('click', function(e){
    var b = e.target.closest ? e.target.closest('.dl-btn') : null;
    if(!b) return;
    var src = b.getAttribute('data-src'); var old = b.textContent;
    b.textContent='⏳ bajando…'; b.disabled=true;
    fetch('/documents/download?source='+encodeURIComponent(src),{headers:{'Authorization':'Bearer '+token}})
      .then(function(r){ if(r.status===401){ expired(); return null; } if(!r.ok){ throw new Error('falló'); } return r.blob(); })
      .then(function(blob){ if(!blob) return;
        var u=URL.createObjectURL(blob); var a=document.createElement('a');
        a.href=u; a.download=(src.replace(/\.[^.]+$/,'')||'documento')+'.pdf';
        document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(u);
        b.textContent='✓ descargado';
      })
      .catch(function(){ b.textContent='✕ error'; })
      .finally(function(){ b.disabled=false; setTimeout(function(){ b.textContent=old; }, 1600); });
  });

  // Recategorizar nivel o cambiar vigencia desde los selects (delegado)
  $('#doc-list').addEventListener('change', function(e){
    var t = e.target;
    var url, body;
    if(t.classList.contains('doc-nivel')){ url='/documents/nivel'; body={documento:t.getAttribute('data-doc'), nivel:t.value}; }
    else if(t.classList.contains('doc-vig')){ url='/documents/vigencia'; body={documento:t.getAttribute('data-doc'), vigencia:t.value}; }
    else if(t.classList.contains('doc-mat')){ url='/documents/materia'; body={documento:t.getAttribute('data-doc'), materia:(t.value.trim()||'general')}; }
    else if(t.classList.contains('doc-prov')){ url='/documents/provincia'; body={documento:t.getAttribute('data-doc'), valor:t.value.trim()}; }
    else if(t.classList.contains('doc-muni')){ url='/documents/municipio'; body={documento:t.getAttribute('data-doc'), valor:t.value.trim()}; }
    else if(t.classList.contains('doc-anio')){ url='/documents/anio'; body={documento:t.getAttribute('data-doc'), anio:(t.value||'').trim()}; }
    else if(t.classList.contains('doc-fuente') || t.classList.contains('doc-fuente-url')){
      // Select + URL viven en el mismo .fuente-wrap → mando ambos en un POST.
      var w = t.closest('.fuente-wrap');
      url='/documents/fuente';
      body={documento:t.getAttribute('data-doc'),
            fuente:(w.querySelector('.doc-fuente').value||''),
            fuente_url:(w.querySelector('.doc-fuente-url').value||'').trim()};
    }
    else return;
    fetch(url,{method:'POST',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify(body)}).then(function(r){
      if(r.status===401){ expired(); return; }
      if(r.status===403){ alert('Necesitás rol admin.'); return; }
      loadList();
    });
  });

  // Borrar (delegado)
  $('#doc-list').addEventListener('click', function(e){
    var b = e.target.closest ? e.target.closest('button[data-doc]') : null;
    if(!b) return;
    var doc = b.getAttribute('data-doc');
    if(!confirm('¿Borrar "'+doc+'" del índice? Esta acción no se puede deshacer.')) return;
    b.disabled = true; b.textContent = 'Borrando…';
    fetch('/documents/delete',{method:'POST',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify({documento:doc})}).then(function(r){
      if(r.status===401){ expired(); return; }
      if(r.status===403){ alert('Necesitás rol admin para borrar.'); b.disabled=false; b.textContent='🗑 Borrar'; return; }
      loadList();
    });
  });

  // Subir e indexar
  $('#up-btn').addEventListener('click', function(){
    var f = $('#file').files[0];
    if(!f){ $('#up-msg').textContent='Elegí un archivo primero.'; return; }
    var btn=$('#up-btn'); btn.disabled=true; btn.textContent='Indexando…';
    $('#up-msg').textContent='Procesando «'+f.name+'»… (puede tardar según el tamaño)';
    var fd = new FormData(); fd.append('file', f); fd.append('nivel', $('#up-nivel').value); fd.append('vigencia', $('#up-vig').value); fd.append('materia', ($('#up-materia').value||'').trim()||'general'); fd.append('provincia', ($('#up-prov').value||'').trim()); fd.append('municipio', ($('#up-muni').value||'').trim()); fd.append('fuente', $('#up-fuente').value); fd.append('fuente_url', ($('#up-fuente-url').value||'').trim()); fd.append('anio', ($('#up-anio').value||'').trim()); fd.append('visibilidad', $('#up-vis').value);
    fetch('/documents/upload',{method:'POST',headers:{'Authorization':'Bearer '+token},body:fd})
      .then(function(r){
        if(r.status===401){ expired(); return null; }
        return r.json().then(function(d){ return {ok:r.ok, status:r.status, d:d}; });
      }).then(function(res){
        if(!res) return;
        if(res.ok){
          $('#up-msg').innerHTML='<span style="color:#15803d">✓ «'+esc(res.d.documento)+'» indexado ('+res.d.chunks+' fragmentos).</span>';
          $('#file').value=''; loadList();
        }else{
          $('#up-msg').innerHTML='<span class="err">'+esc((res.d&&res.d.detail)||('Error '+res.status))+'</span>';
        }
      }).catch(function(){ $('#up-msg').innerHTML='<span class="err">No se pudo subir el archivo.</span>'; })
      .finally(function(){ btn.disabled=false; btn.textContent='Subir e indexar'; });
  });
})();
"""


@router.get("/documentos.js", include_in_schema=False)
def docs_js() -> Response:
    return Response(_DOCS_JS, media_type="application/javascript")


# --- Relaciones normativas (admin): extraer / revisar / confirmar / rechazar -
# Regla de oro: el sistema PROPONE (extract), el humano DISPONE (confirmar/rechazar).
# Confirmar una `deroga` propaga la vigencia (acción con consecuencias) → la UI avisa.
@router.get("/relaciones", include_in_schema=False)
def relaciones_page() -> HTMLResponse:
    sha = os.environ.get("RAG_GIT_SHA", "dev")  # cache-busting del JS al desplegar
    body = f"""<div class="topbar">
   <div class="row">{_LOGO}<strong style="margin-left:10px">Relaciones normativas</strong></div>
   <a class="btn ghost" href="/app">← Volver</a></div>
 <div class="card" style="max-width:none">
  <details style="margin-bottom:14px">
   <summary style="cursor:pointer;font-weight:600;color:#475569">ℹ️ ¿Cómo funciona? (ayuda)</summary>
   <ul class="muted" style="margin:8px 0 0;padding-left:20px;line-height:1.75;font-size:.92em">
    <li><strong>El sistema propone, el humano dispone.</strong> El extractor detecta en el texto qué norma <strong>deroga</strong> o <strong>modifica</strong> a cuál y deja una <strong>propuesta</strong>. Nada cambia hasta que la confirmás.</li>
    <li><strong>✅ Alta confianza (regex)</strong>: la fórmula legal se reconoció con certeza. <strong>⚠️ Revisar (IA)</strong>: la propuso el modelo — leé el fragmento antes de confirmar.</li>
    <li><strong>Confirmar</strong> propaga la vigencia al destino (deroga→derogada, modifica→modificada) y queda <strong>auditado</strong>. <strong>Rechazar</strong> descarta la propuesta <strong>sin tocar</strong> la vigencia.</li>
    <li><strong>⚠️ Pendiente sin resolver</strong>: la norma destino no está en el corpus. Subila y volvé a extraer.</li>
   </ul>
  </details>

  <div class="warn">⚠️ <strong>Confirmar una relación tiene consecuencias.</strong> Al confirmar una <strong>derogación</strong>, la norma destino queda marcada como <strong>derogada</strong> en todo el corpus y el sistema lo aclarará cada vez que la cite. Revisá el fragmento antes de confirmar.</div>

  <div id="rel-extract-panel">
  <div class="src-title">Extraer relaciones de un documento</div>
  <p class="sub">Elegí un documento <strong>propio</strong> y detectá las normas que deroga o modifica. Requiere rol <strong>admin</strong>.</p>
  <div class="row" style="gap:12px;flex-wrap:wrap;align-items:center">
   <select id="rel-source" style="flex:1;min-width:220px;max-width:480px"><option value="">Cargando documentos…</option></select>
   <button class="btn primary" id="rel-extract" type="button">🔍 Extraer relaciones</button>
  </div>
  <div class="muted" id="rel-msg" style="margin-top:10px;min-height:1.1em"></div>
  </div>

  <div class="src-title" style="margin-top:18px">Relaciones detectadas</div>
  <div class="row" style="gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px">
   <select id="filt-estado" title="Filtrar por estado">
    <option value="">Todos los estados</option>
    <option value="propuesta">🕓 Propuestas (a revisar)</option>
    <option value="confirmada">✅ Confirmadas</option>
    <option value="rechazada">✖ Rechazadas</option>
    <option value="pendiente_sin_resolver">⚠️ Pendientes sin resolver</option>
   </select>
   <label class="muted" style="display:flex;gap:5px;align-items:center;cursor:pointer" title="Las pendientes son informativas: falta subir la norma destino al corpus"><input type="checkbox" id="ver-pendientes"> ⚠️ Ver pendientes sin resolver</label>
  </div>
  <div id="rel-list"><div class="loading">Cargando…</div></div>
 </div>
 <script src="/relaciones.js?v={sha}"></script>"""
    return HTMLResponse(_page("Relaciones normativas — Digesto IA", body, wide=True))


_RELACIONES_JS = r"""
(function(){
  var token = sessionStorage.getItem('rag_token') || '';
  if(!token){ location.href='/app'; return; }
  var $ = function(s){ return document.querySelector(s); };
  function esc(s){ return (''+s).replace(/[&<>"']/g, function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function expired(){ sessionStorage.removeItem('rag_token'); location.href='/app'; }
  function chip(txt, style){ return '<span class="badge" style="'+(style||'')+'">'+txt+'</span>'; }

  // Acción: deroga es la grave (rojo), modifica avisa (ámbar).
  function accionChip(a){
    if(a==='deroga') return chip('⛔ DEROGA','background:#fee2e2;color:#991b1b');
    return chip('⚠️ MODIFICA','background:#fef3c7;color:#92400e');
  }
  // Confianza/método: regex = certeza, llm = revisar.
  function confChip(r){
    if(r.metodo==='regex') return chip('✅ alta confianza','background:#ecfdf5;color:#065f46');
    return chip('⚠️ revisar (IA · conf '+(r.confianza!=null?r.confianza:'?')+')','background:#fef3c7;color:#92400e');
  }
  var ESTADO = {
    propuesta:['🕓 propuesta','background:#eff6ff;color:#1e40af'],
    confirmada:['✅ confirmada','background:#ecfdf5;color:#065f46'],
    rechazada:['✖ rechazada','background:#f1f5f9;color:#64748b'],
    pendiente_sin_resolver:['⚠️ pendiente sin resolver','background:#fef3c7;color:#92400e']
  };
  function estadoChip(e){ var v = ESTADO[e] || [e,'']; return chip(v[0], v[1]); }

  // Una tarjeta por relación: origen → acción → destino, fragmento colapsable,
  // confianza/método y (solo en 'propuesta') los botones Confirmar/Rechazar.
  function relCard(r){
    var destino;
    if(!r.destino_source){
      destino = '<span style="color:#92400e">⚠️ pendiente sin resolver: <strong>'+esc(r.destino_ref)+'</strong></span>';
    } else {
      destino = '<strong>'+esc(r.destino_ref)+'</strong> <span class="muted" style="font-size:.85em">('+esc(r.destino_source)+')</span>';
    }
    var arts = (r.articulos && r.articulos.length)
      ? '<div class="muted" style="font-size:.85em;margin-top:4px">📑 Artículos: '+esc(r.articulos.join(', '))+'</div>' : '';
    var frag = (r.fragmento||'').trim()
      ? '<details style="margin-top:6px"><summary style="cursor:pointer;color:#475569;font-size:.85em">Ver fragmento</summary>'
        + '<div class="muted" style="font-size:.85em;margin-top:4px;white-space:pre-wrap;border-left:3px solid #e2e8f0;padding-left:10px">'+esc(r.fragmento)+'</div></details>' : '';

    var acciones;
    if(r.estado==='propuesta'){
      acciones = isAdmin
        ? '<span style="display:flex;gap:8px;align-items:center;flex:0 0 auto">'
          + '<button class="btn primary rel-ok" data-id="'+esc(r.id)+'" data-accion="'+esc(r.accion)+'" data-destino="'+esc(r.destino_ref)+'" style="padding:7px 14px;font-size:.85rem">✓ Confirmar</button>'
          + '<button class="tool-btn rel-no" data-id="'+esc(r.id)+'">✖ Rechazar</button></span>'
        : '<span class="muted" style="font-size:.8em;flex:0 0 auto">🔒 Solo un admin puede confirmar o rechazar</span>';
    } else if(r.estado==='pendiente_sin_resolver'){
      acciones = '<span class="muted" style="font-size:.8em;flex:0 0 auto">Subí la norma destino y volvé a extraer</span>';
    } else {
      acciones = '<span class="muted" style="font-size:.8em;flex:0 0 auto">sin acciones</span>';
    }

    return '<div class="src" style="border-left-color:'+(r.accion==='deroga'?'#b91c1c':'#d97706')+'">'
      + '<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap">'
      + '<div style="flex:1 1 auto;min-width:0">'
      + '<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'+accionChip(r.accion)+confChip(r)+estadoChip(r.estado)+'</div>'
      + '<div style="margin-top:6px;font-size:.92rem"><span class="src-doc" style="display:inline">'+esc(r.origen_source)+'</span> → '+destino+'</div>'
      + arts + frag
      + '</div>' + acciones + '</div></div>';
  }

  var isAdmin = false;
  function loadMe(){
    return fetch('/me',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
      if(r.status===401){ expired(); return null; }
      return r.ok ? r.json() : null;
    }).then(function(d){ if(d) isAdmin = (d.rol==='admin'); });
  }

  function loadSources(){
    fetch('/documents/detailed',{headers:{'Authorization':'Bearer '+token}}).then(function(r){
      if(r.status===401){ expired(); return null; }
      return r.json();
    }).then(function(d){
      if(!d) return;
      // Solo documentos PROPIOS: el extractor exige ser dueño (la base es read-only).
      var docs = (d.documentos||[]).filter(function(x){ return x.propio !== false; });
      var sel = $('#rel-source');
      if(!docs.length){ sel.innerHTML='<option value="">No tenés documentos propios para extraer</option>'; return; }
      sel.innerHTML = '<option value="">Elegí un documento…</option>'
        + docs.map(function(x){ return '<option value="'+esc(x.documento)+'">'+esc(x.documento)+'</option>'; }).join('');
    });
  }

  function loadList(){
    var e = $('#filt-estado').value;
    var url = '/documents/relations' + (e ? ('?estado='+encodeURIComponent(e)) : '');
    fetch(url,{headers:{'Authorization':'Bearer '+token}}).then(function(r){
      if(r.status===401){ expired(); return null; }
      if(r.status===403){ $('#rel-list').innerHTML='<p class="muted">No tenés permiso para ver las relaciones.</p>'; return null; }
      return r.json();
    }).then(function(d){
      if(!d) return;
      var rels = d.relaciones || [];
      // Pendientes-sin-resolver ocultas por default (son informativas): salvo que el
      // toggle 'ver pendientes' esté marcado, o que el filtro pida justamente esas.
      var verPend = $('#ver-pendientes') && $('#ver-pendientes').checked;
      if(!verPend && $('#filt-estado').value !== 'pendiente_sin_resolver'){
        rels = rels.filter(function(x){ return x.estado !== 'pendiente_sin_resolver'; });
      }
      if(!rels.length){ $('#rel-list').innerHTML='<p class="muted">No hay relaciones para mostrar.</p>'; return; }
      // Las propuestas primero (lo que requiere acción del curador).
      rels.sort(function(a,b){ return (a.estado==='propuesta'?0:1) - (b.estado==='propuesta'?0:1); });
      $('#rel-list').innerHTML = rels.map(relCard).join('');
    });
  }

  $('#rel-extract').addEventListener('click', function(){
    var src = $('#rel-source').value;
    if(!src){ $('#rel-msg').textContent='Elegí un documento primero.'; return; }
    var btn=$('#rel-extract'); btn.disabled=true; btn.textContent='Extrayendo…';
    $('#rel-msg').textContent='Analizando «'+src+'»…';
    fetch('/documents/relations/extract',{method:'POST',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify({source:src})}).then(function(r){
      if(r.status===401){ expired(); return null; }
      if(r.status===403){ $('#rel-msg').innerHTML='<span class="err">Necesitás rol admin (y que el documento sea propio).</span>'; return null; }
      return r.json().then(function(d){ return {ok:r.ok, status:r.status, d:d}; });
    }).then(function(res){
      if(!res) return;
      if(res.ok){
        var n = (res.d.relaciones||[]).length;
        $('#rel-msg').innerHTML='<span style="color:#15803d">✓ '+n+' relación/es detectada/s en «'+esc(src)+'».</span>';
        loadList();
      } else {
        $('#rel-msg').innerHTML='<span class="err">'+esc((res.d&&res.d.detail)||('Error '+res.status))+'</span>';
      }
    }).catch(function(){ $('#rel-msg').innerHTML='<span class="err">No se pudo extraer.</span>'; })
      .finally(function(){ btn.disabled=false; btn.textContent='🔍 Extraer relaciones'; });
  });

  // Confirmar / Rechazar (delegado). Confirmar deroga avisa de la consecuencia.
  $('#rel-list').addEventListener('click', function(e){
    var ok = e.target.closest ? e.target.closest('.rel-ok') : null;
    var no = e.target.closest ? e.target.closest('.rel-no') : null;
    var url, body, btn;
    if(ok){
      var accion = ok.getAttribute('data-accion'), destino = ok.getAttribute('data-destino');
      var msg = (accion==='deroga')
        ? 'Confirmar marcará «'+destino+'» como DEROGADA en todo el corpus y el sistema lo aclarará al citarla. ¿Continuar?'
        : 'Confirmar marcará «'+destino+'» como MODIFICADA. ¿Continuar?';
      if(!confirm(msg)) return;
      url='/documents/relations/apply'; body={rel_id:ok.getAttribute('data-id')}; btn=ok;
    } else if(no){
      if(!confirm('¿Rechazar esta propuesta? No se toca la vigencia; solo se descarta la relación.')) return;
      url='/documents/relations/reject'; body={rel_id:no.getAttribute('data-id')}; btn=no;
    } else return;
    btn.disabled=true;
    fetch(url,{method:'POST',
      headers:{'Content-Type':'application/json','Authorization':'Bearer '+token},
      body: JSON.stringify(body)}).then(function(r){
      if(r.status===401){ expired(); return; }
      if(r.status===403){ alert('Necesitás rol admin.'); btn.disabled=false; return; }
      loadList();
    }).catch(function(){ alert('No se pudo completar la acción.'); btn.disabled=false; });
  });

  $('#filt-estado').addEventListener('change', loadList);
  var vp = $('#ver-pendientes'); if(vp) vp.addEventListener('change', loadList);
  loadMe().then(function(){
    if(isAdmin){ loadSources(); }
    else { var ep = $('#rel-extract-panel'); if(ep) ep.style.display='none'; }  // curación (extraer/confirmar/rechazar) = solo admin
    loadList();
  });
})();
"""


@router.get("/relaciones.js", include_in_schema=False)
def relaciones_js() -> Response:
    return Response(_RELACIONES_JS, media_type="application/javascript")


# --- Login: la API hace el password-grant contra Keycloak (interno) ----------
class LoginRequest(BaseModel):
    usuario: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


def _token_url() -> str:
    """Endpoint de token del IdP. Se deriva del JWKS, o RAG_OIDC_TOKEN_URL explícito."""
    explicit = os.environ.get("RAG_OIDC_TOKEN_URL", "").strip()
    if explicit:
        return explicit
    jwks = os.environ.get("RAG_OIDC_JWKS_URL", "").strip()
    if jwks.endswith("/certs"):
        return jwks[: -len("/certs")] + "/token"
    return ""


@router.post("/login", include_in_schema=True)
def login(body: LoginRequest, request: Request) -> dict:
    """Valida usuario/contraseña contra el IdP interno y devuelve un access token.

    El navegador NO toca Keycloak: la API hace el `password grant` por la red
    interna (Keycloak queda privado). Conveniencia de demo/primer-party; para SSO
    completo, el flujo OIDC redirect es preferible.

    Rate-limit por IP (anti fuerza bruta): un atacante no puede probar miles de
    contraseñas. Se keyea por IP para no evadir variando el usuario.
    """
    ip = request.client.host if request.client else "desconocida"
    if not ratelimit.get_login_limiter().allow(f"login:{ip}"):
        logging_setup.event(log, "login_rate_limit", level=logging.WARNING, ip=ip)
        raise HTTPException(status_code=429, detail="demasiados intentos de ingreso; esperá un minuto")
    url = _token_url()
    if not url:
        raise HTTPException(status_code=503, detail="login no disponible (IdP no configurado)")
    data = urllib.parse.urlencode(
        {
            "grant_type": "password",
            "client_id": os.environ.get("RAG_OIDC_CLIENT_ID", "rag-api"),
            "username": body.usuario,
            "password": body.password,
        }
    ).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            tok = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 401):
            raise HTTPException(status_code=401, detail="usuario o contraseña inválidos")
        log.error("/login: error del IdP (%s)", exc.code)
        raise HTTPException(status_code=503, detail="IdP no disponible")
    except Exception as exc:  # noqa: BLE001
        log.error("/login: no se pudo contactar el IdP: %s", exc)
        raise HTTPException(status_code=503, detail="IdP no disponible")
    return {"access_token": tok.get("access_token"), "expires_in": tok.get("expires_in")}
