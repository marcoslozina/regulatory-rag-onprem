"""Autenticación (OIDC/JWT) + RBAC — Fase 1.2.

Valida un JWT bearer y mapea sus claims al RBAC del DEPLOYMENT_COMPLIANCE.md §5
(admin / consultor / readonly). La identidad se DELEGA a un IdP (Keycloak contra
el AD/LDAP del organismo): este módulo NO gestiona usuarios ni contraseñas, sólo
verifica tokens. Así no se crean usuarios paralelos (requisito del compliance).

Modos (env `RAG_AUTH_MODE`):
  - "disabled" (default): sin auth, identidad anónima. Retrocompatible con 1.1.
  - "jwt": exige `Authorization: Bearer <token>`. Verificación según algoritmo:
      * HS256 con `RAG_JWT_SECRET` → local/test (emitir tokens sin Keycloak).
      * RS256 contra `RAG_OIDC_JWKS_URL` → producción (Keycloak).

La config se lee EN CADA request (no al import) para que sea testeable por env.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import logging_setup

log = logging_setup.get_logger("auth")

# RBAC: orden = prioridad (admin es el más alto). Debe coincidir con el compliance.
ROLES = ("admin", "consultor", "readonly")

_bearer = HTTPBearer(auto_error=False)


@dataclass
class Principal:
    """Identidad resuelta de una request."""

    usuario: str
    rol: str
    tenant: str = "default"


def _auth_mode() -> str:
    return os.environ.get("RAG_AUTH_MODE", "disabled").strip().lower()


def assert_secure_startup() -> None:
    """Fail-closed: si la auth NO está en 'jwt' y no hay opt-in explícito, ABORTA
    el arranque. Evita el footgun de exponer toda la normativa sin autenticación
    por un deploy mal configurado (antes solo había un warning). En dev/test se
    habilita el modo inseguro con `RAG_ALLOW_INSECURE=1`.
    """
    if _auth_mode() == "jwt":
        return
    if os.environ.get("RAG_ALLOW_INSECURE", "").strip() == "1":
        log.warning(
            "⚠ SEGURIDAD: RAG_AUTH_MODE=%s → la API corre SIN autenticación ni RBAC "
            "(RAG_ALLOW_INSECURE=1). Solo para dev/demo local, NUNCA en producción.",
            _auth_mode(),
        )
        return
    raise RuntimeError(
        f"RAG_AUTH_MODE={_auth_mode()!r} y RAG_ALLOW_INSECURE!=1: la API se niega a "
        "arrancar sin autenticación (fail-closed). En PRODUCCIÓN seteá RAG_AUTH_MODE=jwt; "
        "en dev/test seteá RAG_ALLOW_INSECURE=1 para correr sin auth a propósito."
    )


def _decode_token(token: str) -> dict:
    """Verifica firma + claims del JWT. Lanza jwt.PyJWTError si es inválido."""
    alg = os.environ.get("RAG_JWT_ALGORITHM", "HS256").upper()
    audience = os.environ.get("RAG_OIDC_AUDIENCE") or None
    options = {"verify_aud": audience is not None}
    if alg.startswith("HS"):
        secret = os.environ.get("RAG_JWT_SECRET", "")
        if not secret:
            raise HTTPException(status_code=500, detail="RAG_JWT_SECRET no configurado")
        return jwt.decode(
            token, secret, algorithms=[alg], audience=audience, options=options
        )
    # RS256 / asimétrico: clave pública desde el JWKS de Keycloak.
    jwks_url = os.environ.get("RAG_OIDC_JWKS_URL", "")
    if not jwks_url:
        raise HTTPException(status_code=500, detail="RAG_OIDC_JWKS_URL no configurado")
    signing_key = jwt.PyJWKClient(jwks_url).get_signing_key_from_jwt(token).key
    return jwt.decode(
        token,
        signing_key,
        algorithms=[alg],
        audience=audience,
        issuer=os.environ.get("RAG_OIDC_ISSUER") or None,
        options=options,
    )


def _extract_role(claims: dict) -> str | None:
    """Mapea los claims del token a uno de los ROLES (mayor privilegio primero).

    Soporta el formato de Keycloak (`realm_access.roles: [...]`) y un claim plano
    `rol`. Devuelve None si el token no trae ningún rol RBAC reconocido.
    """
    realm_roles = (claims.get("realm_access") or {}).get("roles") or []
    for rol in ROLES:  # admin antes que consultor antes que readonly
        if rol in realm_roles:
            return rol
    plano = claims.get("rol")
    return plano if plano in ROLES else None


def get_principal(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Principal:
    """Resuelve la identidad de la request (o 401/403 si el token falla)."""
    if _auth_mode() == "disabled":
        return Principal(usuario="anonimo", rol="consultor")
    if creds is None or not creds.credentials:
        # Auditable para análisis de seguridad (sin contenido sensible).
        logging_setup.event(log, "auth_sin_token", level=logging.WARNING)
        raise HTTPException(status_code=401, detail="falta el token Bearer")
    try:
        claims = _decode_token(creds.credentials)
    except jwt.PyJWTError as exc:
        logging_setup.event(
            log, "auth_token_invalido", level=logging.WARNING, motivo=type(exc).__name__
        )
        raise HTTPException(status_code=401, detail=f"token inválido: {exc}")
    usuario = claims.get("preferred_username") or claims.get("sub") or "desconocido"
    rol = _extract_role(claims)
    if rol is None:
        logging_setup.event(
            log, "auth_sin_rol", level=logging.WARNING, usuario=str(usuario)
        )
        raise HTTPException(status_code=403, detail="el token no tiene un rol RBAC válido")
    # Tenant: del claim 'tenant'/'organizacion' del IdP (aislamiento multi-organismo).
    tenant = claims.get("tenant") or claims.get("organizacion") or "default"
    return Principal(usuario=str(usuario), rol=rol, tenant=str(tenant))


def require_role(*allowed: str):
    """Dependency de FastAPI: exige que el principal tenga uno de `allowed`.

    401 si falta/falla el token; 403 si el rol no está autorizado. En modo
    `disabled` deja pasar (sin seguridad) para dev/retrocompat.
    """

    def _dep(principal: Principal = Depends(get_principal)) -> Principal:
        if _auth_mode() == "disabled":
            return principal
        if principal.rol not in allowed:
            logging_setup.event(
                log, "acceso_denegado", level=logging.WARNING,
                usuario=principal.usuario, rol=principal.rol, requeridos=",".join(allowed),
            )
            raise HTTPException(
                status_code=403,
                detail=f"rol '{principal.rol}' no autorizado (requiere: {', '.join(allowed)})",
            )
        return principal

    return _dep
