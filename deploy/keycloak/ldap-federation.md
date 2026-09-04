# Federación con el AD/LDAP del organismo (add-on Fase A)

El login del producto delega la identidad en **Keycloak**. En la demo, los usuarios
viven en el propio Keycloak (`consultor.demo`, `admin.demo`). En un organismo real,
Keycloak se conecta al **Active Directory / LDAP existente** del organismo → los
empleados entran con **sus credenciales corporativas**, sin crear usuarios paralelos
(requisito de compliance, ver `DEPLOYMENT_COMPLIANCE.md §5`).

> ⚠️ Esto NO se incluye en el realm demo (`realm-organismo.json`) porque apuntaría a
> un LDAP inexistente y rompería el arranque. Es una configuración que se hace **en
> el despliegue del organismo**, contra su directorio real.

## Opción A — Consola de Keycloak (recomendada, 5 min)

1. Túnel a la consola admin (no es pública):
   `ssh -L 8081:localhost:8081 root@<server>` → abrí `http://localhost:8081`.
2. Realm **organismo** → **User Federation** → **Add provider** → **ldap**.
3. Completá con los datos del organismo:
   - **Vendor**: `Active Directory` (o `Other` para OpenLDAP).
   - **Connection URL**: `ldaps://dc.organismo.gob.ar:636` (preferí LDAPS).
   - **Bind DN**: `CN=svc-rag,OU=Servicios,DC=organismo,DC=gob,DC=ar`.
   - **Bind credential**: la contraseña de esa cuenta de servicio.
   - **Users DN**: `OU=Usuarios,DC=organismo,DC=gob,DC=ar`.
   - **Username LDAP attribute**: `sAMAccountName` (AD) / `uid` (OpenLDAP).
4. **Test connection** + **Test authentication** → **Save** → **Synchronize all users**.
5. **Mapear roles**: pestaña **Mappers** o **Role Mapping** → mapeá los grupos del AD a
   los roles RBAC del sistema (`admin` / `consultor` / `readonly`). Ej.: grupo
   `RAG-Admins` → rol `admin`.
6. **Borrar los usuarios demo** (`consultor.demo`, `admin.demo`) antes de producción.

## Opción B — Plantilla declarativa (import del realm)

Agregá un componente `org.keycloak.storage.UserStorageProvider` al realm JSON. Ejemplo
mínimo (ajustá los valores; la credencial va por variable de entorno / vault, NUNCA
en git):

```json
{
  "components": {
    "org.keycloak.storage.UserStorageProvider": [{
      "name": "ad-organismo",
      "providerId": "ldap",
      "config": {
        "vendor": ["ad"],
        "connectionUrl": ["ldaps://dc.organismo.gob.ar:636"],
        "usersDn": ["OU=Usuarios,DC=organismo,DC=gob,DC=ar"],
        "bindDn": ["CN=svc-rag,OU=Servicios,DC=organismo,DC=gob,DC=ar"],
        "bindCredential": ["${LDAP_BIND_PASSWORD}"],
        "usernameLDAPAttribute": ["sAMAccountName"],
        "rdnLDAPAttribute": ["cn"],
        "uuidLDAPAttribute": ["objectGUID"],
        "userObjectClasses": ["person, organizationalPerson, user"],
        "editMode": ["READ_ONLY"],
        "syncRegistrations": ["false"]
      }
    }]
  }
}
```

## Validación local con LDAP de prueba (sin un AD real)

Para PROBAR la federación end-to-end antes de tener el AD del organismo (y sin tocar
el stack de producción), hay un LDAP de juguete que simula el directorio:

```bash
# 1. Levantar el LDAP de prueba (dominio dc=organismo,dc=gob,dc=ar)
docker compose -f deploy/keycloak/docker-compose.ldap-test.yml up -d
#    Usuarios sembrados: jdoe/demo123 y mlopez/demo123, ambos en el grupo RAG-Admins
```

```bash
# 2. Configurar la federación en Keycloak vía la API de administración (scripteable,
#    sin clicks). Requiere el token admin del realm master:
KC=http://localhost:8081
ADM=$(curl -s -d 'client_id=admin-cli' -d 'username=admin' -d "password=$KEYCLOAK_ADMIN_PASSWORD" \
  -d 'grant_type=password' "$KC/realms/master/protocol/openid-connect/token" | jq -r .access_token)

curl -s -X POST "$KC/admin/realms/organismo/components" \
  -H "Authorization: Bearer $ADM" -H 'Content-Type: application/json' -d '{
    "name":"ldap-test","providerId":"ldap","providerType":"org.keycloak.storage.UserStorageProvider",
    "config":{"vendor":["other"],"connectionUrl":["ldap://HOST_GW:1389"],
      "usersDn":["ou=users,dc=organismo,dc=gob,dc=ar"],
      "bindDn":["cn=admin,dc=organismo,dc=gob,dc=ar"],"bindCredential":["adminpass"],
      "usernameLDAPAttribute":["uid"],"rdnLDAPAttribute":["uid"],"uuidLDAPAttribute":["entryUUID"],
      "userObjectClasses":["inetOrgPerson"],"editMode":["READ_ONLY"],"enabled":["true"]}}'
```

```bash
# 3. VERIFICAR que un usuario del LDAP puede autenticarse (password grant vía la API):
#    si devuelve un access_token, la federación funciona end-to-end.
curl -s -X POST http://localhost:8088/login -H 'Content-Type: application/json' \
  -d '{"usuario":"jdoe","password":"demo123"}' | jq -e .access_token >/dev/null \
  && echo "✓ FEDERACIÓN OK: jdoe (del LDAP) autenticó" || echo "✗ falló"
```

> **Red:** el LDAP de prueba corre en su propio compose. Para que el Keycloak de
> producción lo alcance, usá la IP del host (`HOST_GW`, p. ej. `172.17.0.1` o la del
> gateway de la red docker) en `connectionUrl`, o conectá ambos a una red compartida.
> En un organismo real esto no aplica: Keycloak apunta directo al AD por la red interna.

> Para el **rol RBAC**, agregá un *group-ldap-mapper* que mapee el grupo `RAG-Admins`
> del LDAP al rol `admin` del realm (Mappers del provider). Sin mapper, el usuario
> federado autentica pero entra sin rol (403) — que es justo el fail-closed deseado.

Esto demuestra el flujo real: el organismo cambia la `connectionUrl`, `bindDn`,
`usersDn` y `usernameLDAPAttribute` por los de su AD y queda funcionando igual.

## Notas de seguridad

- **LDAPS** (636) o StartTLS: la autenticación NO debe viajar en claro.
- **editMode READ_ONLY**: el sistema no modifica el directorio del organismo.
- Cuenta de servicio (`svc-rag`) con permisos **mínimos** de solo lectura.
- 100% on-premise: Keycloak y el AD están en la red interna; sin egress.
