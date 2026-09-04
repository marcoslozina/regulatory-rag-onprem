# Keycloak — login (OIDC) + RBAC para el RAG

Keycloak es el **identity provider**: ahí los usuarios se loguean (pantalla de login,
contra el AD/LDAP del organismo) y obtienen un JWT. La API NO tiene login propio;
**valida** ese JWT contra el JWKS de Keycloak y aplica los roles. 100% on-premise.

## Qué trae el realm pre-configurado (`realm-organismo.json`)

- **Realm:** `organismo`
- **Roles:** `admin`, `consultor`, `readonly` (los del `DEPLOYMENT_COMPLIANCE.md`)
- **Cliente:** `rag-api` (público; con direct-access-grants para pruebas/servicio)
- **Usuarios demo:** `consultor.demo` / `admin.demo` (password `demo`) — **borralos en producción**

## Levantarlo

Ya viene en `deploy/docker-compose.full.yml` (importa el realm al arrancar). Para
probarlo suelto:

```bash
docker run -d --name kc -p 8081:8080 \
  -e KC_BOOTSTRAP_ADMIN_USERNAME=admin -e KC_BOOTSTRAP_ADMIN_PASSWORD=<secreto> \
  -v "$PWD/deploy/keycloak/realm-organismo.json:/opt/keycloak/data/import/realm.json:ro" \
  quay.io/keycloak/keycloak:26.0 start-dev --import-realm
```

(En producción: `start` con HTTPS y `--hostname` configurado, NO `start-dev`.)

## Conectar la API a Keycloak (env)

```bash
RAG_AUTH_MODE=jwt
RAG_JWT_ALGORITHM=RS256
RAG_OIDC_JWKS_URL=http://keycloak:8080/realms/organismo/protocol/openid-connect/certs
RAG_OIDC_ISSUER=http://keycloak:8080/realms/organismo   # opcional, valida el emisor
```

## Integrar con el AD/LDAP del organismo (lo importante)

En la consola de Keycloak → realm `organismo` → **User Federation** → agregar
proveedor **LDAP** apuntando al Active Directory del organismo. Así los usuarios
**son los del directorio corporativo** (no se crean usuarios paralelos, requisito
del compliance §5). Luego, en **Realm roles** o por **grupos**, mapeás los grupos
del AD a los roles `admin` / `consultor` / `readonly`.

## Crear usuarios / asignar roles (sin AD)

Consola → Users → Add user → (Credentials: password) → Role mapping → asignar
`admin`/`consultor`/`readonly`. El rol viaja en el token (`realm_access.roles`) y la
API lo lee.

## Multi-organismo: base general + privados (claim `tenant`)

El RAG soporta un modelo **"base general + privados por organismo"**: hay un corpus
**base** que ven todos, y cada organismo puede tener documentos **privados** que solo
ve su gente. El aislamiento lo maneja la API a partir del claim **`tenant`** del token.

- El realm ya trae un **protocol mapper** (`tenant`) en el cliente `rag-api`: emite el
  claim `tenant` desde el **atributo de usuario** `tenant`. La API (`auth.py`) lo lee.
- **Base compartida = tenant `default`.** Un usuario **sin** atributo `tenant` cae a
  `default` → ve solo la base (comportamiento de instalación de un solo organismo).
- **Curador de la base:** un `admin` cuyo `tenant` es `default`. Es el ÚNICO que puede
  publicar documentos a la base compartida (el resto solo sube privados a su organismo).

### Dar de alta un organismo con docs privados

1. Consola → Users → (el usuario) → **Attributes** → agregar `tenant` = `acme`
   (o el slug del organismo). Por AD/LDAP: mapear un atributo del directorio (p. ej.
   el OU o un grupo) al atributo `tenant` con un **User Attribute mapper** en la
   federación.
2. Ese usuario, al consultar, verá **la base + los privados de `acme`**, nunca los
   de otro organismo. Al subir, su admin elige en la UI "Solo mi organismo" (→ `acme`)
   o, si fuera el curador, "Base compartida".
3. Verificar el claim en el token: `jq -R 'split(".")[1] | @base64d | fromjson' <<<"$TOKEN"`
   debe mostrar `"tenant": "acme"`.

> **Dos gotchas de Keycloak 26 (verificados en prod) al crear usuarios por kcadm:**
>
> 1. **Atributos no gestionados (si no, descarta `tenant`).** El User Profile
>    declarativo borra atributos no declarados. Habilitá la política una vez por realm:
>    ```bash
>    kcadm.sh update users/profile -r organismo -s 'unmanagedAttributePolicy=ADMIN_EDIT'
>    ```
>    (o declará `tenant` como atributo gestionado en el User Profile).
> 2. **`VERIFY_PROFILE` exige perfil completo.** Un usuario sin `firstName`/`lastName`
>    da `invalid_grant: "Account is not fully set up"`. Seteá nombre, apellido,
>    `emailVerified=true` y password `--temporary=false`.
>
> Alta completa de un organismo de prueba (lo que validamos e2e):
> ```bash
> kcadm.sh create users -r organismo -s username=acme.admin -s enabled=true \
>   -s emailVerified=true -s email=acme.admin@organismo.local \
>   -s firstName=Acme -s lastName=Admin -s 'attributes.tenant=["acme"]'
> kcadm.sh set-password -r organismo --username acme.admin --new-password '<pw>' --temporary=false
> kcadm.sh add-roles -r organismo --uusername acme.admin --rolename admin
> ```

## Probar el login (lo que validamos)

```bash
KC=http://localhost:8081/realms/organismo/protocol/openid-connect/token
TOKEN=$(curl -s -X POST "$KC" -d grant_type=password -d client_id=rag-api \
  -d username=consultor.demo -d password=demo | jq -r .access_token)
curl -H "Authorization: Bearer $TOKEN" http://localhost:8088/query ...
```

Validado end-to-end: sin token → 401; rol insuficiente → 403; rol correcto → 200.
