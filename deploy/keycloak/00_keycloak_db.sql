-- Crea la base de datos de Keycloak para PERSISTENCIA (usuarios, sesiones, config,
-- federación AD/LDAP). Sin esto, Keycloak corre sobre H2 en memoria y pierde todo
-- lo creado en runtime al reiniciarse el contenedor.
--
-- Este script SOLO corre en el primer init del volumen de Postgres (deploys nuevos,
-- pgdata vacío). En un server YA en marcha, crear la base a mano (una vez):
--   docker exec deploy-postgres-1 psql -U rag -d rag -c "CREATE DATABASE keycloak OWNER rag;"
CREATE DATABASE keycloak OWNER rag;
