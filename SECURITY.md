# Política de seguridad

## Versiones soportadas

| Versión | Soporte |
|---|---|
| `main` (último commit) | ✅ |
| Última release (`v3.141`) | ✅ |
| Versiones anteriores | ❌ |

## Reportar una vulnerabilidad

**No abras un issue público.** Usá el reporte privado de GitHub:

<https://github.com/FabriTape/Tesis/security/advisories/new>

Si esa opción no está disponible, contactá a
[@FabriTape](https://github.com/FabriTape) para acordar un canal privado.

Incluí en el reporte:

- descripción del problema y su impacto;
- pasos para reproducirlo (comando, configuración y commit);
- versión de Python, sistema operativo y dependencias relevantes;
- si es posible, una propuesta de mitigación.

## Alcance

Este repositorio contiene código de análisis y scripts de simulación. Son
relevantes, por ejemplo:

- ejecución de código no deseada al leer archivos;
- path traversal o escritura fuera de las rutas previstas;
- dependencias comprometidas;
- exposición accidental de credenciales o datos privados.

No se consideran vulnerabilidades los errores en los resultados físicos ni la
falta de datos de simulación.

## Tiempos de respuesta

El mantenimiento es voluntario y sin SLA. Se intentará acusar recibo y coordinar
una divulgación responsable antes de publicar detalles del problema.
