# Contribuir a Tesis

¡Gracias por tu interés! Este repositorio contiene el código y la documentación
de mi tesis de licenciatura en Física, publicado bajo **GPL-3.0**. Las
contribuciones son bienvenidas: reportes de errores, mejoras de documentación,
correcciones y nuevas funcionalidades.

Al participar aceptás cumplir el [Código de conducta](CODE_OF_CONDUCT.md).

## Antes de abrir un issue o un PR

- Buscá si ya existe un issue o PR similar.
- Para cambios grandes (nuevas funcionalidades, refactors), abrí primero un
  issue para discutir el alcance y evitar trabajo duplicado.
- No incluyas credenciales, datos personales ni archivos pesados de simulación.

## Reportar errores

Usá la plantilla de [reporte de error](.github/ISSUE_TEMPLATE/bug_report.yml) e
incluí:

- versión de Python y sistema operativo;
- commit o release afectado (`git rev-parse --short HEAD`);
- comando exacto y configuración usada;
- comportamiento esperado vs. observado;
- log o traza de error (sin datos sensibles).

Para problemas de seguridad **no abras un issue público**: seguí
[SECURITY.md](SECURITY.md).

## Entorno de desarrollo

Requiere Python ≥ 3.11.

```bash
git clone git@github.com:FabriTape/Tesis.git
cd Tesis

# Opción A: venv + pip
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e Programas/CARBOXI

# Opción B: uv (recomendada si no tenés permisos de sistema)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e Programas/CARBOXI
```

`OVITO`, `polars`, `matplotlib` y `numpy` son dependencias de CARBOXI. Algunos
flujos de simulación (LAMMPS + Slurm) solo se pueden probar en el cluster.

## Flujo de trabajo

1. Hacé un fork (contribuciones externas) o una rama corta desde `main`
   (mantenedores).
2. Nombrá la rama según el cambio: `feat/...`, `fix/...`, `docs/...`,
   `refactor/...`, `test/...`.
3. Mantené cada PR chico y con un solo objetivo.
4. Escribí commits en formato
   [Conventional Commits](https://www.conventionalcommits.org/es/v1.0.0/):
   `feat(cluster): ...`, `fix(carboxi): ...`, `docs: ...`, `chore: ...`.
5. Abrí el PR contra `main`. La rama `desarrollo` se reserva para
   funcionalidades grandes (p. ej. LENGA+) y no se mergea directamente a
   `main`.

## Antes de enviar un PR

- Compilá los archivos que tocaste:

  ```bash
  python3 -m py_compile $(git diff --name-only --diff-filter=ACM | grep '\.py$')
  ```

- Pasá el linter si lo tenés instalado: `ruff check .`.
- Ejecutá el script o pipeline afectado sobre un caso chico y contá el
  resultado en el PR.
- Si agregás tests, corré `python3 -m pytest`.
- No commitees datos generados: `*.csv`, `*.parquet`, `*.pdf`, `*.out`,
  `*.data` y `*.dump` están en `.gitignore`. Las figuras versionadas deben ser
  reproducibles con un script.
- Actualizá el `README.md` o los docstrings si cambia el uso.

## Estilo de código

- PEP 8, indentación de 4 espacios, Python ≥ 3.11.
- Comentarios y docstrings en español; identificadores en `snake_case`.
- Type hints cuando aporten claridad.
- Evitá rutas absolutas y parámetros mágicos: usá `config.toml`.
- Documentá unidades y supuestos (µm, m/s, etc.), y los comandos exactos para
  reproducir cada resultado.

## Licencia de las contribuciones

Al enviar un PR aceptás que tu contribución se distribuya bajo la licencia
GPL-3.0 del repositorio.

## Contacto

Dudas generales: abrí un issue. Mantenedor:
[@FabriTape](https://github.com/FabriTape).
