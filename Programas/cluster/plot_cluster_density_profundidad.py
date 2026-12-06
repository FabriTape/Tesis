"""plot_cluster_density_profundidad.py -- Densidad de tamano de cluster vs
profundidad inicial.

Para cada cluster del estado final reconstruye la posicion inicial (``i=0``) de
sus particulas y arma dos figuras de densidad (histograma 2D):

1. ``x = d_cm0``: profundidad inicial del centro de masa del cluster
   (``d_cm0 = 100 um - z_cm0``).
2. ``x = d0_max``: ``max|z_i - d|`` sobre las particulas de lecho del cluster,
   con ``d = 100 um`` la superficie del lecho. Como para un cluster de lecho
   todas las ``z_i <= d``, ``max|z_i - d| = d - min(z_i)`` (la particula mas
   enterrada).

En ambos casos ``y = count`` (tamano del cluster ``k``). Solo se grafican
clusters **sin proyectil**; los que contienen material del proyectil se
excluyen.

Los datos se separan por caso ``(np, angulo)`` en figuras distintas; dentro de
cada figura, las filas son el factor de llenado ``ff`` y las columnas la
velocidad de impacto ``v``.

Definiciones
------------
- ``z`` es altura [m]: la superficie del lecho esta en ``z ~= 100 um`` y el
  proyectil arranca en ``z ~= 152 um``.
- La union ``i_max -> i=0`` usa la clave completa de simulacion
  (``np, angulo, ff, v, posx, posy, rot_*``) mas ``id``. Si se omite alguna de
  esas columnas se mezclan simulaciones distintas y los tamanos se inflan.

Salidas
-------
- ``datos/procesados/<set>/clusters_z0.csv``: tabla por cluster.
- ``figuras/<set>/plot_cluster_density_cm_<caso>.png``
- ``figuras/<set>/plot_cluster_density_maxdist_<caso>.png``

Uso::

    python3 plot_cluster_density_profundidad.py

Solo usa Polars, NumPy y Matplotlib (sin seaborn/scipy/sklearn/pandas), por lo
que la densidad se estima con un histograma 2D (no hay KDE disponible).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import ticker
from matplotlib.colors import LogNorm

BASE = Path(__file__).resolve().parent
ROT_COLS = ["rot_angulo", "rot_eje_x", "rot_eje_y", "rot_eje_z"]
Z_SURFACE_UM = 100.0
X_MAX_UM = 16.0
N_X_BINS = 24
SPARSE_N = 30

DATASETS = {
    "9_mov": {"procesados": BASE / "datos" / "procesados" / "9_mov"},
    "49_mov": {"procesados": BASE / "datos" / "procesados" / "49_mov"},
}


def _bool_col(df: pl.DataFrame, name: str) -> pl.Expr:
    """Devuelve ``name`` como expresion booleana, tolerando bool o texto."""
    if name not in df.columns:
        return pl.lit(False)
    if df.schema[name] == pl.Boolean:
        return pl.col(name).fill_null(False)
    return (
        pl.col(name)
        .cast(pl.Utf8)
        .str.to_lowercase()
        .is_in(["true", "1"])
        .fill_null(False)
    )


def _sim_key(df: pl.DataFrame) -> list[str]:
    """Columnas que identifican una simulacion (incluye rotaciones presentes)."""
    return ["np", "angulo", "ff", "v", "posx", "posy"] + [
        c for c in ROT_COLS if c in df.columns
    ]


def build_cluster_table(df: pl.DataFrame) -> pl.DataFrame:
    """Tabla por cluster con profundidades iniciales del CM y de su particula
    mas enterrada.

    Replica la mascara de ``extract_cluster_data`` en ``generador_figuras.py``:
    al timestep final, particulas de lecho (``type == 1``) o del proyectil
    erosionado (``proyectil_erosion == True``).
    """
    df = df.with_columns(pl.col("vel0").abs().alias("v"))
    key = _sim_key(df)
    i_max = df["i"].max()

    i0 = (
        df.filter(pl.col("i") == 0)
        .select(key + ["id", "z"])
        .rename({"z": "z0"})
    )
    mask = (pl.col("i") == i_max) & (
        (pl.col("type") == 1) | _bool_col(df, "proyectil_erosion")
    )
    final = df.filter(mask)

    joined = final.join(i0, on=key + ["id"], how="left")
    missing = joined["z0"].null_count()
    if missing:
        raise RuntimeError(
            f"{missing} particulas finales sin posicion inicial; "
            "revisar la clave de union"
        )

    clusters = joined.group_by(key + ["cluster"]).agg(
        pl.len().alias("count"),
        pl.col("z0").mean().alias("z_cm0"),
        pl.col("z0").min().alias("z0_min"),
        (pl.col("type") == 2).sum().alias("n_proy"),
    )
    return clusters.with_columns(
        (Z_SURFACE_UM - pl.col("z_cm0") * 1e6).alias("d_cm0"),
        (Z_SURFACE_UM - pl.col("z0_min") * 1e6).alias("d0_max"),
        (pl.col("n_proy") > 0).alias("con_proyectil"),
    )


def _validate_against_cache(clusters: pl.DataFrame, cache: Path) -> None:
    """Chequea que los clusters y sus tamanos coincidan con ``df_cluster.csv``."""
    dc = pl.read_csv(cache / "df_cluster.csv")
    key = [
        c
        for c in ["np", "angulo", "ff", "v", "posx", "posy"] + ROT_COLS
        if c in dc.columns
    ]
    left = clusters.select(key + ["cluster", "count"])
    right = dc.select(key + ["cluster", "count"]).rename({"count": "count_dc"})
    check = left.join(right, on=key + ["cluster"], how="full", coalesce=True)
    unmatched = check.filter(
        pl.col("count").is_null() | pl.col("count_dc").is_null()
    ).height
    different = check.filter(pl.col("count") != pl.col("count_dc")).height
    if unmatched or different:
        raise RuntimeError(
            f"tabla derivada no coincide con df_cluster.csv "
            f"(sin match: {unmatched}, discrepancias: {different})"
        )
    print(f"  validacion df_cluster.csv: {check.height} clusters, ok")


def _x_edges() -> np.ndarray:
    """Bordes de bins en profundidad: finos cerca de 0, geometricos en la cola."""
    geom = np.geomspace(0.02, X_MAX_UM, N_X_BINS)
    return np.unique(np.concatenate([[0.0], geom]))


def _density(
    x: np.ndarray, k: np.ndarray, xedges: np.ndarray, yedges: np.ndarray
) -> np.ma.MaskedArray:
    """Histograma 2D con los ceros enmascarados (fondo blanco)."""
    hist, _, _ = np.histogram2d(x, k, bins=[xedges, yedges])
    return np.ma.masked_where(hist.T == 0, hist.T)


def _panel(ax, sub: pl.DataFrame, xcol: str, xedges, yedges, norm, cmap) -> None:
    """Dibuja un panel de densidad y anota ``n``."""
    x = sub[xcol].to_numpy()
    k = sub["count"].cast(pl.Float64).to_numpy()
    n = sub.height

    if n:
        mesh = ax.pcolormesh(
            xedges, yedges, _density(x, k, xedges, yedges),
            cmap=cmap, norm=norm, shading="flat",
        )
    else:
        mesh = None
        ax.text(
            0.5, 0.5, "sin datos", transform=ax.transAxes,
            ha="center", va="center", fontsize=9, color="0.4",
        )

    if 0 < n < SPARSE_N:
        ax.scatter(
            x, k, s=8, facecolors="none", edgecolors="black",
            linewidths=0.5, zorder=3,
        )

    ax.text(
        0.02, 0.97, f"n={n}", transform=ax.transAxes,
        ha="left", va="top", fontsize=8, color="0.25",
    )
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, X_MAX_UM * 1.03)
    ax.set_ylim(yedges[0], yedges[-1])
    ax.set_xticks([0, 0.3, 1, 3, 10])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    yticks = [v for v in [1, 2, 3, 5, 10, 15, 20, 25, 30] if v <= yedges[-1]]
    ax.set_yticks(yticks)
    ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.grid(alpha=0.2, which="both")
    return mesh


def make_case_figure(
    clusters: pl.DataFrame, set_name: str, np_val: int, angle: int,
    xcol: str, xlabel: str, metric: str,
) -> Path:
    """Figura de densidad para un caso ``(np, angulo)``: filas ff, columnas v."""
    sub = clusters.filter(
        (~pl.col("con_proyectil"))
        & (pl.col("np") == np_val)
        & (pl.col("angulo") == angle)
    )
    ffs = sorted(sub["ff"].unique().to_list())
    vels = sorted(sub["v"].unique().to_list())
    nrows, ncols = len(ffs), len(vels)

    xedges = _x_edges()
    kmax = int(sub["count"].max()) if sub.height else 1
    yedges = np.arange(0.5, kmax + 1.5, 1.0)

    # Normalizacion global de color para comparar todos los paneles.
    vmax = 1.0
    for ff in ffs:
        for v in vels:
            cell = sub.filter((pl.col("ff") == ff) & (pl.col("v") == v))
            if cell.height:
                vmax = max(vmax, float(np.max(_density(
                    cell[xcol].to_numpy(),
                    cell["count"].cast(pl.Float64).to_numpy(),
                    xedges, yedges,
                ))))
    norm = LogNorm(vmin=1.0, vmax=vmax)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("white")

    width = max(4.0, 3.6 * ncols)
    height = max(3.2, 3.1 * nrows)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width + 1.2, height),
        squeeze=False, sharex=True, sharey=True, constrained_layout=True,
    )

    mesh = None
    for i, ff in enumerate(ffs):
        for j, v in enumerate(vels):
            ax = axes[i, j]
            cell = sub.filter((pl.col("ff") == ff) & (pl.col("v") == v))
            m = _panel(ax, cell, xcol, xedges, yedges, norm, cmap)
            if m is not None:
                mesh = m
            ax.set_title(f"$\\phi$={ff:.2f}, v={v} m/s", fontsize=10)
            if i == nrows - 1:
                ax.set_xlabel(xlabel, fontsize=10)
            if j == 0:
                ax.set_ylabel("Tamano del cluster, $k$", fontsize=10)

    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), pad=0.01)
        cbar.set_label("n de clusters por celda", fontsize=10)

    fig.suptitle(
        f"Densidad de clusters sin proyectil -- caso np={np_val}, "
        f"angulo={angle}$^\\circ$\n{xlabel}",
        fontsize=12,
    )
    fig_dir = BASE / "figuras" / set_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"plot_cluster_density_{metric}_np{np_val}_a{angle}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def process(name: str, cfg: dict) -> None:
    """Construye la tabla, la guarda, valida y genera las figuras de un set."""
    print(f"== {name}")
    df = pl.read_csv(
        cfg["procesados"] / "df_proyectil.csv", infer_schema_length=10000
    )
    clusters = build_cluster_table(df)
    _validate_against_cache(clusters, cfg["procesados"])

    out_csv = cfg["procesados"] / "clusters_z0.csv"
    clusters.sort(["np", "angulo", "ff", "v", "posx", "posy", "cluster"]).write_csv(
        out_csv
    )
    print(f"  {out_csv}: {clusters.height} filas")

    cases = (
        clusters.filter(~pl.col("con_proyectil"))
        .select(["np", "angulo"]).unique().sort(["np", "angulo"]).rows()
    )
    for np_val, angle in cases:
        out = make_case_figure(
            clusters, name, np_val, angle,
            "d_cm0",
            r"Profundidad inicial del CM, $d_{cm,0}$ [$\mu$m]",
            "cm",
        )
        print(f"  {out}")
        out = make_case_figure(
            clusters, name, np_val, angle,
            "d0_max",
            r"$\max_i |z_i - d|$ (particula de lecho mas alejada) [$\mu$m]",
            "maxdist",
        )
        print(f"  {out}")


def main() -> None:
    """Procesa ambos sets."""
    for name, cfg in DATASETS.items():
        process(name, cfg)


if __name__ == "__main__":
    main()
