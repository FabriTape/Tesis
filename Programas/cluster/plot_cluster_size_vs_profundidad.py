"""plot_cluster_size_vs_profundidad.py -- Tamano del cluster vs profundidad inicial.

Para cada cluster del estado final reconstruye la posicion inicial (``i=0``) de
sus particulas y grafica el tamano del cluster (``count``) contra la profundidad
inicial de su centro de masa. Los clusters se separan en dos paneles: los que
solo contienen material del lecho y los que contienen material del proyectil.

Definiciones
------------
- ``z`` es altura [m]: la superficie del lecho esta en ``z ~= 100 um`` y el
  proyectil arranca en ``z ~= 152 um``.
- Profundidad inicial del CM: ``d_cm0 = 100 um - z_cm0`` (positiva hacia
  abajo). Los valores negativos indican material que arranco por encima de la
  superficie del lecho (proyectil).
- Profundidad de la particula mas enterrada: ``d0_max = 100 um - min(z0)``.

La union ``i_max -> i=0`` usa la clave completa de simulacion
(``np, angulo, ff, v, posx, posy, rot_*``) mas ``id``. Si se omite alguna de
esas columnas se mezclan simulaciones distintas y los tamanos se inflan.

Salidas
-------
- ``datos/procesados/<set>/clusters_z0.csv``: tabla por cluster.
- ``figuras/<set>/plot_cluster_size_vs_profundidad.png``: figura de 2 paneles.

Uso::

    python3 plot_cluster_size_vs_profundidad.py

Solo usa Polars, NumPy y Matplotlib (sin seaborn/scipy/pandas).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import ticker

BASE = Path(__file__).resolve().parent
ROT_COLS = ["rot_angulo", "rot_eje_x", "rot_eje_y", "rot_eje_z"]
Z_SURFACE_UM = 100.0
N_BINS = 10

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


def _bin_stats(
    d: np.ndarray, size: np.ndarray, n_bins: int = N_BINS
) -> dict[str, np.ndarray]:
    """Media, SEM y maximo del tamano en bins por cuantiles de profundidad."""
    edges = np.unique(np.quantile(d, np.linspace(0.0, 1.0, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([d.min(), d.max() + 1e-9])
    idx = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, edges.size - 2)

    centers, means, sems, maxima, counts = [], [], [], [], []
    for b in range(edges.size - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        vals = size[m]
        centers.append(float(np.median(d[m])))
        means.append(float(vals.mean()))
        sems.append(float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan)
        maxima.append(float(vals.max()))
        counts.append(n)

    return {
        "x": np.array(centers),
        "mean": np.array(means),
        "sem": np.array(sems),
        "max": np.array(maxima),
        "n": np.array(counts),
    }


def _panel(ax, sub: pl.DataFrame, titulo: str, color: str) -> None:
    """Dibuja un panel: puntos crudos + media +/- SEM + maximo por bin."""
    d = sub["d_cm0"].to_numpy()
    size = sub["count"].cast(pl.Float64).to_numpy()
    n_bins = min(N_BINS, max(3, sub.height // 10))
    stats = _bin_stats(d, size, n_bins)

    # Nube cruda de fondo (transparente) para no ocultar la dispersion real.
    ax.scatter(d, size, s=6, color=color, alpha=0.15, linewidths=0, zorder=1)

    x = stats["x"]
    ax.errorbar(
        x,
        stats["mean"],
        yerr=stats["sem"],
        fmt="o-",
        color=color,
        lw=2,
        ms=5,
        capsize=3,
        elinewidth=1,
        label="media $\\pm$ SEM",
        zorder=3,
    )
    ax.plot(
        x,
        stats["max"],
        "s--",
        color="0.35",
        lw=1.4,
        ms=5,
        label="maximo por bin",
        zorder=2,
    )

    for xi, ni, mi in zip(x, stats["n"], stats["mean"]):
        ax.annotate(
            f"n={int(ni)}",
            (xi, mi),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
            color="0.25",
        )

    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 5, 10, 20, 30])
    ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_ylim(0.9, max(2.0, size.max() * 1.6))
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_title(f"{titulo}\n({sub.height} clusters)", fontsize=12)
    ax.set_xlabel(
        r"Profundidad inicial del CM, $d_{cm,0}=100\,\mu m-z_{cm,0}$ [$\mu$m]",
        fontsize=11,
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, loc="upper left", frameon=False)


def make_figure(clusters: pl.DataFrame, cfg: dict) -> Path:
    """Genera la figura de dos paneles (solo lecho / con proyectil)."""
    bed = clusters.filter(~pl.col("con_proyectil"))
    proj = clusters.filter(pl.col("con_proyectil"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    _panel(axes[0], bed, "Clusters solo de lecho", "tab:blue")
    _panel(axes[1], proj, "Clusters con proyectil", "tab:red")
    axes[0].set_ylabel("Tamano del cluster, $count$", fontsize=11)

    fig.suptitle(
        "Tamano del cluster vs profundidad inicial del material erosionado",
        fontsize=14,
    )
    fig_dir = BASE / "figuras" / cfg["name"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "plot_cluster_size_vs_profundidad.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def process(name: str, cfg: dict) -> None:
    """Construye la tabla, la guarda, valida y genera la figura de un set."""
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

    out_png = make_figure(clusters, {"name": name})
    print(f"  {out_png}")


def main() -> None:
    """Procesa ambos sets."""
    for name, cfg in DATASETS.items():
        process(name, cfg)


if __name__ == "__main__":
    main()
