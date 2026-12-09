"""plot_cluster_ridgeline_profundidad.py -- Ridgelines (KDE 1D apilados) de
tamano de cluster vs profundidad inicial.

Para cada cluster del estado final reconstruye la posicion inicial (``i=0``) de
sus particulas y grafica, por nivel discreto de tamano ``k``, la distribucion de
la profundidad inicial. El objetivo es ver si los clusters grandes se originan
mas profundo que los pequenos o si la eyeccion es mayormente superficial.

Metricas de profundidad (una figura por metrica y por caso ``(np, angulo)``):

1. ``d_cm0``: profundidad inicial del centro de masa del cluster
   (``d_cm0 = 100 um - z_cm0``).
2. ``d0_max``: ``max_i |z_i - d|`` sobre las particulas de lecho del cluster,
   con ``d = 100 um`` la superficie del lecho. Para un cluster de lecho todas
   las ``z_i <= d``, por lo que ``max_i |z_i - d| = d - min(z_i)`` (la
   particula mas enterrada).

Solo se grafican clusters **sin proyectil** (los que contienen material del
proyectil se excluyen). Dentro de cada figura, las filas son el factor de
llenado ``ff`` y las columnas la velocidad de impacto ``v``.

Cada nivel ``k`` (agrupado como ``1, 2, 3, 4, >= 5`` via ``clip(upper=5)``) se
dibuja como una cresta apilada:

- ``n >= 3``: KDE gaussiana 1D sobre ``log10(d)`` (``bw_method=0.35``),
  normalizada a la altura de la fila y rellena con ``fill_between``.
- ``1 <= n < 3``: los puntos individuales con ``scatter`` (sin KDE).
- ``n = 0``: solo la anotacion.

Se anota ``n`` a la derecha de cada fila y se superpone una linea ``o-`` que
conecta la mediana de profundidad de cada nivel ``k`` presente.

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
- ``figuras/<set>/plot_cluster_ridgeline_cm_np<n>_a<angulo>.jpg``
- ``figuras/<set>/plot_cluster_ridgeline_maxdist_np<n>_a<angulo>.jpg``

Uso::

    python3 plot_cluster_ridgeline_profundidad.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib import ticker
from scipy.stats import gaussian_kde

BASE = Path(__file__).resolve().parent
ROT_COLS = ["rot_angulo", "rot_eje_x", "rot_eje_y", "rot_eje_z"]
Z_SURFACE_UM = 100.0

# Discretizacion del tamano de cluster y geometria de las crestas.
LEVELS = [1, 2, 3, 4, 5]
LEVEL_LABELS = ["1", "2", "3", "4", r"$\geq 5$"]
SPACING = 1.0
RIDGE_H = 0.9
KDE_BW = 0.35
X_TICKS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

DATASETS = {
    "9_mov": {"procesados": BASE / "datos" / "procesados" / "9_mov"},
    "49_mov": {"procesados": BASE / "datos" / "procesados" / "49_mov"},
}

# Sets donde ademas de los niveles agrupados se grafica cada tamano de k
# por separado.
ALL_K_SETS = {"9_mov", "49_mov"}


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


def _draw_level(ax, depths: np.ndarray, baseline: float, color: str) -> None:
    """Dibuja una cresta (o puntos) para un nivel de ``k`` en ``baseline``.

    Devuelve la mediana de profundidad del nivel (o ``None`` si no hay datos).
    """
    d = depths[depths > 0]
    n = d.size
    if n == 0:
        return None

    median = float(np.median(d))

    if n >= 3:
        logd = np.log10(d)
        if np.std(logd) > 0:
            try:
                kde = gaussian_kde(logd, bw_method=KDE_BW)
                lo, hi = ax.get_xlim()
                grid = np.linspace(np.log10(lo), np.log10(hi), 300)
                dens = kde(grid)
                peak = dens.max()
                if np.isfinite(peak) and peak > 0:
                    dens = dens / peak * RIDGE_H
                    x = 10.0**grid
                    ax.fill_between(
                        x, baseline, baseline + dens,
                        color=color, alpha=0.55, linewidth=0, zorder=2,
                    )
                    ax.plot(
                        x, baseline + dens, color=color, lw=1.1, zorder=3,
                    )
                    return median
            except np.linalg.LinAlgError:
                pass
        # Fallback: datos degenerados (varianza nula) -> puntos.
    ax.scatter(
        d, np.full(n, baseline + 0.18 * RIDGE_H),
        s=26, color=color, edgecolors="black", linewidths=0.5, zorder=4,
    )
    return median


def _panel(
    ax,
    cell: pl.DataFrame,
    xcol: str,
    xlo: float,
    xhi: float,
    levels: list[int] = LEVELS,
    labels: list[str] = LEVEL_LABELS,
    grouped: bool = True,
) -> None:
    """Dibuja un panel de ridgelines y la linea de medianas."""
    ax.set_xscale("log")
    ax.set_xlim(xlo, xhi)

    d_all = cell[xcol].to_numpy()
    k_raw = cell["count"].to_numpy()
    k_plot = (
        np.clip(k_raw, levels[0], levels[-1]) if grouped else k_raw
    )
    colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.82, len(levels)))

    medians: list[float] = []
    y_med: list[float] = []
    n_by_level: list[int] = []

    for idx, level in enumerate(levels):
        baseline = idx * SPACING
        d_level = d_all[k_plot == level]
        n_by_level.append(int(d_level.size))
        color = colors[idx]

        median = _draw_level(ax, d_level, baseline, color)
        medians.append(np.nan if median is None else median)
        y_med.append(baseline + 0.42 * RIDGE_H)

        ax.text(
            0.985,
            baseline + 0.55 * RIDGE_H,
            f"n={d_level.size}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.5,
            color="0.25",
            bbox={"boxstyle": "round,pad=0.12", "fc": "white",
                  "ec": "none", "alpha": 0.85},
        )

    if not np.all(np.isnan(medians)):
        # Los NaN cortan la linea para no cruzar niveles sin datos.
        ax.plot(
            medians, y_med, "o-",
            color="black", lw=1.4, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.5, zorder=6,
        )

    present = [i for i, n in enumerate(n_by_level) if n > 0]
    if not present:
        ax.text(
            0.5, 0.5, "sin datos", transform=ax.transAxes,
            ha="center", va="center", fontsize=9, color="0.4",
        )

    ax.set_ylim(-0.25, (len(levels) - 1) * SPACING + RIDGE_H + 0.35)
    ax.set_yticks([i * SPACING for i in range(len(levels))])
    ax.set_yticklabels(labels, fontsize=8 if len(levels) > 8 else 9)
    ax.set_xticks([t for t in X_TICKS if xlo < t < xhi])
    ax.get_xaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.grid(True, axis="x", which="major", alpha=0.25)
    ax.grid(True, axis="y", which="major", alpha=0.12)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _make_figure(
    sub: pl.DataFrame,
    set_name: str,
    caso_txt: str,
    stem: str,
    xcol: str,
    xlabel: str,
    metric: str,
    all_k: bool,
) -> Path:
    """Construye una figura de ridgelines a partir de un subconjunto dado."""
    ffs = sorted(sub["ff"].unique().to_list())
    vels = sorted(sub["v"].unique().to_list())
    nrows, ncols = len(ffs), len(vels)

    if all_k:
        levels = sorted(int(k) for k in sub["count"].unique().to_list())
        labels = [str(k) for k in levels]
        grouped = False
        suffix = "_allk"
    else:
        levels, labels, grouped, suffix = LEVELS, LEVEL_LABELS, True, ""

    xmin = float(sub[xcol].min())
    xmax = float(sub[xcol].max())
    xlo = max(1e-3, xmin * 0.8)
    xhi = xmax * 1.25

    width = 3.1 * ncols + 0.6
    height = 3.0 * nrows + 1.5
    if all_k:
        width = max(width, 6.2)
        height = max(height, 0.34 * len(levels) + 2.0)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width, height),
        squeeze=False, sharex=True, sharey=True, constrained_layout=True,
    )

    for i, ff in enumerate(ffs):
        for j, v in enumerate(vels):
            ax = axes[i, j]
            cell = sub.filter((pl.col("ff") == ff) & (pl.col("v") == v))
            _panel(ax, cell, xcol, xlo, xhi, levels, labels, grouped)
            ax.set_title(f"$\\phi$={ff:.2f}, v={v} m/s", fontsize=10)

    fig.supxlabel(xlabel, fontsize=10)
    fig.supylabel("Tamano del cluster, $k$", fontsize=10)
    niveles_txt = (
        "cada tamano de $k$ por separado"
        if all_k
        else "niveles $k$ = 1, 2, 3, 4, $\\geq$ 5"
    )
    fig.suptitle(
        f"Ridgelines de clusters sin proyectil -- {caso_txt} ({niveles_txt})\n"
        f"crestas: KDE por nivel de $k$ (puntos si n $<$ 3); "
        f"linea negra: mediana de profundidad",
        fontsize=11.5,
    )

    fig_dir = BASE / "figuras" / set_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"{stem}{suffix}.jpg"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_case_figure(
    clusters: pl.DataFrame,
    set_name: str,
    np_val: int,
    angle: int,
    xcol: str,
    xlabel: str,
    metric: str,
    all_k: bool = False,
) -> Path:
    """Ridgelines para un caso ``(np, angulo)``: filas ff, columnas v."""
    sub = clusters.filter(
        (~pl.col("con_proyectil"))
        & (pl.col("np") == np_val)
        & (pl.col("angulo") == angle)
        & (pl.col(xcol) > 0)
    )
    return _make_figure(
        sub,
        set_name,
        f"caso np={np_val}, angulo={angle}$^\\circ$",
        f"plot_cluster_ridgeline_{metric}_np{np_val}_a{angle}",
        xcol,
        xlabel,
        metric,
        all_k,
    )


def make_summary_figure(
    clusters: pl.DataFrame,
    set_name: str,
    xcol: str,
    xlabel: str,
    metric: str,
    all_k: bool = False,
) -> Path:
    """Ridgelines sumando todos los casos; solo separa por ``ff`` y ``v``."""
    sub = clusters.filter(
        (~pl.col("con_proyectil")) & (pl.col(xcol) > 0)
    )
    return _make_figure(
        sub,
        set_name,
        "todas las configuraciones (np y angulo agrupados)",
        f"plot_cluster_ridgeline_{metric}_todas_ff_v",
        xcol,
        xlabel,
        metric,
        all_k,
    )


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
    metrics = [
        ("d_cm0", r"Profundidad inicial del CM, $d_{cm,0}$ [$\mu$m]", "cm"),
        (
            "d0_max",
            r"$\max_i |z_i - d|$ (particula de lecho mas alejada) [$\mu$m]",
            "maxdist",
        ),
    ]
    for np_val, angle in cases:
        for xcol, xlabel, metric in metrics:
            out = make_case_figure(
                clusters, name, np_val, angle, xcol, xlabel, metric,
            )
            print(f"  {out}")

        if name in ALL_K_SETS:
            for xcol, xlabel, metric in metrics:
                out = make_case_figure(
                    clusters, name, np_val, angle, xcol, xlabel, metric,
                    all_k=True,
                )
                print(f"  {out}")

    # Version agregada: todos los casos (np, angulo) juntos, solo ff y v.
    for xcol, xlabel, metric in metrics:
        out = make_summary_figure(clusters, name, xcol, xlabel, metric)
        print(f"  {out}")
    if name in ALL_K_SETS:
        for xcol, xlabel, metric in metrics:
            out = make_summary_figure(
                clusters, name, xcol, xlabel, metric, all_k=True,
            )
            print(f"  {out}")


def main() -> None:
    """Procesa ambos sets."""
    for name, cfg in DATASETS.items():
        process(name, cfg)


if __name__ == "__main__":
    main()
