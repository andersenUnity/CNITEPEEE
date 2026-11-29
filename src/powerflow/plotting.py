"""Графики для отчётов: сходимость методов, область устойчивости."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .solvers import PowerFlowResult
from .weighting import WeightingResult, region_boundary


def plot_convergence(results: list[PowerFlowResult], path: str | Path | None = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    for res in results:
        ax.semilogy(range(1, len(res.history) + 1), res.history, marker="o", ms=3,
                    label=f"{res.method} ({res.iterations} ит.)")
    ax.set_xscale("log")  # градиентный метод делает тысячи итераций
    ax.set_xlabel("Номер итерации")
    ax.set_ylabel("Невязка (кВ или МВА)")
    ax.set_title("Сходимость итерационных методов")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_region(results: list[WeightingResult], x: str, y: str,
                rastr: pd.DataFrame | None = None, path: str | Path | None = None):
    """Траектории утяжеления и граница области устойчивости в координатах (x, y).

    rastr — предельные точки RastrWin3: столбцы "ВИР", x, y.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in results:
        p = r.points
        line, = ax.plot(p[x], p[y], "-", lw=1, alpha=0.7)  # траектория утяжеления
        ax.plot(p[x].iloc[-1], p[y].iloc[-1], "o", color=line.get_color())
        ax.annotate(r.trajectory.name, (p[x].iloc[-1], p[y].iloc[-1]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    base = results[0].points.iloc[0]
    ax.plot(base[x], base[y], "ks", label="Исходный режим")
    b = region_boundary(results, x, y)
    ax.plot(b[x], b[y], "b-", lw=2, label="Граница (Python)")
    if rastr is not None and len(rastr):
        rb = rastr.set_index("ВИР").reindex(b["ВИР"]).dropna().reset_index()
        ax.plot(rb[x], rb[y], "r--", marker="x", ms=8, lw=1.5, label="Граница (RastrWin)")
    ax.set_xlabel(f"{x}, МВт")
    ax.set_ylabel(f"{y}, МВт")
    ax.set_title("Граница области устойчивости")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
