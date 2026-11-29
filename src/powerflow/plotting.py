"""Графики для отчётов: сходимость методов, область устойчивости."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .solvers import PowerFlowResult
from .weighting import WeightingResult, region_boundary


def plot_convergence(results: list[PowerFlowResult], path: str | Path | None = None):
    """Невязка max|f| по итерациям для каждого метода."""
    figure, axes = plt.subplots(figsize=(7, 4))
    for result in results:
        iteration_numbers = range(1, len(result.residuals) + 1)
        axes.semilogy(iteration_numbers, result.residuals, marker="o", ms=3,
                      label=f"{result.method} ({result.iterations} ит.)")
    axes.set_xscale("log")  # градиентный метод делает тысячи итераций
    axes.set_xlabel("Номер итерации")
    axes.set_ylabel("Невязка max|f|, МВА")
    axes.set_title("Сходимость итерационных методов")
    axes.grid(True, which="both", alpha=0.3)
    axes.legend(fontsize=8)
    figure.tight_layout()
    if path:
        figure.savefig(path, dpi=150)
    return figure


def plot_region(results: list[WeightingResult], x: str, y: str,
                rastr_limits: pd.DataFrame | None = None, path: str | Path | None = None):
    """Траектории утяжеления и граница области устойчивости в координатах (x, y).

    rastr_limits — предельные точки RastrWin3: столбцы "ВИР", x, y.
    """
    figure, axes = plt.subplots(figsize=(7, 6))
    for result in results:
        points = result.points
        trajectory_line, = axes.plot(points[x], points[y], "-", lw=1, alpha=0.7)
        limit_x, limit_y = points[x].iloc[-1], points[y].iloc[-1]
        axes.plot(limit_x, limit_y, "o", color=trajectory_line.get_color())
        axes.annotate(result.trajectory.name, (limit_x, limit_y),
                      textcoords="offset points", xytext=(5, 5), fontsize=8)
    base = results[0].points.iloc[0]
    axes.plot(base[x], base[y], "ks", label="Исходный режим")
    boundary = region_boundary(results, x, y)
    axes.plot(boundary[x], boundary[y], "b-", lw=2, label="Граница (Python)")
    if rastr_limits is not None and len(rastr_limits):
        rastr_boundary = (rastr_limits.set_index("ВИР").reindex(boundary["ВИР"])
                          .dropna().reset_index())
        axes.plot(rastr_boundary[x], rastr_boundary[y], "r--", marker="x", ms=8, lw=1.5,
                  label="Граница (RastrWin)")
    axes.set_xlabel(f"{x}, МВт")
    axes.set_ylabel(f"{y}, МВт")
    axes.set_title("Граница области устойчивости")
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    if path:
        figure.savefig(path, dpi=150)
    return figure
