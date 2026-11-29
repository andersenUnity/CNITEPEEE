"""Общая часть лабораторных: расчёт установившихся и предельных режимов ЭЭС.

Модули:
    network   — схема сети, матрица узловых проводимостей Y;
    loads     — статические характеристики нагрузки (СХН);
    solvers   — итерационные методы решения УУР, учёт пределов Q генераторов;
    report    — баланс мощностей, таблица 1 (сравнение методов и RastrWin3);
    weighting — контролируемые сечения, ВИР, утяжеление режима;
    plotting  — графики сходимости и области устойчивости;
    io        — загрузка схемы (CSV / Excel), сохранение результатов.
"""

from . import io, loads, report
from .io import load_scheme, read_tables, save_excel
from .network import PQ, PV, SLACK, Network, admittance_matrix, build_network
from .solvers import (
    METHODS,
    PowerFlowResult,
    gauss,
    gauss_seidel,
    gradient,
    inverse_matrix,
    levenberg_marquardt,
    newton,
    solve,
)
from .weighting import Section, Trajectory, WeightingResult, region_boundary, weigh

__all__ = [
    "io", "loads", "report",
    "load_scheme", "read_tables", "save_excel",
    "PQ", "PV", "SLACK", "Network", "admittance_matrix", "build_network",
    "METHODS", "PowerFlowResult", "solve",
    "gauss", "gauss_seidel", "inverse_matrix", "newton", "gradient", "levenberg_marquardt",
    "Section", "Trajectory", "WeightingResult", "region_boundary", "weigh",
]
