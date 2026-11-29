"""Общая часть лабораторных: расчёт установившихся и предельных режимов ЭЭС.

Модули:
    core      — расчётное ядро: методы на массивах numpy (без классов);
    network   — схема сети, матрица узловых проводимостей Y;
    loads     — статические характеристики нагрузки (СХН);
    solvers   — методы Ньютона, градиентный, Левенберга–Марквардта; пределы Q;
    report    — баланс мощностей, таблица 1 (сравнение методов и RastrWin3);
    weighting — контролируемые сечения, ВИР, утяжеление режима;
    plotting  — график области устойчивости;
    io        — загрузка схемы из трёх CSV RastrWin3 (узлы, ветви, нагрузки).
"""

from . import core, io, loads, report
from .io import load_scheme, read_tables, save_excel
from .network import PQ, PV, SLACK, Network, admittance_matrix, build_network
from .solvers import (
    EPS,
    METHODS,
    PowerFlowResult,
    gradient,
    levenberg_marquardt,
    newton,
    solve,
)
from .weighting import Section, Trajectory, WeightingResult, region_boundary, weigh

__all__ = [
    "core", "io", "loads", "report",
    "load_scheme", "read_tables", "save_excel",
    "PQ", "PV", "SLACK", "Network", "admittance_matrix", "build_network",
    "EPS", "METHODS", "PowerFlowResult", "solve", "newton", "gradient", "levenberg_marquardt",
    "Section", "Trajectory", "WeightingResult", "region_boundary", "weigh",
]
