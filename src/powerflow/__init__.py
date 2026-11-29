"""Общая часть лабораторных: расчёт установившихся и предельных режимов ЭЭС.

Модули:
    network   — схема сети, матрица узловых проводимостей Y;
    loads     — статические характеристики нагрузки (СХН);
    solvers   — методы Ньютона, градиентный, Левенберга–Марквардта; пределы Q;
    report    — баланс мощностей, таблица 1 (сравнение методов и RastrWin3);
    weighting — контролируемые сечения, ВИР, утяжеление режима;
    plotting  — график области устойчивости;
    io        — загрузка схемы из трёх CSV RastrWin3 (узлы, ветви, нагрузки).
"""

from . import io, loads, report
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
    "EPS",
    "METHODS",
    "PQ",
    "PV",
    "SLACK",
    "Network",
    "PowerFlowResult",
    "Section",
    "Trajectory",
    "WeightingResult",
    "admittance_matrix",
    "build_network",
    "gradient",
    "io",
    "levenberg_marquardt",
    "load_scheme",
    "loads",
    "newton",
    "read_tables",
    "region_boundary",
    "report",
    "save_excel",
    "solve",
    "weigh",
]
