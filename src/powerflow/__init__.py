"""Расчётное ядро проекта: решение системы УУР тремя методами.

Исходные данные лежат в data/rastr_scheme.py (обычные переменные Python).
Модули только с функциями, без классов:
    iterations  — Ньютон, Зейделя, модифицированный Ньютон на массивах numpy;
    network     — данные → Y, S(U), U0, pv/pq, перетоки;
    tables      — Таблица 1, разности с RastrWin3, УУР;
    cli         — проведение расчёта и запись результатов.
"""

from . import iterations, network, tables
from .iterations import EPS
from .network import assemble_network, element_flows, solve, solve_iterations
from . import cli

__all__ = [
    "EPS",
    "assemble_network",
    "cli",
    "element_flows",
    "iterations",
    "network",
    "solve",
    "solve_iterations",
    "tables",
]
