"""Общая часть лабораторных: расчёт установившихся и предельных режимов ЭЭС.

Исходные данные — input/scheme.py (обычные переменные Python).

Модули (только функции, без классов):
    core      — методы Ньютона, градиентный, Левенберга–Марквардта на массивах numpy;
    model     — чтение данных, формирование Y, S(U), U0, расчёт с пределами Q, перетоки;
    report    — таблицы: узлы, ветви, баланс, таблица 1, сравнение с RastrWin3, УУР;
    weighting — контролируемые сечения, ВИР, утяжеление режима;
    plotting  — график области устойчивости.
"""

from . import core, model, report, weighting
from .core import EPS
from .model import branch_flows, build_model, load_input, run_method, solve

__all__ = [
           "EPS",
           "branch_flows",
           "build_model",
           "core",
           "load_input",
           "model",
           "report",
           "run_method",
           "solve",
           "weighting",
]
