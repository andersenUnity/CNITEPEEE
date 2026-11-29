"""Общая часть лабораторных: расчёт установившихся и предельных режимов ЭЭС.

Исходные данные — input/scheme.py (обычные переменные Python).

Модули (только функции, без классов):
    core      — методы Ньютона, градиентный, Левенберга–Марквардта на массивах numpy;
    model     — чтение данных, формирование Y, S(U), U0, расчёт с пределами Q, перетоки;
    report    — таблицы: узлы, ветви, баланс, таблица 1, сравнение с RastrWin3, УУР.
"""

from . import core, model, report
from .core import EPS
from .model import branch_flows, build_model, run_method, solve

__all__ = [
           "EPS",
           "branch_flows",
           "build_model",
           "core",
           "model",
           "report",
           "run_method",
           "solve",
       ]
