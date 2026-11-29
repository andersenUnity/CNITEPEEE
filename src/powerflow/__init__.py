"""Общая часть лабораторных: расчёт установившихся и предельных режимов ЭЭС.

Исходные данные — input/scheme.py: элементы схемы задаются объектами
(Node, Line, Transformer, Shunt, Generator, Load) и добавляются в Scheme.

Модули:
    elements  — объекты элементов; каждый сам добавляет свой вклад в Y или S;
    core      — методы Ньютона, градиентный, Левенберга–Марквардта на массивах numpy
                (про объекты ничего не знает);
    model     — сборка Y, S(U), U0 из элементов, расчёт с пределами Q, перетоки;
    report    — таблицы: узлы, ветви, баланс, таблица 1, сравнение с RastrWin3, УУР;
    weighting — контролируемые сечения, ВИР, утяжеление режима;
    plotting  — график области устойчивости.
"""

from . import core, elements, model, report, weighting
from .core import EPS
from .elements import (
    Generator,
    Line,
    Load,
    LoadCharacteristic,
    Node,
    Scheme,
    Shunt,
    Transformer,
)
from .model import branch_flows, build_model, load_input, run_method, solve

__all__ = [
    "EPS",
    "Generator",
    "Line",
    "Load",
    "LoadCharacteristic",
    "Node",
    "Scheme",
    "Shunt",
    "Transformer",
    "branch_flows",
    "build_model",
    "core",
    "elements",
    "load_input",
    "model",
    "report",
    "run_method",
    "solve",
    "weighting",
]
