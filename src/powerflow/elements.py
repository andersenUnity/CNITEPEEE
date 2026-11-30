"""Элементы схемы замещения — объекты, которые задаются вручную в input/scheme.py.

Каждый элемент сам добавляет свой вклад в исходные матрицу и векторы:

    ветви, шунты   → add_to_Y(Y, index)            матрица узловых проводимостей
    генераторы     → add_to_S(S_gen, U0, index)    вектор генерации и начальных U
    нагрузки       → add_to_S(S_load, coef_P, coef_Q, index)

    index — {номер узла: номер строки матрицы}.

Единицы: напряжения — кВ, мощности — МВт / Мвар, R и X — Ом, G и B — мкСм.
Знаки проводимостей — аналитические: ёмкостная (линии, БСК) с плюсом,
индуктивная (намагничивание трансформаторов, реакторы) с минусом.

Схема (Scheme) — просто набор элементов; расчётное ядро (core.py) про эти
объекты ничего не знает и работает только с полученными массивами.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

MICRO = 1e-6            # мкСм → См


# ---------------------------------------------------------------------------
# Узлы
# ---------------------------------------------------------------------------


@dataclass
class Node:
    """Узел схемы: номер (как в RastrWin3) и номинальное напряжение, кВ."""
    number: int
    U_nom: float


@dataclass
class LoadCharacteristic:
    """СХН: P = Pн·(a0 + a1·u + a2·u²), Q = Qн·(b0 + b1·u + b2·u²), u = U/Uном."""
    P: tuple[float, float, float] = (1.0, 0.0, 0.0)
    Q: tuple[float, float, float] = (1.0, 0.0, 0.0)


CONSTANT_POWER = LoadCharacteristic()       # P, Q не зависят от U


# ---------------------------------------------------------------------------
# Ветви
# ---------------------------------------------------------------------------


@dataclass
class Line:
    """Линия, П-схема замещения: R + jX и ёмкостная проводимость B (по B/2 на конец)."""
    start: int
    end: int
    R: float            # Ом
    X: float            # Ом
    B: float = 0.0      # мкСм, ёмкостная — с плюсом
    on: bool = True     # False — ветвь отключена
    kind = "Линия"
    kt = None           # у линии коэффициента трансформации нет

    @property
    def name(self) -> str:
        return f"{self.kind} {self.start}-{self.end}"

    @property
    def y(self) -> complex:
        """Продольная проводимость y = 1/(R + jX), См."""
        return 1 / complex(self.R, self.X)

    @property
    def y_shunt(self) -> complex:
        """Поперечная проводимость всей линии jB, См (на каждый конец — половина)."""
        return 1j * self.B * MICRO

    def add_to_Y(self, Y: np.ndarray, index: dict[int, int]) -> str:
        i, j, y, half = index[self.start], index[self.end], self.y, self.y_shunt / 2
        Y[i, i] += y + half
        Y[j, j] += y + half
        Y[i, j] -= y
        Y[j, i] -= y
        return (f"{self.name}: y = {y:.5f}, jB/2 = {half:.6f} → "
                f"Y{self.start}{self.start}, Y{self.end}{self.end} += y + jB/2; "
                f"Y{self.start}{self.end} = Y{self.end}{self.start} −= y")

    def currents(self, Ui: complex, Uj: complex) -> tuple[complex, complex]:
        """Токи, втекающие в ветвь из узла начала и из узла конца (U в кВ → кА·√3)."""
        y, half = self.y, self.y_shunt / 2
        return y * (Ui - Uj) + half * Ui, y * (Uj - Ui) + half * Uj


@dataclass
class Transformer:
    """Трансформатор: Г-схема, сопротивление и G + jB приведены к началу (стороне ВН);
    идеальный трансформатор с Кт = U_конца / U_начала (может быть комплексным)."""
    start: int
    end: int
    R: float            # Ом
    X: float            # Ом
    G: float = 0.0      # мкСм
    B: float = 0.0      # мкСм, индуктивная (намагничивание) — с минусом
    kt: complex = 1.0
    on: bool = True
    kind = "Тр-р"

    @property
    def name(self) -> str:
        return f"{self.kind} {self.start}-{self.end}"

    @property
    def y(self) -> complex:
        return 1 / complex(self.R, self.X)

    @property
    def y_shunt(self) -> complex:
        """Проводимость намагничивания G + jB, См (в узле начала)."""
        return complex(self.G, self.B) * MICRO

    def add_to_Y(self, Y: np.ndarray, index: dict[int, int]) -> str:
        i, j, y, kt = index[self.start], index[self.end], self.y, complex(self.kt)
        Y[i, i] += y + self.y_shunt
        Y[j, j] += y / abs(kt) ** 2         # сначала модуль Кт, потом квадрат
        Y[i, j] -= y / kt
        Y[j, i] -= y / np.conj(kt)          # при вещественном Кт — то же, что Y[i, j]
        return (f"{self.name}: y = {y:.5f}, G + jB = {self.y_shunt:.7f}, Кт = {kt:.6g} → "
                f"Y{self.start}{self.start} += y + (G + jB); "
                f"Y{self.end}{self.end} += y/|Кт|² = {y / abs(kt) ** 2:.4f}; "
                f"Y{self.start}{self.end} −= y/Кт = {y / kt:.4f}; "
                f"Y{self.end}{self.start} −= y/conj(Кт)")

    def currents(self, Ui: complex, Uj: complex) -> tuple[complex, complex]:
        y, kt = self.y, complex(self.kt)
        return (y + self.y_shunt) * Ui - y / kt * Uj, y / abs(kt) ** 2 * Uj - y / np.conj(kt) * Ui


@dataclass
class Shunt:
    """Шунт в узле (БСК — B с плюсом, реактор — с минусом), мкСм."""
    node: int
    B: float
    G: float = 0.0
    on: bool = True

    @property
    def y(self) -> complex:
        return complex(self.G, self.B) * MICRO

    def add_to_Y(self, Y: np.ndarray, index: dict[int, int]) -> str:
        Y[index[self.node], index[self.node]] += self.y
        return f"Шунт в узле {self.node}: G + jB = {self.y:.6f} → Y{self.node}{self.node} += G + jB"


# ---------------------------------------------------------------------------
# Генераторы и нагрузки
# ---------------------------------------------------------------------------


@dataclass
class Generator:
    """Генератор с АРВ (PV-узел): заданы P и модуль U; Q — из расчёта в пределах Qmin…Qmax."""
    node: int
    P: float            # МВт
    U_set: float        # кВ
    Q_min: float = -np.inf
    Q_max: float = np.inf
    on: bool = True

    def add_to_S(self, S_gen: np.ndarray, U0: np.ndarray, index: dict[int, int],
                 fixed_q: float | None = None) -> str:
        """PV: в S идёт только P, а U0 узла = Uзад.
        Если генератор вышел на предел (fixed_q) — узел PQ с Q = предел."""
        i = index[self.node]
        if fixed_q is None:
            S_gen[i] += self.P
            U0[i] = self.U_set
            return f"Генератор {self.node} (PV): S{self.node} += {self.P:g}, U{self.node}(0) = {self.U_set:g} кВ"
        S_gen[i] += complex(self.P, fixed_q)
        return f"Генератор {self.node} (PQ, на пределе): S{self.node} += {self.P:g} {fixed_q:+g}j"


@dataclass
class Load:
    """Нагрузка: P, Q при Uном и СХН."""
    node: int
    P: float            # МВт
    Q: float            # Мвар
    characteristic: LoadCharacteristic = field(default_factory=LoadCharacteristic)
    on: bool = True

    def add_to_S(self, S_load: np.ndarray, coef_P: np.ndarray, coef_Q: np.ndarray,
                 index: dict[int, int]) -> str:
        i = index[self.node]
        S_load[i] += complex(self.P, self.Q)
        coef_P[i], coef_Q[i] = self.characteristic.P, self.characteristic.Q
        return (f"Нагрузка {self.node}: Sн{self.node} += {self.P:g} + {self.Q:g}j, "
                f"СХН P{self.characteristic.P}, Q{self.characteristic.Q}")


# ---------------------------------------------------------------------------
# Схема
# ---------------------------------------------------------------------------


@dataclass
class Scheme:
    """Набор элементов схемы. Элементы добавляются вручную: scheme.add(Line(...), ...)."""
    base: int                   # номер базисно-балансирующего узла
    U_base: float               # кВ
    delta_base: float = 0.0     # град
    nodes: list[Node] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    transformers: list[Transformer] = field(default_factory=list)
    shunts: list[Shunt] = field(default_factory=list)
    generators: list[Generator] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    rastr: dict | None = None   # результаты RastrWin3 для сравнения

    def add(self, *elements) -> Scheme:
        """Добавить элементы. В узле может быть не больше одного генератора
        и одной нагрузки; номера узлов не повторяются."""
        for element in elements:
            if type(element) not in _LISTS:
                raise TypeError(f"Неизвестный элемент схемы: {element!r}")
            getattr(self, _LISTS[type(element)]).append(element)
            self.check_unique()
        return self

    def check_unique(self) -> None:
        """Один узел — один номер, не больше одного генератора и одной нагрузки."""
        for numbers, message in (
                ([n.number for n in self.nodes], "Узлы {} заданы больше одного раза"),
                ([g.node for g in self.generators],
                 "В узлах {} задано несколько генераторов — в узле может быть только один генератор"),
                ([load.node for load in self.loads],
                 "В узлах {} задано несколько нагрузок — в узле может быть только одна нагрузка")):
            repeated = sorted({number for number in numbers if numbers.count(number) > 1})
            if repeated:
                raise ValueError(message.format(repeated))

    @property
    def branches(self) -> list[Line | Transformer]:
        return [*self.lines, *self.transformers]

    def node(self, number: int) -> Node:
        return next(node for node in self.nodes if node.number == number)

    def generator(self, node: int) -> Generator | None:
        return next((g for g in self.generators if g.node == node), None)

    def load(self, node: int) -> Load | None:
        return next((load for load in self.loads if load.node == node), None)

    def copy(self) -> Scheme:
        return copy.deepcopy(self)

    def active(self) -> tuple[Scheme, list[int]]:
        """Рабочая часть схемы — как в RastrWin3 при отключении ветвей.

        Берутся только включённые элементы (on=True). Узлы, которые после
        отключения ветвей не связаны с базисным узлом, отключаются вместе со
        всеми своими генераторами, нагрузками и шунтами.
        Возвращает (рабочая схема, номера отключённых узлов).
        """
        neighbours = {node.number: set() for node in self.nodes}
        for branch in self.branches:
            if branch.on:
                neighbours[branch.start].add(branch.end)
                neighbours[branch.end].add(branch.start)
        reached, frontier = {self.base}, [self.base]
        while frontier:
            for neighbour in neighbours[frontier.pop()]:
                if neighbour not in reached:
                    reached.add(neighbour)
                    frontier.append(neighbour)

        def keep(elements):
            return [e for e in elements if e.on and getattr(e, "node", getattr(e, "start", None)) in reached]

        part = Scheme(self.base, self.U_base, self.delta_base,
                      nodes=[node for node in self.nodes if node.number in reached],
                      lines=keep(self.lines), transformers=keep(self.transformers),
                      shunts=keep(self.shunts), generators=keep(self.generators),
                      loads=keep(self.loads), rastr=self.rastr)
        return part, [node.number for node in self.nodes if node.number not in reached]


_LISTS = {Node: "nodes", Line: "lines", Transformer: "transformers", Shunt: "shunts",
          Generator: "generators", Load: "loads"}
