"""Элементы схемы замещения — объекты, которые задаются вручную в input/scheme.py.

Элементы неизменяемые (frozen): после создания их поля не меняются.
Изменённый элемент — новый объект: dataclasses.replace(line, on=False).
Значения проверяются при создании (__post_init__): например, ёмкостная
проводимость линии с минусом (знак RastrWin3) сразу даёт ошибку.

Каждый элемент только отдаёт свой вклад и ничего не меняет:

    admittance()    ветви, шунты: (узлы, матрица вклада) — 2×2 у ветви, 1×1 у шунта
    generation()    генератор: (узел, Pг или Pг + jQпред)
    nominal_load()  нагрузка: (узел, Pн + jQн при Uном)
    describe()      текст вклада для вывода в задании 1

Матрицу Y и векторы S из этих вкладов собирает model.py: создаёт их один раз
и вписывает вклады в ячейки своих узлов.

Единицы: напряжения — кВ, мощности — МВт / Мвар, R и X — Ом, G и B — мкСм.
Знаки проводимостей — аналитические: ёмкостная (линии, БСК) с плюсом,
индуктивная (намагничивание трансформаторов, реакторы) с минусом.

Схема (Scheme) — набор элементов; расчётное ядро (core.py) про эти объекты
ничего не знает и работает только с полученными массивами.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import ClassVar, TypedDict

import numpy as np
from numpy.typing import NDArray

MICRO = 1e-6            # мкСм → См

ComplexMatrix = NDArray[np.complex128]
Coefficients = tuple[float, float, float]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# ---------------------------------------------------------------------------
# Узлы
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Node:
    """Узел схемы: номер (как в RastrWin3) и номинальное напряжение, кВ."""
    number: int
    U_nom: float

    def __post_init__(self) -> None:
        _require(self.U_nom > 0, f"Узел {self.number}: Uном должно быть > 0")


@dataclass(frozen=True)
class LoadCharacteristic:
    """СХН: P = Pн·(a0 + a1·u + a2·u²), Q = Qн·(b0 + b1·u + b2·u²), u = U/Uном."""
    P: Coefficients = (1.0, 0.0, 0.0)
    Q: Coefficients = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        for name, coefficients in (("P", self.P), ("Q", self.Q)):
            _require(math.isclose(sum(coefficients), 1.0, abs_tol=1e-6),
                     f"СХН {name}{coefficients}: сумма коэффициентов должна быть 1 "
                     "(при U = Uном нагрузка равна номинальной)")


CONSTANT_POWER = LoadCharacteristic()       # P, Q не зависят от U


# ---------------------------------------------------------------------------
# Ветви
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Line:
    """Линия, П-схема замещения: R + jX и ёмкостная проводимость B (по B/2 на конец)."""
    start: int
    end: int
    R: float            # Ом
    X: float            # Ом
    B: float = 0.0      # мкСм, ёмкостная — с плюсом
    on: bool = True     # False — ветвь отключена
    kind: ClassVar[str] = "Линия"

    def __post_init__(self) -> None:
        _require(self.start != self.end, f"{self.name}: начало и конец совпадают")
        _require(self.R >= 0 and self.X >= 0 and (self.R, self.X) != (0, 0),
                 f"{self.name}: нужно R ≥ 0, X ≥ 0 и R + jX ≠ 0")
        _require(self.B >= 0, f"{self.name}: ёмкостная B должна быть ≥ 0 "
                              "(знаки аналитические, в RastrWin3 — наоборот)")

    @property
    def name(self) -> str:
        return f"{self.kind} {self.start}-{self.end}"

    @property
    def is_transformer(self) -> bool:
        return False

    @property
    def y(self) -> complex:
        """Продольная проводимость y = 1/(R + jX), См."""
        return 1 / complex(self.R, self.X)

    @property
    def y_shunt(self) -> complex:
        """Поперечная проводимость всей линии jB, См (на каждый конец — половина)."""
        return 1j * self.B * MICRO

    def admittance(self) -> tuple[tuple[int, ...], ComplexMatrix]:
        """Узлы (начало, конец) и вклад линии в Y — матрица 2×2:
                    i          j
            i [ y + jB/2     −y     ]
            j [   −y       y + jB/2 ]"""
        y, half = self.y, self.y_shunt / 2
        return (self.start, self.end), np.array([[y + half, -y],
                                                 [-y, y + half]], dtype=np.complex128)

    def describe(self) -> str:
        s, e = self.start, self.end
        return (f"{self.name}: y = {self.y:.5f}, jB/2 = {self.y_shunt / 2:.6f} → "
                f"Y{s}{s}, Y{e}{e}: y + jB/2; Y{s}{e} = Y{e}{s}: −y")

    def currents(self, Ui: complex, Uj: complex) -> tuple[complex, complex]:
        """Токи, втекающие в ветвь из узла начала и из узла конца (U в кВ → кА·√3)."""
        y, half = self.y, self.y_shunt / 2
        return y * (Ui - Uj) + half * Ui, y * (Uj - Ui) + half * Uj


@dataclass(frozen=True)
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
    kind: ClassVar[str] = "Тр-р"

    def __post_init__(self) -> None:
        _require(self.start != self.end, f"{self.name}: начало и конец совпадают")
        _require(self.R >= 0 and self.X >= 0 and (self.R, self.X) != (0, 0),
                 f"{self.name}: нужно R ≥ 0, X ≥ 0 и R + jX ≠ 0")
        _require(self.G >= 0, f"{self.name}: G должна быть ≥ 0")
        _require(self.B <= 0, f"{self.name}: индуктивная B намагничивания должна быть ≤ 0 "
                              "(знаки аналитические, в RastrWin3 — наоборот)")
        _require(self.kt != 0, f"{self.name}: Кт не может быть 0")

    @property
    def name(self) -> str:
        return f"{self.kind} {self.start}-{self.end}"

    @property
    def is_transformer(self) -> bool:
        return True

    @property
    def y(self) -> complex:
        return 1 / complex(self.R, self.X)

    @property
    def y_shunt(self) -> complex:
        """Проводимость намагничивания G + jB, См (в узле начала)."""
        return complex(self.G, self.B) * MICRO

    def admittance(self) -> tuple[tuple[int, ...], ComplexMatrix]:
        """Узлы (начало, конец) и вклад трансформатора в Y — матрица 2×2:
                         i                  j
            i [ y + (G + jB)          −y/Кт    ]
            j [ −y/conj(Кт)         y/|Кт|²    ]
        |Кт|² — сначала модуль, потом квадрат; при вещественном Кт матрица симметрична."""
        y, kt = self.y, complex(self.kt)
        return (self.start, self.end), np.array([[y + self.y_shunt, -y / kt],
                                                 [-y / kt.conjugate(), y / abs(kt) ** 2]],
                                                dtype=np.complex128)

    def describe(self) -> str:
        s, e, y, kt = self.start, self.end, self.y, complex(self.kt)
        return (f"{self.name}: y = {y:.5f}, G + jB = {self.y_shunt:.7f}, Кт = {kt:.6g} → "
                f"Y{s}{s}: y + (G + jB); Y{e}{e}: y/|Кт|² = {y / abs(kt) ** 2:.4f}; "
                f"Y{s}{e}: −y/Кт = {-y / kt:.4f}; Y{e}{s}: −y/conj(Кт)")

    def currents(self, Ui: complex, Uj: complex) -> tuple[complex, complex]:
        y, kt = self.y, complex(self.kt)
        return ((y + self.y_shunt) * Ui - y / kt * Uj,
                y / abs(kt) ** 2 * Uj - y / kt.conjugate() * Ui)


Branch = Line | Transformer


@dataclass(frozen=True)
class Shunt:
    """Шунт в узле (БСК — B с плюсом, реактор — с минусом), мкСм."""
    node: int
    B: float
    G: float = 0.0
    on: bool = True

    def __post_init__(self) -> None:
        _require(self.G >= 0, f"Шунт в узле {self.node}: G должна быть ≥ 0")

    @property
    def y(self) -> complex:
        return complex(self.G, self.B) * MICRO

    def admittance(self) -> tuple[tuple[int, ...], ComplexMatrix]:
        """Узел и вклад шунта в Y — матрица 1×1: [G + jB]."""
        return (self.node,), np.array([[self.y]], dtype=np.complex128)

    def describe(self) -> str:
        return f"Шунт в узле {self.node}: G + jB = {self.y:.6f} → Y{self.node}{self.node}: G + jB"


# ---------------------------------------------------------------------------
# Генераторы и нагрузки
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Generator:
    """Генератор с АРВ (PV-узел): заданы P и модуль U; Q — из расчёта в пределах Qmin…Qmax."""
    node: int
    P: float            # МВт
    U_set: float        # кВ
    Q_min: float = -math.inf
    Q_max: float = math.inf
    on: bool = True

    def __post_init__(self) -> None:
        _require(self.U_set > 0, f"Генератор {self.node}: Uзад должно быть > 0")
        _require(self.Q_min <= self.Q_max, f"Генератор {self.node}: нужно Qmin ≤ Qmax")

    def generation(self, fixed_q: float | None = None) -> tuple[int, complex]:
        """Узел и генерация: PV — только P; на пределе по Q (fixed_q) — P + jQпред."""
        return self.node, complex(self.P, 0.0 if fixed_q is None else fixed_q)

    def describe(self, fixed_q: float | None = None) -> str:
        if fixed_q is None:
            return (f"Генератор {self.node} (PV): Sг{self.node} = {self.P:g}, "
                    f"U{self.node}(0) = Uзад = {self.U_set:g} кВ")
        return f"Генератор {self.node} (PQ, на пределе): Sг{self.node} = {self.P:g} {fixed_q:+g}j"


@dataclass(frozen=True)
class Load:
    """Нагрузка: P, Q при Uном и СХН."""
    node: int
    P: float            # МВт
    Q: float            # Мвар
    characteristic: LoadCharacteristic = CONSTANT_POWER
    on: bool = True

    def nominal_load(self) -> tuple[int, complex]:
        """Узел и нагрузка при Uном: Pн + jQн."""
        return self.node, complex(self.P, self.Q)

    def describe(self) -> str:
        return (f"Нагрузка {self.node}: Sн{self.node} = {self.P:g} + {self.Q:g}j, "
                f"СХН P{self.characteristic.P}, Q{self.characteristic.Q}")


Element = Node | Line | Transformer | Shunt | Generator | Load


# ---------------------------------------------------------------------------
# Результаты RastrWin3 для сравнения
# ---------------------------------------------------------------------------


class RastrResults(TypedDict):
    """Результаты расчёта того же режима в RastrWin3 (знаки — как в программе)."""
    nodes: dict[int, tuple[float, float]]                  # узел: (U, кВ, δ, град)
    S_base: complex                                        # мощность базисного узла, МВА
    Q_gen: dict[int, float]                                # Q генераторов, Мвар
    branches: dict[tuple[int, int], tuple[float, float, float]]   # (нач, кон): (Pнач, Qнач, Iнач)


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
    rastr: RastrResults | None = None   # результаты RastrWin3 для сравнения

    def add(self, *elements: Element) -> Scheme:
        """Добавить элементы. В узле может быть не больше одного генератора
        и одной нагрузки; номера узлов не повторяются."""
        for element in elements:
            match element:
                case Node():
                    self.nodes.append(element)
                case Line():
                    self.lines.append(element)
                case Transformer():
                    self.transformers.append(element)
                case Shunt():
                    self.shunts.append(element)
                case Generator():
                    self.generators.append(element)
                case Load():
                    self.loads.append(element)
                case _:
                    raise TypeError(f"Неизвестный элемент схемы: {element!r}")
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
    def branches(self) -> list[Branch]:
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
        neighbours: dict[int, set[int]] = {node.number: set() for node in self.nodes}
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

        part = Scheme(
            self.base, self.U_base, self.delta_base,
            nodes=[node for node in self.nodes if node.number in reached],
            lines=[b for b in self.lines if b.on and b.start in reached],
            transformers=[b for b in self.transformers if b.on and b.start in reached],
            shunts=[s for s in self.shunts if s.on and s.node in reached],
            generators=[g for g in self.generators if g.on and g.node in reached],
            loads=[load for load in self.loads if load.on and load.node in reached],
            rastr=self.rastr)
        return part, [node.number for node in self.nodes if node.number not in reached]
