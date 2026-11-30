"""Математическая модель сети из схемы, заданной объектами (input/scheme.py).

    from input.scheme import scheme           # объект Scheme с элементами
    model = build_model(scheme, verbose=True) # Y, S(U), U0 из вкладов элементов
    result = solve(scheme, "newton")          # расчёт с учётом пределов Q генераторов

Model, Result, BranchFlow — неизменяемые записи (frozen dataclass): поля
читаются как model.Y, result.U; изменить их нельзя, изменённая запись —
новый объект (dataclasses.replace).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import core
from .core import ComplexArray, FloatArray, Method
from .elements import (
    CONSTANT_POWER,
    MICRO,
    Branch,
    Generator,
    Line,
    Load,
    Scheme,
    Shunt,
    Transformer,
)

SQRT3 = float(np.sqrt(3))

METHOD_NAMES: dict[Method, str] = {
    "newton": "Метод Ньютона",
    "gradient": "Градиентный метод",
    "levenberg_marquardt": "Метод Левенберга–Марквардта",
}

__all__ = [
    "METHOD_NAMES",
    "MICRO",
    "SQRT3",
    "BranchFlow",
    "Model",
    "Result",
    "admittance_matrix",
    "branch_flows",
    "build_model",
    "generator_Q",
    "node_vector",
    "run_method",
    "solve",
]


# ---------------------------------------------------------------------------
# Записи
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """Массивы для ядра (core.py) и сведения о схеме."""
    scheme: Scheme              # рабочая часть схемы (без отключённых элементов и узлов)
    full_scheme: Scheme         # схема целиком
    off_nodes: list[int]        # отключённые узлы (нет связи с базисным)
    nodes: list[int]            # номера узлов в порядке строк матриц
    index: dict[int, int]       # номер узла → индекс строки
    Y: ComplexArray             # матрица узловых проводимостей, См
    U_nom: FloatArray           # номинальные напряжения, кВ
    S_gen: ComplexArray         # генерация, МВА (у PV-узлов — только P)
    S_load_nom: ComplexArray    # нагрузка при Uном, МВА
    coef_P: FloatArray          # коэффициенты СХН по P, n×3
    coef_Q: FloatArray          # коэффициенты СХН по Q, n×3
    U0: ComplexArray            # начальное приближение, кВ
    base: int                   # индекс базисного узла
    pv: list[int]               # индексы генераторных узлов
    pq: list[int]               # индексы нагрузочных узлов
    fixed_q: dict[int, float] = field(default_factory=dict)   # генераторы на пределе Q

    @property
    def branches(self) -> list[Branch]:
        return self.scheme.branches

    def load(self, U_abs: FloatArray) -> ComplexArray:
        """Нагрузка узлов при модулях напряжений U_abs с учётом СХН, МВА."""
        u = U_abs / self.U_nom
        P, Q = self.coef_P, self.coef_Q
        P_load = self.S_load_nom.real * (P[:, 0] + P[:, 1] * u + P[:, 2] * u ** 2)
        Q_load = self.S_load_nom.imag * (Q[:, 0] + Q[:, 1] * u + Q[:, 2] * u ** 2)
        return (P_load + 1j * Q_load).astype(np.complex128)

    def S(self, U_abs: FloatArray) -> ComplexArray:
        """Задающие мощности: S = Sг − Sн(U), МВА."""
        return self.S_gen - self.load(U_abs)

    def dS_dU(self, U_abs: FloatArray) -> ComplexArray:
        """Производная задающей мощности по |U| (из-за СХН) — для матрицы Якоби."""
        u = U_abs / self.U_nom
        P, Q = self.coef_P, self.coef_Q
        dP = self.S_load_nom.real * (P[:, 1] + 2 * P[:, 2] * u)
        dQ = self.S_load_nom.imag * (Q[:, 1] + 2 * Q[:, 2] * u)
        return (-(dP + 1j * dQ) / self.U_nom).astype(np.complex128)


@dataclass(frozen=True)
class Result:
    """Результат расчёта режима."""
    model: Model
    U: ComplexArray             # комплексные напряжения узлов, кВ
    converged: bool
    iterations: int
    history: list[float]        # max|f| на каждой итерации, МВА
    method: Method
    q_limited: list[int] = field(default_factory=list)   # генераторы на пределе по Q

    @property
    def method_name(self) -> str:
        return METHOD_NAMES[self.method]


@dataclass(frozen=True)
class BranchFlow:
    """Токи и мощности по концам ветви: Ii, Sij — втекают в ветвь из узла начала;
    Ij, Sji — из узла конца. Потери: Sij + Sji. Токи — в кА·√3 (U в кВ)."""
    branch: Branch
    Ii: complex
    Ij: complex
    Sij: complex
    Sji: complex

    @property
    def name(self) -> str:
        return self.branch.name

    @property
    def losses(self) -> complex:
        return self.Sij + self.Sji


# ---------------------------------------------------------------------------
# Проверка схемы
# ---------------------------------------------------------------------------


def _check(scheme: Scheme) -> None:
    """Элементы ссылаются на существующие узлы; в узле не больше одного генератора и одной нагрузки."""
    scheme.check_unique()
    numbers = {node.number for node in scheme.nodes}
    if scheme.base not in numbers:
        raise ValueError(f"Базисного узла {scheme.base} нет в схеме")
    for branch in scheme.branches:
        for end in (branch.start, branch.end):
            if end not in numbers:
                raise ValueError(f"{branch.name}: узла {end} нет в схеме")
    attached: list[Shunt | Generator | Load] = [*scheme.shunts, *scheme.generators, *scheme.loads]
    for element in attached:
        if element.node not in numbers:
            raise ValueError(f"{element}: узла {element.node} нет в схеме")


# ---------------------------------------------------------------------------
# Формирование матриц: элементы отдают вклады, сборщик вписывает их по узлам
# ---------------------------------------------------------------------------


def admittance_matrix(elements: Sequence[Line | Transformer | Shunt],
                      index: dict[int, int]) -> ComplexArray:
    """Матрица узловых проводимостей Y из вкладов ветвей и шунтов.

    Y создаётся один раз (нули); вклад каждого элемента — маленькая матрица
    2×2 (ветвь) или 1×1 (шунт) — прибавляется в ячейки его узлов.
    Элементы ничего не меняют; меняется только Y, созданная здесь же.
    """
    n = len(index)
    Y = np.zeros((n, n), dtype=np.complex128)
    for element in elements:
        nodes, Y_k = element.admittance()
        rows = [index[node] for node in nodes]
        Y[np.ix_(rows, rows)] += Y_k
    return Y


def node_vector(contributions: Sequence[tuple[int, complex]], index: dict[int, int]) -> ComplexArray:
    """Вектор по узлам из пар (узел, значение); значения одного узла складываются."""
    vector = np.zeros(len(index), dtype=np.complex128)
    for node, value in contributions:
        vector[index[node]] += value
    return vector


def build_model(scheme: Scheme, fixed_q: dict[int, float] | None = None,
                verbose: bool = False) -> Model:
    """Сформировать Y, S(U), dS/dU, U0, списки PV- и PQ-узлов.

    fixed_q — {узел: Q} для генераторов, вышедших на предел по Q (считаются PQ).
    verbose — печатать вклад каждого элемента (для задания 1).
    """
    fixed_q = fixed_q or {}
    _check(scheme)

    def say(text: str) -> None:
        if verbose:
            print(text)

    # --- отключения: только включённые элементы и узлы, связанные с базисным ---
    full = scheme
    scheme, off_nodes = full.active()
    off_branches = [b.name for b in full.branches if not b.on]
    if off_branches or off_nodes:
        say(f"Отключены ветви: {off_branches or 'нет'}")
        say(f"Отключены узлы (нет связи с базисным): {off_nodes or 'нет'}"
            + (" — вместе с их генераторами, нагрузками и шунтами\n" if off_nodes else "\n"))
    nodes = [node.number for node in scheme.nodes]
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)

    # --- матрица узловых проводимостей: вклады ветвей и шунтов ---
    say("Линии (П-схема), y = 1/(R + jX):")
    for line in scheme.lines:
        say("  " + line.describe())
    say("\nТрансформаторы (Г-схема + идеальный трансформатор):")
    for transformer in scheme.transformers:
        say("  " + transformer.describe())
    if scheme.shunts:
        say("\nШунты узлов (БСК, реакторы):")
    for shunt in scheme.shunts:
        say("  " + shunt.describe())
    Y = admittance_matrix([*scheme.branches, *scheme.shunts], index)

    # --- векторы генерации и нагрузки ---
    say("\nВекторы S и U0 (плоский старт: U0 = Uном):")
    say(f"  Базисно-балансирующий узел {scheme.base}: U{scheme.base}(0) = {scheme.U_base:g} кВ, "
        f"δ = {scheme.delta_base:g}°")
    for generator in scheme.generators:
        say("  " + generator.describe(fixed_q.get(generator.node)))
    for load in scheme.loads:
        say("  " + load.describe())
    S_gen = node_vector([g.generation(fixed_q.get(g.node)) for g in scheme.generators], index)
    S_load_nom = node_vector([load.nominal_load() for load in scheme.loads], index)

    # --- коэффициенты СХН по узлам (без нагрузки — P, Q не зависят от U) ---
    characteristic = {load.node: load.characteristic for load in scheme.loads}
    coef_P = np.array([characteristic.get(node, CONSTANT_POWER).P for node in nodes], dtype=np.float64)
    coef_Q = np.array([characteristic.get(node, CONSTANT_POWER).Q for node in nodes], dtype=np.float64)

    # --- типы узлов и начальное приближение («плоский старт») ---
    base = index[scheme.base]
    pv = [index[g.node] for g in scheme.generators if g.node not in fixed_q]
    pq = [i for i in range(n) if i != base and i not in pv]
    U_nom = np.array([node.U_nom for node in scheme.nodes], dtype=np.float64)
    U_set = {index[g.node]: g.U_set for g in scheme.generators if g.node not in fixed_q}
    U_base = scheme.U_base * np.exp(1j * np.deg2rad(scheme.delta_base))
    U0 = np.array([U_base if i == base else U_set.get(i, U_nom[i]) for i in range(n)],
                  dtype=np.complex128)

    return Model(scheme=scheme, full_scheme=full, off_nodes=off_nodes, nodes=nodes,
                 index=index, Y=Y, U_nom=U_nom, S_gen=S_gen, S_load_nom=S_load_nom,
                 coef_P=coef_P, coef_Q=coef_Q, U0=U0, base=base, pv=pv, pq=pq,
                 fixed_q=dict(fixed_q))


# ---------------------------------------------------------------------------
# Расчёт режима
# ---------------------------------------------------------------------------


def run_method(model: Model, method: Method = "newton", tol: float = core.EPS,
               U0: ComplexArray | None = None, **options: Any) -> Result:
    """Один метод ядра на матрицах модели (без учёта пределов Q)."""
    if method == "gradient":
        options.setdefault("U_nom", model.U_nom)
    solution = core.METHODS[method](
        model.Y, model.S, model.U0 if U0 is None else U0, model.pv, model.pq,
        tol=tol, dS_dU=model.dS_dU, **options)
    return Result(model=model, U=solution.U, converged=solution.converged,
                  iterations=solution.iterations, history=solution.history, method=method)


def generator_Q(result: Result) -> FloatArray:
    """Реактивная генерация узлов: инъекция в сеть + нагрузка, Мвар."""
    model, U = result.model, result.U
    return (core.node_powers(model.Y, U) + model.load(np.abs(U))).imag


def solve(scheme: Scheme, method: Method = "newton", tol: float = core.EPS,
          q_limits: bool = True, U0: ComplexArray | None = None, max_switches: int = 20,
          U_tol: float = 1e-4, **options: Any) -> Result:
    """Расчёт режима с учётом пределов Q генераторов (АРВ).

    PV → PQ: генератор держит Uзад, пока Qmin ≤ Q ≤ Qmax. Если предел нарушен,
    узел становится PQ с Q = Qmin или Qmax.
    PQ → PV: генератор на Qmax возвращается в PV, если U > Uзад (он может
    держать Uзад с меньшей Q); на Qmin — если U < Uзад.
    После каждого переключения режим пересчитывается от найденных напряжений,
    пока типы узлов не перестанут меняться (не больше max_switches раз;
    если не устоялись — converged = False).
    U_tol — допуск сравнения U с Uзад, кВ.
    """
    fixed_q: dict[int, float] = {}
    result = run_method(build_model(scheme), method, tol, U0, **options)
    settled = True
    for switch in range(max_switches + 1):
        if not (q_limits and result.converged):
            break
        model, Q, U = result.model, generator_Q(result), np.abs(result.U)
        new_fixed = dict(fixed_q)
        for g in model.scheme.generators:
            i = model.index[g.node]
            if g.node not in fixed_q:                       # PV: проверить пределы Q
                if Q[i] > g.Q_max + 1e-6:
                    new_fixed[g.node] = g.Q_max
                elif Q[i] < g.Q_min - 1e-6:
                    new_fixed[g.node] = g.Q_min
            elif fixed_q[g.node] == g.Q_max and U[i] > g.U_set + U_tol:
                del new_fixed[g.node]                       # PQ на Qmax → обратно в PV
            elif fixed_q[g.node] == g.Q_min and U[i] < g.U_set - U_tol:
                del new_fixed[g.node]                       # PQ на Qmin → обратно в PV
        if new_fixed == fixed_q:
            break
        if switch == max_switches:
            settled = False
            break
        fixed_q = new_fixed
        model = build_model(scheme, fixed_q)
        # старт — найденный режим; у PV-узлов модуль U = Uзад (в ядре он не меняется)
        angles = np.angle(result.U)
        start = np.array([model.U0[i].real * np.exp(1j * angles[i]) if i in model.pv else result.U[i]
                          for i in range(len(model.nodes))], dtype=np.complex128)
        result = run_method(model, method, tol, start, **options)
    return replace(result, converged=result.converged and settled, q_limited=sorted(fixed_q))


# ---------------------------------------------------------------------------
# Перетоки и токи
# ---------------------------------------------------------------------------


def branch_flows(result: Result) -> list[BranchFlow]:
    """Токи и мощности по концам ветвей (каждая ветвь считает свои токи сама)."""
    model, U = result.model, result.U
    flows = []
    for branch in model.branches:
        Ui, Uj = complex(U[model.index[branch.start]]), complex(U[model.index[branch.end]])
        Ii, Ij = branch.currents(Ui, Uj)
        flows.append(BranchFlow(branch=branch, Ii=Ii, Ij=Ij,
                                Sij=Ui * Ii.conjugate(), Sji=Uj * Ij.conjugate()))
    return flows
