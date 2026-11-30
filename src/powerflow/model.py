"""Математическая модель сети из схемы, заданной объектами (input/scheme.py).

    from input.scheme import scheme           # объект Scheme с элементами
    model = build_model(scheme, verbose=True) # каждый элемент добавляет себя в Y и S
    result = solve(scheme, "newton")          # расчёт с учётом пределов Q генераторов

model — словарь массивов для ядра (core.py):
    nodes        номера узлов (порядок строк матриц), index — {узел: индекс}
    Y            матрица узловых проводимостей, См
    S, dS_dU     задающие мощности S(U_abs) = Sг − Sн(U) и производная (СХН)
    U0           начальное приближение (плоский старт)
    pv, pq       индексы генераторных и нагрузочных узлов; base — базисного
    U_nom        номинальные напряжения;  load(U_abs) — нагрузка с СХН
    branches     включённые ветви (Line, Transformer)
    scheme       рабочая часть схемы (без отключённых элементов и узлов);
    full_scheme  схема целиком; off_nodes — отключённые узлы

result — словарь: model, U, converged, iterations, history, method, q_limited.
"""

from __future__ import annotations

import numpy as np

from . import core
from .elements import CONSTANT_POWER, MICRO, Scheme

SQRT3 = np.sqrt(3)

METHOD_NAMES = {"newton": "Метод Ньютона", "gradient": "Градиентный метод",
                "levenberg_marquardt": "Метод Левенберга–Марквардта"}

__all__ = [
    "METHOD_NAMES",
    "MICRO",
    "SQRT3",
    "admittance_matrix",
    "branch_flows",
    "build_model",
    "generator_Q",
    "node_vector",
    "run_method",
    "solve",
]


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
    for element in [*scheme.shunts, *scheme.generators, *scheme.loads]:
        if element.node not in numbers:
            raise ValueError(f"{element}: узла {element.node} нет в схеме")


# ---------------------------------------------------------------------------
# Формирование матриц: элементы отдают вклады, сборщик вписывает их по узлам
# ---------------------------------------------------------------------------


def admittance_matrix(elements: list, index: dict[int, int]) -> np.ndarray:
    """Матрица узловых проводимостей Y из вкладов ветвей и шунтов.

    Y создаётся один раз (нули); вклад каждого элемента — маленькая матрица
    2×2 (ветвь) или 1×1 (шунт) — прибавляется в ячейки его узлов.
    Элементы ничего не меняют; меняется только Y, созданная здесь же.
    """
    n = len(index)
    Y = np.zeros((n, n), dtype=complex)
    for element in elements:
        nodes, Y_k = element.admittance()
        rows = [index[node] for node in nodes]
        Y[np.ix_(rows, rows)] += Y_k
    return Y


def node_vector(contributions: list[tuple[int, complex]], index: dict[int, int]) -> np.ndarray:
    """Вектор по узлам из пар (узел, значение); значения одного узла складываются."""
    vector = np.zeros(len(index), dtype=complex)
    for node, value in contributions:
        vector[index[node]] += value
    return vector


def build_model(scheme: Scheme, fixed_q: dict | None = None, verbose: bool = False) -> dict:
    """Сформировать Y, S(U), dS/dU, U0, списки PV- и PQ-узлов.

    fixed_q — {узел: Q} для генераторов, вышедших на предел по Q (считаются PQ).
    verbose — печатать вклад каждого элемента (для задания 1).
    """
    fixed_q = fixed_q or {}
    _check(scheme)

    def say(*text):
        if verbose:
            print(*text)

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
    coef_P = np.array([characteristic.get(node, CONSTANT_POWER).P for node in nodes], dtype=float)
    coef_Q = np.array([characteristic.get(node, CONSTANT_POWER).Q for node in nodes], dtype=float)

    # --- типы узлов и начальное приближение («плоский старт») ---
    base = index[scheme.base]
    pv = [index[g.node] for g in scheme.generators if g.node not in fixed_q]
    pq = [i for i in range(n) if i != base and i not in pv]
    U_nom = np.array([node.U_nom for node in scheme.nodes], dtype=float)
    U_set = {index[g.node]: g.U_set for g in scheme.generators if g.node not in fixed_q}
    U_base = scheme.U_base * np.exp(1j * np.deg2rad(scheme.delta_base))
    U0 = np.array([U_base if i == base else U_set.get(i, U_nom[i]) for i in range(n)], dtype=complex)

    def load(U_abs):
        """Нагрузка узлов при модулях напряжений U_abs с учётом СХН, МВА."""
        u = U_abs / U_nom
        P_load = S_load_nom.real * (coef_P[:, 0] + coef_P[:, 1] * u + coef_P[:, 2] * u ** 2)
        Q_load = S_load_nom.imag * (coef_Q[:, 0] + coef_Q[:, 1] * u + coef_Q[:, 2] * u ** 2)
        return P_load + 1j * Q_load

    def S(U_abs):
        """Задающие мощности: S = Sг − Sн(U), МВА."""
        return S_gen - load(U_abs)

    def dS_dU(U_abs):
        """Производная задающей мощности по |U| (из-за СХН) — для матрицы Якоби."""
        u = U_abs / U_nom
        dP = S_load_nom.real * (coef_P[:, 1] + 2 * coef_P[:, 2] * u)
        dQ = S_load_nom.imag * (coef_Q[:, 1] + 2 * coef_Q[:, 2] * u)
        return -(dP + 1j * dQ) / U_nom

    return {"scheme": scheme, "full_scheme": full, "off_nodes": off_nodes, "nodes": nodes, "index": index, "branches": scheme.branches,
            "Y": Y, "U_nom": U_nom, "S_gen": S_gen, "S_load_nom": S_load_nom,
            "load": load, "S": S, "dS_dU": dS_dU, "U0": U0,
            "base": base, "pv": pv, "pq": pq, "fixed_q": dict(fixed_q)}


# ---------------------------------------------------------------------------
# Расчёт режима
# ---------------------------------------------------------------------------


def run_method(model: dict, method: str = "newton", tol: float = core.EPS,
               U0=None, **options) -> dict:
    """Один метод ядра на матрицах модели (без учёта пределов Q)."""
    if method == "gradient":
        options.setdefault("U_nom", model["U_nom"])
    U, converged, iterations, history = core.METHODS[method](
        model["Y"], model["S"], model["U0"] if U0 is None else U0, model["pv"], model["pq"],
        tol=tol, dS_dU=model["dS_dU"], **options)
    return {"model": model, "U": U, "converged": converged, "iterations": iterations,
            "history": history, "method": METHOD_NAMES.get(method, method), "q_limited": []}


def generator_Q(result: dict) -> np.ndarray:
    """Реактивная генерация узлов: инъекция в сеть + нагрузка, Мвар."""
    model, U = result["model"], result["U"]
    return (core.node_powers(model["Y"], U) + model["load"](np.abs(U))).imag


def solve(scheme: Scheme, method: str = "newton", tol: float = core.EPS, q_limits: bool = True,
          U0=None, max_switches: int = 20, U_tol: float = 1e-4, **options) -> dict:
    """Расчёт режима с учётом пределов Q генераторов (АРВ).

    PV → PQ: генератор держит Uзад, пока Qmin ≤ Q ≤ Qmax. Если предел нарушен,
    узел становится PQ с Q = Qmin или Qmax.
    PQ → PV: генератор на Qmax возвращается в PV, если U > Uзад (он может
    держать Uзад с меньшей Q); на Qmin — если U < Uзад.
    После каждого переключения режим пересчитывается от найденных напряжений,
    пока типы узлов не перестанут меняться (не больше max_switches раз;
    если не устоялись — result["converged"] = False).
    U_tol — допуск сравнения U с Uзад, кВ.
    """
    fixed_q: dict = {}
    result = run_method(build_model(scheme), method, tol, U0, **options)
    settled = True
    for _ in range(max_switches + 1):
        if not (q_limits and result["converged"]):
            break
        model, Q, U = result["model"], generator_Q(result), np.abs(result["U"])
        new_fixed = dict(fixed_q)
        for g in model["scheme"].generators:
            i = model["index"][g.node]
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
        if _ == max_switches:
            settled = False
            break
        fixed_q = new_fixed
        model = build_model(scheme, fixed_q)
        # старт — найденный режим; у PV-узлов модуль U = Uзад (в ядре он не меняется)
        start = result["U"].copy()
        start[model["pv"]] = model["U0"][model["pv"]].real * np.exp(1j * np.angle(start[model["pv"]]))
        result = run_method(model, method, tol, start, **options)
    result["converged"] = result["converged"] and settled
    result["q_limited"] = sorted(fixed_q)
    return result


# ---------------------------------------------------------------------------
# Перетоки и токи
# ---------------------------------------------------------------------------


def branch_flows(result: dict) -> list[dict]:
    """Токи и мощности по концам ветвей (каждая ветвь считает свои токи сама):
    Ii, Sij — ток и мощность, втекающие в ветвь из узла начала i;
    Ij, Sji — то же из узла конца j. Потери: Sij + Sji. Токи — в кА·√3 (U в кВ)."""
    model, U = result["model"], result["U"]
    flows = []
    for branch in model["branches"]:
        Ui, Uj = U[model["index"][branch.start]], U[model["index"][branch.end]]
        Ii, Ij = branch.currents(Ui, Uj)
        flows.append({"branch": branch, "name": branch.name, "kind": branch.kind,
                      "start": branch.start, "end": branch.end, "kt": branch.kt,
                      "Ii": Ii, "Ij": Ij, "Sij": Ui * np.conj(Ii), "Sji": Uj * np.conj(Ij)})
    return flows
