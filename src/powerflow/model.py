"""Математическая модель сети из схемы, заданной объектами (input/scheme.py).

    scheme = load_input("input/scheme.py")    # объект Scheme с элементами
    model = build_model(scheme, verbose=True) # каждый элемент добавляет себя в Y и S
    result = solve(scheme, "newton")          # расчёт с учётом пределов Q генераторов

model — словарь массивов для ядра (core.py):
    nodes        номера узлов (порядок строк матриц), index — {узел: индекс}
    Y            матрица узловых проводимостей, См
    S, dS_dU     задающие мощности S(U_abs) = Sг − Sн(U) и производная (СХН)
    U0           начальное приближение (плоский старт)
    pv, pq       индексы генераторных и нагрузочных узлов; base — базисного
    U_nom        номинальные напряжения;  load(U_abs) — нагрузка с СХН
    branches     объекты ветвей (Line, Transformer); scheme — исходная схема

result — словарь: model, U, converged, iterations, history, method, q_limited.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np

from . import core
from .elements import MICRO, Load, Scheme

SQRT3 = np.sqrt(3)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "input" / "scheme.py"

METHOD_NAMES = {"newton": "Метод Ньютона", "gradient": "Градиентный метод",
                "levenberg_marquardt": "Метод Левенберга–Марквардта"}

__all__ = [
    "METHOD_NAMES",
    "MICRO",
    "SQRT3",
    "branch_flows",
    "build_model",
    "generator_Q",
    "load_input",
    "run_method",
    "solve",
    "with_changes",
]


# ---------------------------------------------------------------------------
# Исходные данные
# ---------------------------------------------------------------------------


def load_input(path: str | Path = DEFAULT_INPUT) -> Scheme:
    """Выполнить файл исходных данных и вернуть из него объект схемы `scheme`."""
    namespace = runpy.run_path(str(path))
    scheme = namespace.get("scheme")
    if not isinstance(scheme, Scheme):
        raise TypeError(f"{Path(path).name}: нет переменной scheme = Scheme(...)")
    return scheme


def _check(scheme: Scheme, index: dict[int, int]) -> None:
    """Все элементы ссылаются на существующие узлы; все узлы связаны с базисным."""
    for element in [*scheme.branches]:
        for end in (element.start, element.end):
            if end not in index:
                raise ValueError(f"{element.name}: узла {end} нет в схеме")
    for element in [*scheme.shunts, *scheme.generators, *scheme.loads]:
        if element.node not in index:
            raise ValueError(f"{element}: узла {element.node} нет в схеме")
    if scheme.base not in index:
        raise ValueError(f"Базисного узла {scheme.base} нет в схеме")
    neighbours = {node: set() for node in index}
    for branch in scheme.branches:
        neighbours[branch.start].add(branch.end)
        neighbours[branch.end].add(branch.start)
    reached, frontier = {scheme.base}, [scheme.base]
    while frontier:
        for neighbour in neighbours[frontier.pop()]:
            if neighbour not in reached:
                reached.add(neighbour)
                frontier.append(neighbour)
    isolated = [node for node in index if node not in reached]
    if isolated:
        raise ValueError(f"Узлы {isolated} не связаны с базисным узлом {scheme.base} — "
                         "проверьте ветви (отключённую ветвь уберите вместе с узлом)")


# ---------------------------------------------------------------------------
# Формирование матриц: каждый элемент добавляет свой вклад
# ---------------------------------------------------------------------------


def build_model(scheme: Scheme, fixed_q: dict | None = None, verbose: bool = False) -> dict:
    """Сформировать Y, S(U), dS/dU, U0, списки PV- и PQ-узлов.

    fixed_q — {узел: Q} для генераторов, вышедших на предел по Q (считаются PQ).
    verbose — печатать вклад каждого элемента (для задания 1).
    """
    fixed_q = fixed_q or {}
    nodes = [node.number for node in scheme.nodes]
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    _check(scheme, index)

    def say(*text):
        if verbose:
            print(*text)

    # --- матрица узловых проводимостей Y: Y = 0, затем += вклад каждой ветви и шунта ---
    Y = np.zeros((n, n), dtype=complex)
    say("Линии (П-схема), y = 1/(R + jX):")
    for line in scheme.lines:
        say("  " + line.add_to_Y(Y, index))
    say("\nТрансформаторы (Г-схема + идеальный трансформатор):")
    for transformer in scheme.transformers:
        say("  " + transformer.add_to_Y(Y, index))
    if scheme.shunts:
        say("\nШунты узлов (БСК, реакторы):")
    for shunt in scheme.shunts:
        say("  " + shunt.add_to_Y(Y, index))

    # --- векторы: U_nom, U0, генерация, нагрузка и коэффициенты СХН ---
    U_nom = np.array([node.U_nom for node in scheme.nodes], dtype=float)
    U0 = U_nom.astype(complex)                      # плоский старт
    S_gen = np.zeros(n, dtype=complex)
    S_load_nom = np.zeros(n, dtype=complex)
    coef_P = np.tile([1.0, 0.0, 0.0], (n, 1))
    coef_Q = np.tile([1.0, 0.0, 0.0], (n, 1))
    base = index[scheme.base]
    U0[base] = scheme.U_base * np.exp(1j * np.deg2rad(scheme.delta_base))
    say("\nВекторы S и U0 (плоский старт: U0 = Uном):")
    say(f"  Базисно-балансирующий узел {scheme.base}: U{scheme.base}(0) = {scheme.U_base:g} кВ, "
        f"δ = {scheme.delta_base:g}°")
    for generator in scheme.generators:
        say("  " + generator.add_to_S(S_gen, U0, index, fixed_q.get(generator.node)))
    for load in scheme.loads:
        say("  " + load.add_to_S(S_load_nom, coef_P, coef_Q, index))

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

    # --- типы узлов ---
    pv = [index[g.node] for g in scheme.generators if g.node not in fixed_q]
    pq = [i for i in range(n) if i != base and i not in pv]

    return {"scheme": scheme, "nodes": nodes, "index": index, "branches": scheme.branches,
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
          U0=None, max_switches: int = 20, **options) -> dict:
    """Расчёт режима с учётом пределов Q генераторов (АРВ).

    Генератор держит заданное U, пока Qmin ≤ Q ≤ Qmax. Если предел нарушен,
    узел становится PQ с Q = Qmin или Qmax, и расчёт повторяется из найденной точки.
    """
    fixed_q: dict = {}
    result = run_method(build_model(scheme), method, tol, U0, **options)
    for _ in range(max_switches):
        if not (q_limits and result["converged"]):
            break
        model, Q = result["model"], generator_Q(result)
        violated = {}
        for g in scheme.generators:
            q = Q[model["index"][g.node]]
            if g.node not in fixed_q and not (g.Q_min - 1e-6 <= q <= g.Q_max + 1e-6):
                violated[g.node] = g.Q_min if q < g.Q_min else g.Q_max
        if not violated:
            break
        fixed_q |= violated
        result = run_method(build_model(scheme, fixed_q), method, tol, result["U"], **options)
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


def with_changes(scheme: Scheme, gen_P: dict | None = None, load_P: dict | None = None,
                 keep_tg: bool = True) -> Scheme:
    """Копия схемы с изменёнными мощностями (для утяжеления):
    gen_P — {узел: новая Pг}, load_P — {узел: новая Pн} (Qн — пропорционально)."""
    changed = scheme.copy()
    for node, P in (gen_P or {}).items():
        generator = changed.generator(node)
        if generator is None:
            raise ValueError(f"В узле {node} нет генератора")
        generator.P = P
    for node, P in (load_P or {}).items():
        load = changed.load(node)
        if load is None:
            load = Load(node, 0.0, 0.0)
            changed.add(load)
        if keep_tg and load.P:
            load.Q *= P / load.P
        load.P = P
    return changed
