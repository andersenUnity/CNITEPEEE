"""Математическая модель сети из исходных данных (input/scheme.py).

Всё — функции и словари, без классов:

    data  = load_input("input/scheme.py")     # словарь с данными схемы
    model = build_model(data, verbose=True)   # Y, S(U), U0, pv, pq … (печать шагов)
    result = solve(data, "newton")            # расчёт с учётом пределов Q генераторов

model — словарь:
    nodes        номера узлов (порядок строк матриц), index — {узел: индекс}
    Y            матрица узловых проводимостей, См
    S, dS_dU     задающие мощности S(U_abs) = Sг − Sн(U) и производная (СХН)
    U0           начальное приближение (плоский старт)
    pv, pq       индексы генераторных и нагрузочных узлов; base — базисного
    U_nom        номинальные напряжения;  load(U_abs) — нагрузка с СХН
    branches     ветви: start, end, kind, name, y, y_shunt, kt

result — словарь: model, U, converged, iterations, history, method, q_limited.
"""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np

from . import core

MICRO = 1e-6            # мкСм → См
SQRT3 = np.sqrt(3)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "input" / "scheme.py"

METHOD_NAMES = {"newton": "Метод Ньютона", "gradient": "Градиентный метод",
                "levenberg_marquardt": "Метод Левенберга–Марквардта"}

_REQUIRED = ("U_NOM", "BASE_NODE", "U_BASE", "LINES")


# ---------------------------------------------------------------------------
# Исходные данные
# ---------------------------------------------------------------------------


def load_input(path: str | Path = DEFAULT_INPUT) -> dict:
    """Прочитать файл исходных данных (Python-файл с переменными) в словарь."""
    namespace = runpy.run_path(str(path))
    data = {key: value for key, value in namespace.items() if key.isupper()}
    missing = [key for key in _REQUIRED if key not in data]
    if missing:
        raise ValueError(f"{Path(path).name}: нет данных {missing}")
    data.setdefault("DELTA_BASE", 0.0)
    for key in ("GENERATORS", "LOADS", "SHUNTS"):
        data.setdefault(key, {})
    data.setdefault("TRANSFORMERS", [])
    data.setdefault("LOAD_CHARACTERISTICS", {0: ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0))})
    return data


def _branch_list(data: dict) -> list[dict]:
    branches = []
    for start, end, R, X, B in data["LINES"]:
        branches.append({"start": start, "end": end, "kind": "Линия",
                         "name": f"Линия {start}-{end}", "R": R, "X": X,
                         "y": 1 / complex(R, X), "y_shunt": 1j * B * MICRO, "kt": None})
    for start, end, R, X, G, B, kt in data["TRANSFORMERS"]:
        branches.append({"start": start, "end": end, "kind": "Тр-р",
                         "name": f"Тр-р {start}-{end}", "R": R, "X": X,
                         "y": 1 / complex(R, X), "y_shunt": complex(G, B) * MICRO,
                         "kt": complex(kt)})
    return branches


def _check_connected(nodes: list[int], branches: list[dict], base: int) -> None:
    """Все узлы должны быть связаны с базисным — иначе система вырождена."""
    neighbours = {node: set() for node in nodes}
    for branch in branches:
        neighbours[branch["start"]].add(branch["end"])
        neighbours[branch["end"]].add(branch["start"])
    reached, frontier = {base}, [base]
    while frontier:
        for neighbour in neighbours[frontier.pop()]:
            if neighbour not in reached:
                reached.add(neighbour)
                frontier.append(neighbour)
    isolated = [node for node in nodes if node not in reached]
    if isolated:
        raise ValueError(f"Узлы {isolated} не связаны с базисным узлом {base} — "
                         "проверьте ветви (отключённую ветвь уберите вместе с узлом)")


# ---------------------------------------------------------------------------
# Формирование матриц
# ---------------------------------------------------------------------------


def build_model(data: dict, fixed_q: dict | None = None, verbose: bool = False) -> dict:
    """Сформировать Y, S(U), dS/dU, U0, списки PV- и PQ-узлов.

    fixed_q — {узел: Q} для генераторов, вышедших на предел по Q (считаются PQ).
    verbose — печатать шаги формирования (для задания 1).
    """
    fixed_q = fixed_q or {}
    nodes = list(data["U_NOM"])
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    branches = _branch_list(data)
    for branch in branches:
        for end in (branch["start"], branch["end"]):
            if end not in index:
                raise ValueError(f"{branch['name']}: узла {end} нет в U_NOM")
    _check_connected(nodes, branches, data["BASE_NODE"])

    def say(*text):
        if verbose:
            print(*text)

    # --- матрица узловых проводимостей Y ---
    Y = np.zeros((n, n), dtype=complex)
    say("Линии (П-схема):  Yii += y + jB/2,  Yjj += y + jB/2,  Yij = Yji −= y,  y = 1/(R + jX)")
    for branch in branches:
        if branch["kt"] is not None:
            continue
        i, j, y, y_shunt = index[branch["start"]], index[branch["end"]], branch["y"], branch["y_shunt"]
        Y[i, i] += y + y_shunt / 2
        Y[j, j] += y + y_shunt / 2
        Y[i, j] -= y
        Y[j, i] -= y
        say(f"  {branch['start']}-{branch['end']}: y = {y:.5f}, jB/2 = {y_shunt / 2:.6f}")
    say("\nТрансформаторы:  Yii += y + (G + jB),  Yjj += y/|Кт|²,  Yij −= y/Кт,  Yji −= y/conj(Кт)")
    for branch in branches:
        if branch["kt"] is None:
            continue
        i, j, y, y_shunt, kt = (index[branch["start"]], index[branch["end"]], branch["y"],
                                branch["y_shunt"], branch["kt"])
        Y[i, i] += y + y_shunt
        Y[j, j] += y / abs(kt) ** 2        # сначала модуль Кт, потом квадрат
        Y[i, j] -= y / kt
        Y[j, i] -= y / np.conj(kt)         # при вещественном Кт — то же, что Y[i, j]
        say(f"  {branch['start']}-{branch['end']}: y = {y:.5f}, G + jB = {y_shunt:.7f}, "
            f"Кт = {kt:.6g}, y/Кт = {y / kt:.4f}, y/|Кт|² = {y / abs(kt) ** 2:.4f}")
    if data["SHUNTS"]:
        say("\nШунты узлов (БСК, реакторы):  Yii += jB")
    for node, B in data["SHUNTS"].items():
        Y[index[node], index[node]] += 1j * B * MICRO
        say(f"  узел {node}: jB = {1j * B * MICRO:.6f}")

    # --- задающие мощности S = Sг − Sн(U) ---
    U_nom = np.array([data["U_NOM"][node] for node in nodes], dtype=float)
    S_gen = np.zeros(n, dtype=complex)
    S_load_nom = np.zeros(n, dtype=complex)
    coef_P = np.tile([1.0, 0.0, 0.0], (n, 1))
    coef_Q = np.tile([1.0, 0.0, 0.0], (n, 1))
    for node, (P, U_set, Q_min, Q_max) in data["GENERATORS"].items():
        S_gen[index[node]] = complex(P, fixed_q.get(node, 0.0))
    for node, (P, Q, characteristic) in data["LOADS"].items():
        S_load_nom[index[node]] = complex(P, Q)
        coef_P[index[node]], coef_Q[index[node]] = data["LOAD_CHARACTERISTICS"][characteristic]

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

    # --- начальное приближение («плоский старт») и типы узлов ---
    base = index[data["BASE_NODE"]]
    U0 = U_nom.astype(complex)
    U0[base] = data["U_BASE"] * np.exp(1j * np.deg2rad(data["DELTA_BASE"]))
    pv = []
    for node, (P, U_set, Q_min, Q_max) in data["GENERATORS"].items():
        if node not in fixed_q:
            U0[index[node]] = U_set
            pv.append(index[node])
    pq = [i for i in range(n) if i != base and i not in pv]

    return {"data": data, "nodes": nodes, "index": index, "branches": branches,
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


def solve(data: dict, method: str = "newton", tol: float = core.EPS, q_limits: bool = True,
          U0=None, max_switches: int = 20, **options) -> dict:
    """Расчёт режима с учётом пределов Q генераторов (АРВ).

    Генератор держит заданное U, пока Qmin ≤ Q ≤ Qmax. Если предел нарушен,
    узел становится PQ с Q = Qmin или Qmax, и расчёт повторяется из найденной точки.
    """
    fixed_q: dict = {}
    result = run_method(build_model(data), method, tol, U0, **options)
    for _ in range(max_switches):
        if not (q_limits and result["converged"]):
            break
        model, Q = result["model"], generator_Q(result)
        violated = {}
        for node, (P, U_set, Q_min, Q_max) in data["GENERATORS"].items():
            q = Q[model["index"][node]]
            if node not in fixed_q and not (Q_min - 1e-6 <= q <= Q_max + 1e-6):
                violated[node] = Q_min if q < Q_min else Q_max
        if not violated:
            break
        fixed_q |= violated
        result = run_method(build_model(data, fixed_q), method, tol, result["U"], **options)
    result["q_limited"] = sorted(fixed_q)
    return result


# ---------------------------------------------------------------------------
# Перетоки и токи
# ---------------------------------------------------------------------------


def branch_flows(result: dict) -> list[dict]:
    """Токи и мощности по концам ветвей:
    Ii, Sij — ток и мощность, втекающие в ветвь из узла начала i;
    Ij, Sji — то же из узла конца j. Потери: Sij + Sji. Токи — в кА."""
    model, U = result["model"], result["U"]
    flows = []
    for branch in model["branches"]:
        i, j = model["index"][branch["start"]], model["index"][branch["end"]]
        y, y_shunt, kt = branch["y"], branch["y_shunt"], branch["kt"]
        Ui, Uj = U[i], U[j]
        if kt is None:      # линия: П-схема
            Ii = y * (Ui - Uj) + y_shunt / 2 * Ui
            Ij = y * (Uj - Ui) + y_shunt / 2 * Uj
        else:               # трансформатор: Г-схема + идеальный трансформатор
            Ii = (y + y_shunt) * Ui - y / kt * Uj
            Ij = y / abs(kt) ** 2 * Uj - y / np.conj(kt) * Ui
        flows.append({**branch, "Ii": Ii, "Ij": Ij,
                      "Sij": Ui * np.conj(Ii), "Sji": Uj * np.conj(Ij)})
    return flows


def with_changes(data: dict, gen_P: dict | None = None, load_P: dict | None = None,
                 keep_tg: bool = True) -> dict:
    """Копия данных с изменёнными мощностями (для утяжеления):
    gen_P — {узел: новая Pг}, load_P — {узел: новая Pн} (Qн — пропорционально)."""
    changed = copy.deepcopy(data)
    for node, P in (gen_P or {}).items():
        if node not in changed["GENERATORS"]:
            raise ValueError(f"Узел {node} не генераторный (нет в GENERATORS)")
        old = changed["GENERATORS"][node]
        changed["GENERATORS"][node] = (P, *old[1:])
    for node, P in (load_P or {}).items():
        P0, Q0, characteristic = changed["LOADS"].get(node, (0.0, 0.0, 0))
        Q = Q0 * P / P0 if keep_tg and P0 else Q0
        changed["LOADS"][node] = (P, Q, characteristic)
    return changed
