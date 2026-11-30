"""Модель сети, собранная из данных RastrWin3.

Из файла данных берём узлы и ветви, затем строим:
    Y          — матрицу узловых проводимостей;
    S(|U|)     — задающие мощности с учётом статических характеристик;
    U0         — плоский старт с фиксированным базисным узлом;
    pv / pq    — генераторные и нагрузочные узлы.

Решение получается через solve(data, метод). В отличие от предыдущей
версии, переключение генератора из PV в PQ при выходе Q за пределы
не выполняется: для текущей схемы пределы не нарушаются.
"""

from __future__ import annotations

import numpy as np

from . import iterations

MICRO = 1e-6
SQRT3 = np.sqrt(3)

METHOD_NAMES = {"newton": "Метод Ньютона", "seidel": "Метод Зейделя",
                "levenberg_marquardt": "Метод Левенберга–Марквардта"}


def branch_label(kind: str, start: int, end: int, n: int | None) -> str:
    """Имя ветви с номером параллельной цепи, чтобы ключи не совпадали."""
    name = f"{kind} {start}-{end}"
    return f"{name}/{n}" if n is not None else name


def build_branches(data: dict) -> list[dict]:
    """Прочитать линии и трансформаторы в единый список словарей."""
    branches = []
    for item in data["LINES"]:
        start, end, R, X, B, *rest = item
        n = rest[0] if rest else None
        branches.append({"start": start, "end": end, "n": n, "kind": "Линия",
                         "name": branch_label("Линия", start, end, n), "R": R, "X": X,
                         "y": 1 / complex(R, X), "y_shunt": 1j * B * MICRO, "kt": None})
    for item in data["TRANSFORMERS"]:
        start, end, R, X, G, B, kt, *rest = item
        n = rest[0] if rest else None
        branches.append({"start": start, "end": end, "n": n, "kind": "Тр-р",
                         "name": branch_label("Тр-р", start, end, n), "R": R, "X": X,
                         "y": 1 / complex(R, X), "y_shunt": complex(G, B) * MICRO,
                         "kt": complex(kt)})
    return branches


def ensure_reachable(nodes: list[int], branches: list[dict], base: int) -> None:
    """Проверить, что от базисного узла достижимы все остальные."""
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


def build_admittance(branches: list[dict], index: dict, n: int,
                     shunts: dict, say) -> np.ndarray:
    """Собрать матрицу Y: линии, трансформаторы и шунты узлов."""
    Y = np.zeros((n, n), dtype=complex)
    say("Линии (П-схема):  Yii += y + jB/2,  Yjj += y + jB/2,  Yij = Yji −= y,  y = 1/(R + jX)")
    for branch in branches:
        if branch["kt"] is not None:
            continue
        i, j, y, y_shunt = (index[branch["start"]], index[branch["end"]],
                            branch["y"], branch["y_shunt"])
        Y[i, i] += y + y_shunt / 2
        Y[j, j] += y + y_shunt / 2
        Y[i, j] -= y
        Y[j, i] -= y
        say(f"  {branch['start']}-{branch['end']}: y = {y:.5f}, jB/2 = {y_shunt / 2:.6f}")
    say("\nТрансформаторы:  Yii += y + (G + jB),  Yjj += y/|Кт|²,  Yij −= y/Кт,  Yji −= y/conj(Кт)")
    for branch in branches:
        if branch["kt"] is None:
            continue
        i, j, y, y_shunt, kt = (index[branch["start"]], index[branch["end"]],
                                branch["y"], branch["y_shunt"], branch["kt"])
        Y[i, i] += y + y_shunt
        Y[j, j] += y / abs(kt) ** 2
        Y[i, j] -= y / kt
        Y[j, i] -= y / np.conj(kt)
        say(f"  {branch['start']}-{branch['end']}: y = {y:.5f}, G + jB = {y_shunt:.7f}, "
            f"Кт = {kt:.6g}, y/Кт = {y / kt:.4f}, y/|Кт|² = {y / abs(kt) ** 2:.4f}")
    if shunts:
        say("\nШунты узлов (БСК, реакторы):  Yii += jB")
    for node, B in shunts.items():
        Y[index[node], index[node]] += 1j * B * MICRO
        say(f"  узел {node}: jB = {1j * B * MICRO:.6f}")
    return Y


def build_power_model(data: dict, nodes: list[int], index: dict,
                      U_nom: np.ndarray, fixed_q: dict) -> dict:
    """Сформировать генерацию, нагрузку и functions S(|U|), dS/d|U|."""
    n = len(nodes)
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
        """Потребление узлов при текущих модулях напряжений, МВА."""
        u = U_abs / U_nom
        P_load = S_load_nom.real * (coef_P[:, 0] + coef_P[:, 1] * u + coef_P[:, 2] * u ** 2)
        Q_load = S_load_nom.imag * (coef_Q[:, 0] + coef_Q[:, 1] * u + coef_Q[:, 2] * u ** 2)
        return P_load + 1j * Q_load

    def S(U_abs):
        """Задающая мощность: генерация минус потребление, МВА."""
        return S_gen - load(U_abs)

    def dS_dU(U_abs):
        """Производная S по модулю напряжения из-за СХН."""
        u = U_abs / U_nom
        dP = S_load_nom.real * (coef_P[:, 1] + 2 * coef_P[:, 2] * u)
        dQ = S_load_nom.imag * (coef_Q[:, 1] + 2 * coef_Q[:, 2] * u)
        return -(dP + 1j * dQ) / U_nom

    return {"S_gen": S_gen, "S_load_nom": S_load_nom,
            "load": load, "S": S, "dS_dU": dS_dU}


def build_initial_state(data: dict, nodes: list[int], index: dict,
                        U_nom: np.ndarray, fixed_q: dict) -> dict:
    """Начальные напряжения и типы узлов: базисный, PV и PQ."""
    n = len(nodes)
    base = index[data["BASE_NODE"]]
    U0 = U_nom.astype(complex)
    U0[base] = data["U_BASE"] * np.exp(1j * np.deg2rad(data["DELTA_BASE"]))
    pv = []
    for node, (P, U_set, Q_min, Q_max) in data["GENERATORS"].items():
        if node not in fixed_q:
            U0[index[node]] = U_set
            pv.append(index[node])
    pq = [i for i in range(n) if i != base and i not in pv]
    return {"base": base, "U0": U0, "pv": pv, "pq": pq}


def assemble_network(data: dict, fixed_q: dict | None = None,
                     verbose: bool = False) -> dict:
    """Собрать расчётную модель из исходных данных.

    Ключи словаря оставлены прежними: Y, S, dS_dU, U0, pv, pq, base, U_nom,
    load, fixed_q. Новая часть — только разбиение на функции и имена.
    """
    fixed_q = fixed_q or {}
    nodes = list(data["U_NOM"])
    index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    branches = build_branches(data)
    for branch in branches:
        for end in (branch["start"], branch["end"]):
            if end not in index:
                raise ValueError(f"{branch['name']}: узла {end} нет в U_NOM")
    ensure_reachable(nodes, branches, data["BASE_NODE"])

    def say(*text):
        if verbose:
            print(*text)

    U_nom = np.array([data["U_NOM"][node] for node in nodes], dtype=float)
    Y = build_admittance(branches, index, n, data["SHUNTS"], say)
    power = build_power_model(data, nodes, index, U_nom, fixed_q)
    state = build_initial_state(data, nodes, index, U_nom, fixed_q)

    return {"data": data, "nodes": nodes, "index": index, "branches": branches,
            "Y": Y, "U_nom": U_nom,
            "S_gen": power["S_gen"], "S_load_nom": power["S_load_nom"],
            "load": power["load"], "S": power["S"], "dS_dU": power["dS_dU"],
            "U0": state["U0"], "base": state["base"],
            "pv": state["pv"], "pq": state["pq"], "fixed_q": dict(fixed_q)}


def solve_iterations(network: dict, method: str = "newton",
                     tol: float = iterations.EPS, U0=None, **options) -> dict:
    """Запустить один итерационный метод на уже собранной модели."""
    U, converged, iterations_count, error_trace = iterations.SOLVERS[method](
        network["Y"], network["S"],
        network["U0"] if U0 is None else U0,
        network["pv"], network["pq"],
        tol=tol, dS_dU=network["dS_dU"], **options)
    return {"network": network, "U": U, "converged": converged,
            "iterations": iterations_count, "error_trace": error_trace,
            "method": METHOD_NAMES.get(method, method), "q_limited": []}


def solve(data: dict, method: str = "newton", tol: float = iterations.EPS,
          U0=None, **options) -> dict:
    """Собрать сеть и сразу решить её выбранным методом."""
    return solve_iterations(assemble_network(data), method, tol, U0, **options)


def element_flows(result: dict) -> list[dict]:
    """Токи и мощности по концам ветвей.

    Ii / Sij — со стороны узла начала, Ij / Sji — со стороны конца.
    Сумма Sij + Sji даёт потери в ветви. Токи возвращаются в кА.
    """
    network, U = result["network"], result["U"]
    flows = []
    for branch in network["branches"]:
        i, j = network["index"][branch["start"]], network["index"][branch["end"]]
        y, y_shunt, kt = branch["y"], branch["y_shunt"], branch["kt"]
        Ui, Uj = U[i], U[j]
        if kt is None:
            Ii = y * (Ui - Uj) + y_shunt / 2 * Ui
            Ij = y * (Uj - Ui) + y_shunt / 2 * Uj
        else:
            Ii = (y + y_shunt) * Ui - y / kt * Uj
            Ij = y / abs(kt) ** 2 * Uj - y / np.conj(kt) * Ui
        flows.append({**branch, "Ii": Ii, "Ij": Ij,
                      "Sij": Ui * np.conj(Ii), "Sji": Uj * np.conj(Ij)})
    return flows
