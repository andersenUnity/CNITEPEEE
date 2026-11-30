"""Таблицы отчёта: ветви, узлы, отклонения от RastrWin3 и система УУР.

В таблице «Ветви» для каждого элемента показываются P/Q начала и Imax:
у линий Imax — больший из токов двух концов, у трансформаторов — ток
стороны ВН. В таблице «Узлы» — напряжения, генерация, потребление и выдача
шунтов. Мощность базисно-балансирующего узла записывается в Pг/Qг.
Знаки физические: генерация, потребление и выдача шунта положительны
в своих колонках; в уравнениях шунт входит со знаком минус.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .iterations import power_injection
from .network import MICRO, SQRT3, element_flows

BRANCH_COLUMNS = ("Pнач, МВт", "Qнач, Мвар", "Imax, А")
NODE_COLUMNS = ("|U|, кВ", "δ, град", "Pг, МВт", "Qг, Мвар",
                "Pн, МВт", "Qн, Мвар", "Qш, Мвар")


def branch_amperes(flow: dict) -> float:
    """Ток ветви в амперах: у трансформатора ВН, у линии — максимум концов."""
    current = abs(flow["Ii"]) if flow["kt"] is not None else max(abs(flow["Ii"]), abs(flow["Ij"]))
    return current / SQRT3 * 1e3


def rastr_raw_branch(rastr: dict, branch: dict) -> tuple | None:
    """Найти строку экспорта для ветви по (начало, конец, n)."""
    values = rastr.get("branches", {})
    if branch.get("n") is not None:
        key = (branch["start"], branch["end"], branch["n"])
        if key in values:
            return values[key]
    return values.get((branch["start"], branch["end"]))


def branch_table(results: dict[str, dict]) -> pd.DataFrame:
    """Перетоки P/Q начала и Imax по ветвям для методов и RastrWin3."""
    network = next(iter(results.values()))["network"]
    branches = network["branches"]
    index = pd.Index([branch["name"] for branch in branches], name="Элемент сети")
    blocks = {}

    for label, result in results.items():
        flows = {flow["name"]: flow for flow in element_flows(result)}
        rows = []
        for branch in branches:
            flow = flows[branch["name"]]
            rows.append((flow["Sij"].real, flow["Sij"].imag, branch_amperes(flow)))
        blocks[label] = pd.DataFrame(rows, index=index, columns=list(BRANCH_COLUMNS))

    rastr = network["data"].get("RASTR_REFERENCE")
    if rastr:
        rows = []
        for branch in branches:
            raw = rastr_raw_branch(rastr, branch)
            rows.append((np.nan, np.nan, np.nan) if raw is None else (raw[0], raw[1], raw[-1]))
        blocks["RastrWin"] = pd.DataFrame(rows, index=index, columns=list(BRANCH_COLUMNS))

    return pd.concat(blocks, axis=1)


def _shunt_reactive(network: dict, U_abs: np.ndarray) -> np.ndarray:
    """Выдача реактивной мощности шунтов: плюс для БСК, минус для реактора."""
    q_shunt = np.zeros(len(network["nodes"]))
    for node, B_micro in network["data"].get("SHUNTS", {}).items():
        i = network["index"][node]
        q_shunt[i] = B_micro * MICRO * U_abs[i] ** 2
    return q_shunt


def _node_frame(network: dict, U_abs: np.ndarray, delta: np.ndarray,
                p_gen: np.ndarray, q_gen: np.ndarray,
                p_load: np.ndarray, q_load: np.ndarray,
                q_shunt: np.ndarray) -> pd.DataFrame:
    """Собрать одну колонку методов для таблицы узлов."""
    values = {
        "|U|, кВ": U_abs,
        "δ, град": delta,
        "Pг, МВт": p_gen,
        "Qг, Мвар": q_gen,
        "Pн, МВт": p_load,
        "Qн, Мвар": q_load,
        "Qш, Мвар": q_shunt,
    }
    return pd.DataFrame(values, index=pd.Index(network["nodes"], name="Узел"))


def _calculated_node_frame(network: dict, U: np.ndarray) -> pd.DataFrame:
    """Узловые величины по решению выбранного метода."""
    n = len(network["nodes"])
    U_abs = np.abs(U)
    delta = np.rad2deg(np.angle(U))
    S_calc = power_injection(network["Y"], U)
    S_load = network["load"](U_abs)
    p_load, q_load = S_load.real, S_load.imag
    q_shunt = _shunt_reactive(network, U_abs)

    p_gen = np.zeros(n)
    q_gen = np.zeros(n)
    for node, (P, _U_set, _q_min, _q_max) in network["data"].get("GENERATORS", {}).items():
        i = network["index"][node]
        p_gen[i] = P
        # S_calc = Pг − Pн + j(Qг − Qн − Qш), поэтому добавляем Qн и Qш обратно.
        q_gen[i] = S_calc[i].imag + q_load[i] + q_shunt[i]

    # Базисно-балансирующий узел тоже генератор: его Sбал идёт в Pг/Qг.
    base = network["base"]
    p_gen[base] = S_calc[base].real + p_load[base]
    q_gen[base] = S_calc[base].imag + q_load[base] + q_shunt[base]

    return _node_frame(network, U_abs, delta, p_gen, q_gen, p_load, q_load, q_shunt)


def _rastr_node_frame(network: dict) -> pd.DataFrame:
    """Узловые величины по эталонным напряжениям и данным RastrWin3."""
    rastr = network["data"]["RASTR_REFERENCE"]
    n = len(network["nodes"])
    U_abs = np.array([rastr["nodes"][node][0] for node in network["nodes"]], dtype=float)
    delta = np.array([rastr["nodes"][node][1] for node in network["nodes"]], dtype=float)
    S_load = network["load"](U_abs)
    p_load, q_load = S_load.real, S_load.imag
    q_shunt = _shunt_reactive(network, U_abs)

    p_gen = np.zeros(n)
    q_gen = np.zeros(n)
    for node, (P, _U_set, _q_min, _q_max) in network["data"].get("GENERATORS", {}).items():
        i = network["index"][node]
        p_gen[i] = P
        q_gen[i] = rastr.get("Q_gen", {}).get(node, np.nan)

    # Sбал из RastrWin3 тоже записываем в генерацию узла 12.
    s_base = rastr.get("S_base")
    if s_base is not None:
        base = network["base"]
        p_gen[base] = s_base.real
        q_gen[base] = s_base.imag

    return _node_frame(network, U_abs, delta, p_gen, q_gen, p_load, q_load, q_shunt)


def node_table(results: dict[str, dict]) -> pd.DataFrame:
    """Напряжения, генерация, потребление и шунты по узлам."""
    network = next(iter(results.values()))["network"]
    blocks = {
        label: _calculated_node_frame(network, result["U"])
        for label, result in results.items()
    }
    if network["data"].get("RASTR_REFERENCE"):
        blocks["RastrWin"] = _rastr_node_frame(network)
    return pd.concat(blocks, axis=1)


def _deviations(table: pd.DataFrame, relative: bool) -> pd.DataFrame | None:
    """Разности «расчёт − RastrWin3» для уже готовой широкой таблицы."""
    if "RastrWin" not in table.columns.get_level_values(0):
        return None
    reference = table["RastrWin"]
    blocks = {}
    for label in table.columns.get_level_values(0).unique():
        if label == "RastrWin":
            continue
        calculated = table[label]
        block = pd.DataFrame(index=calculated.index)
        for column in calculated.columns:
            quantity, unit = column.split(", ", 1)
            delta = calculated[column] - reference[column]
            if relative:
                denominator = reference[column].abs().where(reference[column] != 0)
                value = delta / denominator * 100
                # 0 против 0 — это совпадение, а не неопределённое отклонение.
                both_zero = (delta == 0) & (reference[column] == 0)
                value = value.where(~both_zero, 0.0)
                name = f"Δ{quantity}, %"
            else:
                value = delta
                name = f"Δ{quantity}, {unit}"
            block[name] = value
        blocks[label] = block
    return pd.concat(blocks, axis=1)


def branch_deviation_table(results: dict[str, dict], relative: bool = False) -> pd.DataFrame | None:
    """Отклонения по ветвям: абсолютные или процентные."""
    return _deviations(branch_table(results), relative)


def node_deviation_table(results: dict[str, dict], relative: bool = False) -> pd.DataFrame | None:
    """Отклонения по узлам: абсолютные или процентные."""
    return _deviations(node_table(results), relative)


def equations_text(model: dict) -> str:
    """Система УУР в численном виде (для текстового файла)."""
    Y, U_nom = model["Y"], model["U_nom"]
    S_nominal = model["S"](U_nom)
    lines = ["Система УУР: Re[Ui·conj(Σ Yij·Uj)] − Pзад_i = 0, Im[...] − Qзад_i = 0\n"]
    lines.append("Матрица Y, См:")
    for i, node_i in enumerate(model["nodes"]):
        for j, node_j in enumerate(model["nodes"]):
            y = Y[i, j]
            if abs(y) > 1e-12:
                lines.append(f"  Y{i+1}{j+1} ({node_i}-{node_j}) = {y.real:+.6g}{y.imag:+.6g}j")
    lines.append("\nSзад при Uном, МВА:")
    for node, S in zip(model["nodes"], S_nominal):
        lines.append(f"  S{node} = {S.real:+.3f}{S.imag:+.3f}j")
    return "\n".join(lines)
