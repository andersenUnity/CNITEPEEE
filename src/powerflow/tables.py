"""Таблицы отчёта: Таблица 1, отклонения от RastrWin3 и систему УУР.

В RASTR_REFERENCE["branches"] лежат только P/Q начала и I max из экспорта.
P/Q конца считаем детерминированно по напряжениям Rastr и параметрам ветви.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .network import SQRT3, element_flows


def current_amperes(S: complex, U_abs: float) -> float:
    """Ток по мощности и напряжению, А."""
    return abs(S) / (SQRT3 * U_abs) * 1e3


def branch_amperes(flow: dict) -> float:
    """Ток ветви: у трансформатора со стороны ВН, у линии — максимум концов."""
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


def rastr_branch_values(model: dict, rastr: dict, branch: dict) -> tuple | None:
    """Вернуть (Pнач, Qнач, Pкон, Qкон, Imax) по напряжениям Rastr."""
    raw = rastr_raw_branch(rastr, branch)
    if raw is None:
        return None
    P1, Q1, Imax = raw[0], raw[1], raw[-1]
    U_map = {node: U * np.exp(1j * np.deg2rad(delta)) for node, (U, delta) in rastr["nodes"].items()}
    Ui, Uj = U_map[branch["start"]], U_map[branch["end"]]
    y, y_shunt, kt = branch["y"], branch["y_shunt"], branch["kt"]
    if kt is None:
        Ij = y * (Uj - Ui) + y_shunt / 2 * Uj
    else:
        Ij = y / abs(kt) ** 2 * Uj - y / np.conj(kt) * Ui
    Sji = Uj * np.conj(Ij)
    return P1, Q1, -Sji.real, -Sji.imag, Imax


def element_values(result: dict) -> pd.DataFrame:
    """Ток, мощность и напряжение по элементам сети для Таблицы 1."""
    network, U = result["network"], result["U"]
    U_abs = np.abs(U)
    rows = {}
    for flow in (f for f in element_flows(result) if f["kt"] is None):
        rows[flow["name"]] = (branch_amperes(flow), flow["Sij"],
                              U_abs[network["index"][flow["start"]]])
    S_load = network["load"](U_abs)
    for node in network["data"]["LOADS"]:
        i = network["index"][node]
        rows[f"Нагрузка {node}"] = (current_amperes(S_load[i], U_abs[i]), S_load[i], U_abs[i])
    for flow in (f for f in element_flows(result) if f["kt"] is not None):
        rows[flow["name"]] = (branch_amperes(flow), flow["Sij"],
                              U_abs[network["index"][flow["start"]]])
    return pd.DataFrame({"I, А": [r[0] for r in rows.values()],
                         "P, МВт": [r[1].real for r in rows.values()],
                         "Q, Мвар": [r[1].imag for r in rows.values()],
                         "U, кВ": [r[2] for r in rows.values()]},
                        index=pd.Index(list(rows), name="Элемент сети"))


def rastr_element_values(model: dict) -> pd.DataFrame | None:
    """Те же величины, но по эталонным напряжениям RastrWin3."""
    rastr = model["data"].get("RASTR_REFERENCE")
    if not rastr:
        return None
    U_rastr = {node: values[0] for node, values in rastr["nodes"].items()}
    rows = {}
    for kind in ("Линия", "Тр-р"):
        for branch in (b for b in model["branches"] if b["kind"] == kind):
            values = rastr_branch_values(model, rastr, branch)
            if values is None:
                continue
            rows[branch["name"]] = (values[4], complex(values[0], values[1]), U_rastr[branch["start"]])
        if kind == "Линия":
            U_abs = np.array([U_rastr[node] for node in model["nodes"]])
            S_load = model["load"](U_abs)
            for node in model["data"]["LOADS"]:
                i = model["index"][node]
                rows[f"Нагрузка {node}"] = (current_amperes(S_load[i], U_abs[i]), S_load[i], U_abs[i])
    return pd.DataFrame({"I, А": [r[0] for r in rows.values()],
                         "P, МВт": [r[1].real for r in rows.values()],
                         "Q, Мвар": [r[1].imag for r in rows.values()],
                         "U, кВ": [r[2] for r in rows.values()]},
                        index=pd.Index(list(rows), name="Элемент сети"))


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Таблица 1 методички: методы и RastrWin рядом."""
    def block(values: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "I_ij, А": values["I, А"],
            "S_ij, МВА": [f"{P:.3f}{Q:+.3f}j" for P, Q in zip(values["P, МВт"], values["Q, Мвар"])],
            "U_i, кВ": values["U, кВ"],
        }, index=values.index)
    blocks = {label: block(element_values(result)) for label, result in results.items()}
    rastr = rastr_element_values(next(iter(results.values()))["network"])
    if rastr is not None:
        blocks["RastrWin"] = block(rastr.reindex(next(iter(blocks.values())).index))
    return pd.concat(blocks, axis=1)


def deviation_table(results: dict[str, dict], relative: bool = False) -> pd.DataFrame | None:
    """Разности «расчёт − RastrWin3» по элементам сети."""
    rastr = rastr_element_values(next(iter(results.values()))["network"])
    if rastr is None:
        return None
    blocks = {}
    for label, result in results.items():
        calculated = element_values(result)
        reference = rastr.reindex(calculated.index)
        block = pd.DataFrame(index=calculated.index)
        for column in calculated.columns:
            quantity, unit = column.split(", ")
            delta = calculated[column] - reference[column]
            block[f"Δ{quantity}, {'%' if relative else unit}"] = (
                delta / reference[column].abs().where(reference[column] != 0) * 100 if relative else delta)
        blocks[label] = block
    return pd.concat(blocks, axis=1)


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
