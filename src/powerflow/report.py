"""Таблицы для отчёта по результату расчёта (словарь result из model.solve).

Таблица 1 методички — «Сравнительные результаты расчётов УУР различными
методами»: для каждого элемента сети (линии, нагрузки, трансформаторы)
ток I_ij, А; мощность S_ij, МВА; напряжение U_i, кВ.
Результаты RastrWin3 для сравнения — раздел RASTR в input/scheme.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import core
from .model import MICRO, SQRT3, branch_flows


def _current_A(S: complex, U_abs: float) -> float:
    """Ток по мощности (МВА) и линейному напряжению (кВ), А."""
    return abs(S) / (SQRT3 * U_abs) * 1e3


def node_table(result: dict) -> pd.DataFrame:
    """Напряжения узлов, генерация, нагрузка (с СХН), выдача шунтов."""
    model, U = result["model"], result["U"]
    U_abs = np.abs(U)
    S_load = model["load"](U_abs)
    S_gen = core.node_powers(model["Y"], U) + S_load
    pq_without_generation = [i for i in model["pq"] if model["S_gen"][i] == 0]
    S_gen[pq_without_generation] = 0          # убрать численный шум
    b_shunt = np.array([model["data"]["SHUNTS"].get(node, 0.0) for node in model["nodes"]]) * MICRO
    node_type = ["База" if i == model["base"] else "Ген" if i in model["pv"] else "Нагр"
                 for i in range(len(model["nodes"]))]
    return pd.DataFrame({
        "Тип": node_type, "U, кВ": U_abs, "δ, град": np.rad2deg(np.angle(U)),
        "Pг, МВт": S_gen.real, "Qг, Мвар": S_gen.imag,
        "Pн, МВт": S_load.real, "Qн, Мвар": S_load.imag,
        "Qш, Мвар": U_abs ** 2 * b_shunt,
    }, index=pd.Index(model["nodes"], name="Узел"))


def branch_table(result: dict) -> pd.DataFrame:
    """Перетоки в начале и конце ветвей (направление начало → конец), потери, токи."""
    rows = []
    for flow in branch_flows(result):
        Sij, Sji = flow["Sij"], flow["Sji"]
        rows.append({
            "Ветвь": flow["name"],
            "Pнач, МВт": Sij.real, "Qнач, Мвар": Sij.imag,
            "Pкон, МВт": -Sji.real, "Qкон, Мвар": -Sji.imag,   # пришло в узел конца
            "dP, МВт": (Sij + Sji).real, "dQ, Мвар": (Sij + Sji).imag,
            "Iнач, А": abs(flow["Ii"]) / SQRT3 * 1e3, "Iкон, А": abs(flow["Ij"]) / SQRT3 * 1e3,
        })
    return pd.DataFrame(rows).set_index("Ветвь")


def power_balance(result: dict) -> pd.DataFrame:
    """Проверка по балансу мощностей (п. 7 задания 1):
    Генерация = Нагрузка + Потери в ветвях + Потребление шунтов узлов."""
    model, U = result["model"], result["U"]
    nodes = node_table(result)
    S_gen = (nodes["Pг, МВт"] + 1j * nodes["Qг, Мвар"]).to_numpy()
    S_load = (nodes["Pн, МВт"] + 1j * nodes["Qн, Мвар"]).to_numpy()
    flows = branch_flows(result)
    losses_lines = sum((f["Sij"] + f["Sji"] for f in flows if f["kt"] is None), 0j)
    losses_transformers = sum((f["Sij"] + f["Sji"] for f in flows if f["kt"] is not None), 0j)
    S_shunts = sum(abs(U[model["index"][node]]) ** 2 * np.conj(1j * B * MICRO)
                   for node, B in model["data"]["SHUNTS"].items())
    imbalance = S_gen.sum() - S_load.sum() - losses_lines - losses_transformers - S_shunts
    rows = {
        "Генерация всего": S_gen.sum(),
        "  в т.ч. базисно-балансирующий узел": S_gen[model["base"]],
        "Нагрузка (с учётом СХН)": S_load.sum(),
        "Потери в линиях": losses_lines,
        "Потери в трансформаторах": losses_transformers,
        "Шунты узлов (потребление; БСК — отрицательное Q)": S_shunts,
        "Небаланс": imbalance,
    }
    return pd.DataFrame({"P, МВт": {k: v.real for k, v in rows.items()},
                         "Q, Мвар": {k: v.imag for k, v in rows.items()}})


# ---------------------------------------------------------------------------
# Таблица 1 и сравнение с RastrWin3
# ---------------------------------------------------------------------------


def element_table(result: dict) -> pd.DataFrame:
    """I_ij, S_ij, U_i по элементам сети: линии, нагрузки, трансформаторы.
    Ветви — ток и мощность в начале, напряжение узла начала; нагрузки —
    ток и мощность нагрузки (с СХН), напряжение узла."""
    model, U = result["model"], result["U"]
    U_abs = np.abs(U)
    flows = branch_flows(result)
    rows = {}
    for flow in (f for f in flows if f["kt"] is None):
        rows[flow["name"]] = (abs(flow["Ii"]) / SQRT3 * 1e3, flow["Sij"], U_abs[model["index"][flow["start"]]])
    S_load = model["load"](U_abs)
    for node in model["data"]["LOADS"]:
        i = model["index"][node]
        rows[f"Нагрузка {node}"] = (_current_A(S_load[i], U_abs[i]), S_load[i], U_abs[i])
    for flow in (f for f in flows if f["kt"] is not None):
        rows[flow["name"]] = (abs(flow["Ii"]) / SQRT3 * 1e3, flow["Sij"], U_abs[model["index"][flow["start"]]])
    return pd.DataFrame({"I, А": [r[0] for r in rows.values()],
                         "P, МВт": [r[1].real for r in rows.values()],
                         "Q, Мвар": [r[1].imag for r in rows.values()],
                         "U, кВ": [r[2] for r in rows.values()]},
                        index=pd.Index(list(rows), name="Элемент сети"))


def rastr_element_table(model: dict) -> pd.DataFrame | None:
    """Те же величины по данным RastrWin3 (раздел RASTR входных данных)."""
    rastr = model["data"].get("RASTR")
    if not rastr:
        return None
    U_rastr = {node: values[0] for node, values in rastr["nodes"].items()}
    rows = {}
    for kind in ("Линия", "Тр-р"):
        for branch in (b for b in model["branches"] if b["kind"] == kind):
            values = rastr["branches"].get((branch["start"], branch["end"]))
            if values is None:
                continue
            rows[branch["name"]] = (values[4], complex(values[0], values[1]), U_rastr[branch["start"]])
        if kind == "Линия":   # нагрузки — между линиями и трансформаторами
            U_abs = np.array([U_rastr[node] for node in model["nodes"]])
            S_load = model["load"](U_abs)
            for node in model["data"]["LOADS"]:
                i = model["index"][node]
                rows[f"Нагрузка {node}"] = (_current_A(S_load[i], U_abs[i]), S_load[i], U_abs[i])
    return pd.DataFrame({"I, А": [r[0] for r in rows.values()],
                         "P, МВт": [r[1].real for r in rows.values()],
                         "Q, Мвар": [r[1].imag for r in rows.values()],
                         "U, кВ": [r[2] for r in rows.values()]},
                        index=pd.Index(list(rows), name="Элемент сети"))


def _table1_block(values: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "I_ij, А": values["I, А"],
        "S_ij, МВА": [f"{P:.3f}{Q:+.3f}j" for P, Q in zip(values["P, МВт"], values["Q, Мвар"])],
        "U_i, кВ": values["U, кВ"],
    }, index=values.index)


def table1(results: dict[str, dict]) -> pd.DataFrame:
    """Таблица 1: результаты методов и RastrWin3 рядом."""
    blocks = {label: _table1_block(element_table(result)) for label, result in results.items()}
    rastr = rastr_element_table(next(iter(results.values()))["model"])
    if rastr is not None:
        blocks["RastrWin"] = _table1_block(rastr.reindex(next(iter(blocks.values())).index))
    return pd.concat(blocks, axis=1)


def deviations(results: dict[str, dict], relative: bool = False) -> pd.DataFrame | None:
    """Разности «расчёт − RastrWin3» по элементам сети для каждого метода
    (в А, МВт, Мвар, кВ или, при relative=True, в % от RastrWin3)."""
    rastr = rastr_element_table(next(iter(results.values()))["model"])
    if rastr is None:
        return None
    blocks = {}
    for label, result in results.items():
        calculated = element_table(result)
        reference = rastr.reindex(calculated.index)
        block = pd.DataFrame(index=calculated.index)
        for column in calculated.columns:
            quantity, unit = column.split(", ")
            difference = calculated[column] - reference[column]
            if relative:
                block[f"Δ{quantity}, %"] = difference / reference[column].abs().where(reference[column] != 0) * 100
            else:
                block[f"Δ{quantity}, {unit}"] = difference
        blocks[label] = block
    return pd.concat(blocks, axis=1)


def accuracy_summary(results: dict[str, dict]) -> pd.DataFrame | None:
    """Наибольшие по модулю отклонения от RastrWin3 и число итераций по методам."""
    absolute, percent = deviations(results), deviations(results, relative=True)
    if absolute is None:
        return None
    rows = {}
    for label, result in results.items():
        row = {f"max|{c}|": v for c, v in absolute[label].abs().max().items()}
        row |= {f"max|{c}|": v for c, v in percent[label].abs().max().items()}
        row["Итераций"] = result["iterations"]
        rows[label] = row
    return pd.DataFrame(rows).T.astype({"Итераций": int})


def node_comparison(results: dict[str, dict]) -> pd.DataFrame | None:
    """Напряжения узлов (модуль и угол): методы, RastrWin3, разности."""
    model = next(iter(results.values()))["model"]
    rastr = model["data"].get("RASTR")
    if not rastr:
        return None
    index = pd.Index(model["nodes"], name="Узел")
    U_rastr = np.array([rastr["nodes"][node][0] for node in model["nodes"]])
    delta_rastr = np.array([rastr["nodes"][node][1] for node in model["nodes"]])
    blocks = {"RastrWin": pd.DataFrame({"U, кВ": U_rastr, "δ, град": delta_rastr}, index=index)}
    for label, result in results.items():
        U_abs, delta = np.abs(result["U"]), np.rad2deg(np.angle(result["U"]))
        blocks[label] = pd.DataFrame({"U, кВ": U_abs, "δ, град": delta, "ΔU, кВ": U_abs - U_rastr,
                                      "Δδ, град": delta - delta_rastr}, index=index)
    return pd.concat(blocks, axis=1)


def flow_comparison(result: dict) -> pd.DataFrame | None:
    """Перетоки и токи ветвей: расчёт, RastrWin3, разность."""
    rastr = result["model"]["data"].get("RASTR")
    if not rastr:
        return None
    calculated = branch_table(result)
    columns = ["Pнач, МВт", "Qнач, Мвар", "Pкон, МВт", "Qкон, Мвар", "Iнач, А", "Iкон, А"]
    table = {}
    for flow in result["model"]["branches"]:
        values = rastr["branches"].get((flow["start"], flow["end"]))
        if values is None:
            continue
        row = {}
        for column, rastr_value in zip(columns, values):
            value = calculated.loc[flow["name"], column]
            row[(column, "расчёт")], row[(column, "RastrWin")], row[(column, "Δ")] = (
                value, rastr_value, value - rastr_value)
        table[flow["name"]] = row
    frame = pd.DataFrame.from_dict(table, orient="index")
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    frame.index.name = "Ветвь"
    return frame


def base_and_generators(result: dict) -> pd.DataFrame:
    """Мощность базисного узла и Q генераторов: расчёт и RastrWin3."""
    model = result["model"]
    nodes = node_table(result)
    rastr = model["data"].get("RASTR") or {}
    base_node = model["nodes"][model["base"]]
    rows = {f"Базисный узел {base_node}: P, МВт": (nodes.loc[base_node, "Pг, МВт"],
                                                   complex(rastr.get("S_base", np.nan)).real),
            f"Базисный узел {base_node}: Q, Мвар": (nodes.loc[base_node, "Qг, Мвар"],
                                                    complex(rastr.get("S_base", np.nan)).imag)}
    for node, (P, U_set, Q_min, Q_max) in model["data"]["GENERATORS"].items():
        rows[f"Генератор {node}: Q, Мвар ({Q_min:g}…{Q_max:g})"] = (
            nodes.loc[node, "Qг, Мвар"], rastr.get("Q_gen", {}).get(node, np.nan))
    table = pd.DataFrame(rows, index=["Расчёт", "RastrWin"]).T
    table["Δ"] = table["Расчёт"] - table["RastrWin"]
    return table


def equations_text(model: dict, digits: int = 4) -> str:
    """Система уравнений установившегося режима в форме баланса мощностей
    (п. 4 задания 1) с численными G_ij, B_ij и правыми частями при Uном."""
    Y, nodes = model["Y"], model["nodes"]
    base = model["base"]
    lines = [(f"Базисно-балансирующий узел {nodes[base]}: U{nodes[base]} = {abs(model['U0'][base]):g} кВ, "
              f"δ{nodes[base]} = {np.rad2deg(np.angle(model['U0'][base])):g}°")]
    for i in model["pv"]:
        lines.append(f"Генераторный узел {nodes[i]}: U{nodes[i]} = {abs(model['U0'][i]):g} кВ (задано)")
    lines.append("")
    S_nominal = model["S"](model["U_nom"])

    def terms(i: int, quantity: str) -> str:
        parts = []
        for j in np.flatnonzero(Y[i]):
            G, B = round(Y[i, j].real, digits), round(Y[i, j].imag, digits)
            a, b = nodes[i], nodes[j]
            if i == j:
                parts.append(f"{G if quantity == 'P' else -B:g}·U{a}")
            elif quantity == "P":
                parts.append(f"U{b}·({G:g}·cos δ{a}{b} + {B:g}·sin δ{a}{b})")
            else:
                parts.append(f"U{b}·({G:g}·sin δ{a}{b} − {B:g}·cos δ{a}{b})")
        return " + ".join(parts)

    for i in sorted(model["pv"] + model["pq"]):
        lines.append(f"P{nodes[i]}: U{nodes[i]}·[{terms(i, 'P')}] = {S_nominal[i].real:.3f}")
        if i in model["pq"]:
            lines.append(f"Q{nodes[i]}: U{nodes[i]}·[{terms(i, 'Q')}] = {S_nominal[i].imag:.3f}")
    lines += ["", ("δij = δi − δj; G, B — См; U — кВ; правые части — Pг − Pн, Qг − Qн при Uном "
                   "(с СХН нагрузка зависит от U).")]
    return "\n".join(lines)
