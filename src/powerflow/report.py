"""Таблицы для отчёта: баланс мощностей и сравнение методов с RastrWin3.

Таблица 1 методички — «Сравнительные результаты расчётов УУР различными
методами»: для каждого элемента сети (линии, нагрузки, трансформаторы)
ток I_ij, А; мощность S_ij, МВА; напряжение U_i, кВ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .network import MICRO, Network, is_transformer
from .solvers import SQRT3, PowerFlowResult


def _current_A(S: complex, U_abs: float) -> float:
    """Ток по мощности (МВА) и линейному напряжению (кВ), А."""
    return abs(S) / (SQRT3 * U_abs) * 1e3


def power_balance(result: PowerFlowResult) -> pd.DataFrame:
    """Проверка расчёта по балансу мощностей (п. 7 задания 1).

    Генерация = Нагрузка + Потери в ветвях + Мощность шунтов узлов.
    Небаланс должен быть близок к нулю (порядка точности расчёта).
    """
    net = result.network
    U_abs = np.abs(result.U)
    S_gen, S_load = result.S_gen, result.S_load
    flows = result.branch_flows()
    losses_lines = sum((flow["S_start"] + flow["S_end"] for flow in flows
                        if not is_transformer(flow["branch"])), 0j)
    losses_transformers = sum((flow["S_start"] + flow["S_end"] for flow in flows
                               if is_transformer(flow["branch"])), 0j)
    y_node_shunt = (net.nodes["gsh"].to_numpy() + 1j * net.nodes["bsh"].to_numpy()) * MICRO
    S_node_shunts = (U_abs ** 2 * np.conj(y_node_shunt)).sum()
    imbalance = S_gen.sum() - S_load.sum() - losses_lines - losses_transformers - S_node_shunts
    rows = {
        "Генерация всего": S_gen.sum(),
        "  в т.ч. базисно-балансирующий узел": S_gen[net.slack_idx].sum(),
        "Нагрузка (с учётом СХН)": S_load.sum(),
        "Потери в линиях": losses_lines,
        "Потери в трансформаторах": losses_transformers,
        "Шунты узлов (потребление; БСК — отрицательное Q)": S_node_shunts,
        "Небаланс": imbalance,
    }
    return pd.DataFrame({"P, МВт": {item: S.real for item, S in rows.items()},
                         "Q, Мвар": {item: S.imag for item, S in rows.items()}})


def _element_names(net: Network) -> list[str]:
    """Названия элементов сети в порядке таблицы 1: линии, нагрузки, трансформаторы."""
    lines, transformers, loads = [], [], []
    for branch in net.branches.itertuples():
        kind = "Тр-р" if is_transformer(branch) else "Линия"
        name = branch.name or f"{kind} {branch.ip}-{branch.iq}"
        (transformers if is_transformer(branch) else lines).append(name)
    for node in net.nodes.itertuples():
        if node.pn or node.qn:
            loads.append(f"Нагрузка {node.ny}" + (f" ({node.name})" if node.name else ""))
    return lines + loads + transformers


def element_table(result: PowerFlowResult, current: str = "start") -> pd.DataFrame:
    """Значения I_ij, S_ij, U_i по элементам сети для одного расчёта.

    Линия, трансформатор: мощность в начале ветви, напряжение узла начала,
    ток в начале ветви (current="start") или наибольший из токов по концам
    (current="max" — как «I max» в RastrWin3).
    Нагрузка: ток и мощность нагрузки (с учётом СХН), напряжение узла.
    """
    net = result.network
    U_abs = np.abs(result.U)
    lines, transformers = [], []
    for flow in result.branch_flows():
        branch = flow["branch"]
        I_kA = (abs(flow["I_start"]) if current == "start"
                else max(abs(flow["I_start"]), abs(flow["I_end"])))
        row = {"I, А": I_kA / SQRT3 * 1e3, "P, МВт": flow["S_start"].real,
               "Q, Мвар": flow["S_start"].imag, "U, кВ": U_abs[branch.i_start]}
        (transformers if is_transformer(branch) else lines).append(row)
    loads = []
    S_load = result.S_load
    for i, node in enumerate(net.nodes.itertuples()):
        if node.pn or node.qn:
            loads.append({"I, А": _current_A(S_load[i], U_abs[i]), "P, МВт": S_load[i].real,
                          "Q, Мвар": S_load[i].imag, "U, кВ": U_abs[i]})
    return pd.DataFrame(lines + loads + transformers,
                        index=pd.Index(_element_names(net), name="Элемент сети"))


def _current_mode(rastr: pd.DataFrame | None) -> str:
    return rastr.attrs.get("current", "start") if rastr is not None else "start"


def _complex_text(P: float, Q: float) -> str:
    return f"{P:.2f}{Q:+.2f}j"


def comparison_table(results: dict[str, PowerFlowResult],
                     rastr: pd.DataFrame | None = None) -> pd.DataFrame:
    """Таблица 1: результаты нескольких методов (и RastrWin3) рядом.

    results — {подпись: результат}, например {"Метод Ньютона": result, ...}.
    rastr   — результаты RastrWin3: rastr_results() или read_rastr()
              (индекс — элемент сети; столбцы I, P, Q, U).
    """
    current = _current_mode(rastr)
    blocks = {}
    for label, result in results.items():
        values = element_table(result, current)
        blocks[label] = pd.DataFrame({
            "I_ij, А": values["I, А"],
            "S_ij, МВА": [_complex_text(P, Q) for P, Q in zip(values["P, МВт"], values["Q, Мвар"])],
            "U_i, кВ": values["U, кВ"],
        }, index=values.index)
    if rastr is not None:
        rastr_values = rastr.reindex(next(iter(blocks.values())).index)
        blocks["RastrWin"] = pd.DataFrame({
            "I_ij, А": rastr_values["I"],
            "S_ij, МВА": [_complex_text(P, Q) if pd.notna(P) else ""
                          for P, Q in zip(rastr_values["P"], rastr_values["Q"])],
            "U_i, кВ": rastr_values["U"],
        }, index=rastr_values.index)
    return pd.concat(blocks, axis=1)


# (столбец element_table, столбец таблицы RastrWin3)
_QUANTITIES = (("I, А", "I"), ("P, МВт", "P"), ("Q, Мвар", "Q"), ("U, кВ", "U"))


def deviation_table(results: PowerFlowResult | dict[str, PowerFlowResult],
                    rastr: pd.DataFrame, relative: bool = False) -> pd.DataFrame:
    """Таблица разностей «расчёт − RastrWin3» по элементам сети (п. 8–9).

    Для одного результата — столбцы ΔI, ΔP, ΔQ, ΔU; для словаря методов —
    те же столбцы под каждым методом. relative=True — в процентах от
    значения RastrWin3, иначе в именованных единицах (А, МВт, Мвар, кВ).
    """
    single = isinstance(results, PowerFlowResult)
    if single:
        results = {"": results}
    current = _current_mode(rastr)
    blocks = {}
    for label, result in results.items():
        calculated = element_table(result, current)
        rastr_values = rastr.reindex(calculated.index)
        deviations = pd.DataFrame(index=calculated.index)
        for column, rastr_column in _QUANTITIES:
            reference = rastr_values[rastr_column].astype(float)
            difference = calculated[column] - reference
            quantity, unit = column.split(", ")
            if relative:
                nonzero = reference.abs().where(reference != 0)
                deviations[f"Δ{quantity}, %"] = difference / nonzero * 100
            else:
                deviations[f"Δ{quantity}, {unit}"] = difference
        blocks[label] = deviations
    return blocks[""] if single else pd.concat(blocks, axis=1)


def accuracy_summary(results: dict[str, PowerFlowResult], rastr: pd.DataFrame) -> pd.DataFrame:
    """Сводка точности: наибольшие по модулю отклонения от RastrWin3 по каждому методу."""
    rows = {}
    for label, result in results.items():
        max_absolute = deviation_table(result, rastr).abs().max()
        max_percent = deviation_table(result, rastr, relative=True).abs().max()
        row = {f"max|{column}|": value for column, value in max_absolute.items()}
        row |= {f"max|{column}|": value for column, value in max_percent.items()}
        row["Итераций"] = result.iterations
        rows[label] = row
    return pd.DataFrame(rows).T.astype({"Итераций": int})


def node_comparison(results: dict[str, PowerFlowResult]) -> pd.DataFrame | None:
    """Напряжения узлов: модуль и угол по методам и по RastrWin3, разности."""
    net = next(iter(results.values())).network
    nodes = net.nodes
    if "u_rastr" not in nodes or nodes["u_rastr"].isna().all():
        return None
    U_rastr = nodes["u_rastr"].to_numpy(dtype=float)
    delta_rastr = (nodes["delta_rastr"].to_numpy(dtype=float) if "delta_rastr" in nodes
                   else np.full(net.n_nodes, np.nan))
    index = pd.Index(nodes["ny"].to_numpy(), name="Узел")
    blocks = {"RastrWin": pd.DataFrame({"U, кВ": U_rastr, "δ, град": delta_rastr}, index=index)}
    for label, result in results.items():
        U_abs, delta = np.abs(result.U), np.rad2deg(np.angle(result.U))
        blocks[label] = pd.DataFrame({"U, кВ": U_abs, "δ, град": delta,
                                      "ΔU, кВ": U_abs - U_rastr, "Δδ, град": delta - delta_rastr},
                                     index=index)
    return pd.concat(blocks, axis=1)


def flow_comparison(result: PowerFlowResult) -> pd.DataFrame | None:
    """Перетоки мощности и токи по ветвям: расчёт, RastrWin3 и разности."""
    branches = result.network.branches
    if not {"p_ip_rastr", "q_ip_rastr"} <= set(branches.columns):
        return None
    calculated = result.branch_table()
    branch_names = [name or f"{ip}-{iq}" for name, ip, iq
                    in zip(calculated["Название"], calculated["ip"], calculated["iq"])]
    # (столбец branch_table, столбец с результатом RastrWin3)
    pairs = [("Pнач, МВт", "p_ip_rastr"), ("Qнач, Мвар", "q_ip_rastr"),
             ("Pкон, МВт", "p_iq_rastr"), ("Qкон, Мвар", "q_iq_rastr"),
             ("Iнач, А", "i_ip_rastr"), ("Iкон, А", "i_iq_rastr")]
    if "i_ip_rastr" not in branches and "i_max_rastr" in branches:
        calculated["Imax, А"] = calculated[["Iнач, А", "Iкон, А"]].max(axis=1)
        pairs.append(("Imax, А", "i_max_rastr"))
    columns = {}
    for column, rastr_column in pairs:
        if rastr_column not in branches:
            continue
        rastr_values = branches[rastr_column].to_numpy(dtype=float)
        columns[(column, "расчёт")] = calculated[column].to_numpy()
        columns[(column, "RastrWin")] = rastr_values
        columns[(column, "Δ")] = calculated[column].to_numpy() - rastr_values
    table = pd.DataFrame(columns, index=pd.Index(branch_names, name="Ветвь"))
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def rastr_template(net: Network, path: str | Path) -> Path:
    """CSV-шаблон для ввода результатов RastrWin3 по элементам сети.

    Заполните столбцы I (А), P (МВт), Q (Мвар), U (кВ) так же, как
    в element_table(): для ветвей — значения в начале ветви.
    """
    path = Path(path)
    pd.DataFrame({"element": _element_names(net), "I": np.nan, "P": np.nan, "Q": np.nan,
                  "U": np.nan}).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def read_rastr(path: str | Path) -> pd.DataFrame:
    """Чтение заполненного шаблона rastr_template()."""
    return pd.read_csv(path, encoding="utf-8-sig").set_index("element")


def uur_equations(net: Network, digits: int = 4) -> str:
    """Система уравнений установившегося режима в форме баланса мощностей
    (п. 4 задания 1) с численными значениями G_ij, B_ij, Pзад, Qзад.

        P_i = U_i · Σ_j U_j·(G_ij·cos δ_ij + B_ij·sin δ_ij)
        Q_i = U_i · Σ_j U_j·(G_ij·sin δ_ij − B_ij·cos δ_ij)

    Для pq-узлов записываются уравнения по P и Q, для pv — только по P.
    Базисно-балансирующий узел в систему не входит: его U и δ заданы.
    """
    Y = net.Y
    node_numbers = net.nodes["ny"].to_numpy()
    text = []
    slack = net.slack_idx[0]
    ny_slack = node_numbers[slack]
    text.append(f"Базисно-балансирующий узел {ny_slack}: U{ny_slack} = {abs(net.U_start[slack]):g} кВ, "
                f"δ{ny_slack} = {np.rad2deg(np.angle(net.U_start[slack])):g}°")
    for i in net.pv_idx:
        text.append(f"Генераторный узел {node_numbers[i]}: U{node_numbers[i]} = {net.U_set[i]:g} кВ (задано)")
    text.append("")
    S_specified = net.S_specified(net.U_nom)

    def equation_terms(i: int, quantity: str) -> str:
        terms = []
        for j in np.flatnonzero(Y[i]):
            G, B = round(Y[i, j].real, digits), round(Y[i, j].imag, digits)
            ny_i, ny_j = node_numbers[i], node_numbers[j]
            if i == j:
                coefficient = f"{G:g}" if quantity == "P" else f"{-B:g}"
                terms.append(f"{coefficient}·U{ny_i}")
            elif quantity == "P":
                terms.append(f"U{ny_j}·({G:g}·cos δ{ny_i}{ny_j} + {B:g}·sin δ{ny_i}{ny_j})")
            else:
                terms.append(f"U{ny_j}·({G:g}·sin δ{ny_i}{ny_j} − {B:g}·cos δ{ny_i}{ny_j})")
        return " + ".join(terms)

    for i in sorted(np.concatenate([net.pv_idx, net.pq_idx])):
        ny_i = node_numbers[i]
        text.append(f"P{ny_i}: U{ny_i}·[{equation_terms(i, 'P')}] = {S_specified[i].real:.3f}")
        if i in net.pq_idx:
            text.append(f"Q{ny_i}: U{ny_i}·[{equation_terms(i, 'Q')}] = {S_specified[i].imag:.3f}")
    text.append("")
    text.append("δij = δi − δj; G, B — См; U — кВ; правые части — Pг − Pн, Qг − Qн при Uном, "
                "МВт/Мвар (с СХН нагрузка зависит от U).")
    return "\n".join(text)


def rastr_results(net: Network) -> pd.DataFrame | None:
    """Результаты RastrWin3 из выгрузки (если в CSV были столбцы V узлов и
    P_нач, Q_нач, I ветвей) в формате element_table: I, P, Q, U.

    Возвращает None, если результатов в файлах нет — тогда их вносят вручную
    в шаблон rastr_template().
    """
    nodes, branches = net.nodes, net.branches
    if "u_rastr" not in nodes or nodes["u_rastr"].isna().all():
        return None
    U_rastr = nodes["u_rastr"].to_numpy(dtype=float)
    has_flows = {"p_ip_rastr", "q_ip_rastr"} <= set(branches.columns)
    current_column = next((c for c in ("i_ip_rastr", "i_max_rastr") if c in branches), None)
    lines, transformers = [], []
    for branch in branches.itertuples():
        row = {"I": getattr(branch, current_column) if current_column else np.nan,
               "P": branch.p_ip_rastr if has_flows else np.nan,
               "Q": branch.q_ip_rastr if has_flows else np.nan,
               "U": U_rastr[branch.i_start]}
        (transformers if is_transformer(branch) else lines).append(row)
    S_load = net.load_power(U_rastr)
    loads = [{"I": _current_A(S_load[i], U_rastr[i]), "P": S_load[i].real,
              "Q": S_load[i].imag, "U": U_rastr[i]}
             for i, node in enumerate(nodes.itertuples()) if node.pn or node.qn]
    table = pd.DataFrame(lines + loads + transformers,
                         index=pd.Index(_element_names(net), name="element"))
    table.attrs["current"] = "max" if current_column == "i_max_rastr" else "start"
    return table


def slack_check(result: PowerFlowResult) -> pd.DataFrame:
    """Мощность базисно-балансирующего узла: расчёт и RastrWin3 (из файла узлов)."""
    net = result.network
    rows = []
    for i in net.slack_idx:
        node = net.nodes.iloc[i]
        S_slack = result.S_gen[i]
        rows.append({"Узел": int(node["ny"]), "P расчёт, МВт": S_slack.real,
                     "Q расчёт, Мвар": S_slack.imag,
                     "P RastrWin, МВт": node.get("pg_rastr", np.nan),
                     "Q RastrWin, Мвар": node.get("qg_rastr", np.nan)})
    table = pd.DataFrame(rows).set_index("Узел")
    table["ΔP, МВт"] = table["P расчёт, МВт"] - table["P RastrWin, МВт"]
    table["ΔQ, Мвар"] = table["Q расчёт, Мвар"] - table["Q RastrWin, Мвар"]
    return table
