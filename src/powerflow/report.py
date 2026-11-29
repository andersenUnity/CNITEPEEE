"""Таблицы для отчёта: баланс мощностей и сравнение методов с RastrWin3.

Таблица 1 методички — «Сравнительные результаты расчётов УУР различными
методами»: для каждого элемента сети (линии, нагрузки, трансформаторы)
ток I_ij, А; мощность S_ij, МВА; напряжение U_i, кВ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .network import Network, is_transformer
from .solvers import PowerFlowResult

SQRT3 = np.sqrt(3)


def power_balance(res: PowerFlowResult) -> pd.DataFrame:
    """Проверка расчёта по балансу мощностей (п. 7 задания 1).

    Генерация = Нагрузка + Потери в ветвях + Мощность шунтов узлов.
    Небаланс должен быть близок к нулю (порядка точности расчёта).
    """
    net = res.network
    Vm = np.abs(res.U)
    Sg, Sl = res.S_gen, res.S_load
    flows = res.branch_flows()
    dS_lines = sum((f["Sij"] + f["Sji"] for f in flows if not is_transformer(f["branch"])), 0j)
    dS_tr = sum((f["Sij"] + f["Sji"] for f in flows if is_transformer(f["branch"])), 0j)
    ysh = (net.nodes["gsh"].to_numpy() + 1j * net.nodes["bsh"].to_numpy()) * 1e-6
    S_sh = (Vm ** 2 * np.conj(ysh)).sum()
    S_slack = Sg[net.slack].sum()
    imbalance = Sg.sum() - Sl.sum() - dS_lines - dS_tr - S_sh
    rows = {
        "Генерация всего": Sg.sum(),
        "  в т.ч. базисно-балансирующий узел": S_slack,
        "Нагрузка (с учётом СХН)": Sl.sum(),
        "Потери в линиях": dS_lines,
        "Потери в трансформаторах": dS_tr,
        "Шунты узлов (потребление; БСК — отрицательное Q)": S_sh,
        "Небаланс": imbalance,
    }
    return pd.DataFrame({"P, МВт": {k: v.real for k, v in rows.items()},
                         "Q, Мвар": {k: v.imag for k, v in rows.items()}})


def _element_names(net: Network) -> tuple[list[str], list[str], list[str]]:
    lines, trs, loads = [], [], []
    for br in net.branches.itertuples():
        default = ("Тр-р" if is_transformer(br) else "Линия") + f" {br.ip}-{br.iq}"
        (trs if is_transformer(br) else lines).append(br.name or default)
    for nd in net.nodes.itertuples():
        if nd.pn or nd.qn:
            loads.append(f"Нагрузка {nd.ny}" + (f" ({nd.name})" if nd.name else ""))
    return lines, loads, trs


def element_table(res: PowerFlowResult) -> pd.DataFrame:
    """Значения I_ij, S_ij, U_i по элементам сети для одного расчёта.

    Линия, трансформатор: ток и мощность в начале ветви, напряжение узла начала.
    Нагрузка: ток и мощность нагрузки (с учётом СХН), напряжение узла.
    """
    net = res.network
    Vm = np.abs(res.U)
    lines, trs = [], []
    for f in res.branch_flows():
        br = f["branch"]
        row = {"I, А": abs(f["Ii"]) / SQRT3 * 1e3, "P, МВт": f["Sij"].real,
               "Q, Мвар": f["Sij"].imag, "U, кВ": Vm[br.i]}
        (trs if is_transformer(br) else lines).append(row)
    loads = []
    Sl = res.S_load
    for i, nd in enumerate(net.nodes.itertuples()):
        if nd.pn or nd.qn:
            loads.append({"I, А": abs(Sl[i]) / (SQRT3 * Vm[i]) * 1e3, "P, МВт": Sl[i].real,
                          "Q, Мвар": Sl[i].imag, "U, кВ": Vm[i]})
    names = sum(_element_names(net), [])
    return pd.DataFrame(lines + loads + trs, index=pd.Index(names, name="Элемент сети"))


def comparison_table(results: dict[str, PowerFlowResult],
                     rastr: pd.DataFrame | None = None) -> pd.DataFrame:
    """Таблица 1: результаты нескольких методов (и RastrWin3) рядом.

    results — {подпись: результат}, например {"Метод Ньютона": res, ...}.
    rastr   — результаты RastrWin3 в формате rastr_template()
              (индекс — элемент сети; столбцы I, P, Q, U).
    """
    parts = {}
    for label, res in results.items():
        t = element_table(res)
        parts[label] = pd.DataFrame({
            "I_ij, А": t["I, А"],
            "S_ij, МВА": [f"{p:.2f}{q:+.2f}j" for p, q in zip(t["P, МВт"], t["Q, Мвар"])],
            "U_i, кВ": t["U, кВ"],
        }, index=t.index)
    if rastr is not None:
        r = rastr.reindex(next(iter(parts.values())).index)
        parts["RastrWin"] = pd.DataFrame({
            "I_ij, А": r["I"],
            "S_ij, МВА": [f"{p:.2f}{q:+.2f}j" if pd.notna(p) else "" for p, q in zip(r["P"], r["Q"])],
            "U_i, кВ": r["U"],
        }, index=r.index)
    return pd.concat(parts, axis=1)


def deviation_table(res: PowerFlowResult, rastr: pd.DataFrame) -> pd.DataFrame:
    """Отклонения расчёта от RastrWin3, % (п. 8 задания 1)."""
    t = element_table(res)
    r = rastr.reindex(t.index)
    out = pd.DataFrame(index=t.index)
    for col, rc in (("I, А", "I"), ("P, МВт", "P"), ("Q, Мвар", "Q"), ("U, кВ", "U")):
        base = r[rc].astype(float)
        out[f"Δ{col.split(',')[0]}, %"] = (t[col] - base) / base.abs().where(base != 0) * 100
    return out


def rastr_template(net: Network, path: str | Path) -> Path:
    """CSV-шаблон для ввода результатов RastrWin3 по элементам сети.

    Заполните столбцы I (А), P (МВт), Q (Мвар), U (кВ) так же, как
    в element_table(): для ветвей — значения в начале ветви.
    """
    path = Path(path)
    names = sum(_element_names(net), [])
    pd.DataFrame({"element": names, "I": np.nan, "P": np.nan, "Q": np.nan, "U": np.nan}
                 ).to_csv(path, index=False, encoding="utf-8-sig")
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
    ny = net.nodes["ny"].to_numpy()
    lines = []
    b = net.slack[0]
    lines.append(f"Базисно-балансирующий узел {ny[b]}: U{ny[b]} = {abs(net.U0[b]):g} кВ, "
                 f"δ{ny[b]} = {np.rad2deg(np.angle(net.U0[b])):g}°")
    for i in net.pv:
        lines.append(f"Генераторный узел {ny[i]}: U{ny[i]} = {net.vzd[i]:g} кВ (задано)")
    lines.append("")
    S0 = net.S_spec(net.unom)

    def terms(i: int, kind: str) -> str:
        out = []
        for j in np.flatnonzero(Y[i]):
            G, B = round(Y[i, j].real, digits), round(Y[i, j].imag, digits)
            d = f"δ{ny[i]}{ny[j]}" if i != j else None
            if d is None:
                coef = f"{G:g}" if kind == "P" else f"{-B:g}"
                out.append(f"{coef}·U{ny[i]}")
            elif kind == "P":
                out.append(f"U{ny[j]}·({G:g}·cos {d} + {B:g}·sin {d})")
            else:
                out.append(f"U{ny[j]}·({G:g}·sin {d} − {B:g}·cos {d})")
        return " + ".join(out)

    for i in sorted(np.concatenate([net.pv, net.pq])):
        lines.append(f"P{ny[i]}: U{ny[i]}·[{terms(i, 'P')}] = {S0[i].real:.3f}")
        if i in net.pq:
            lines.append(f"Q{ny[i]}: U{ny[i]}·[{terms(i, 'Q')}] = {S0[i].imag:.3f}")
    lines.append("")
    lines.append("δij = δi − δj; G, B — См; U — кВ; правые части — Pг − Pн, Qг − Qн при Uном, "
                 "МВт/Мвар (с СХН нагрузка зависит от U).")
    return "\n".join(lines)


def rastr_results(net: Network) -> pd.DataFrame | None:
    """Результаты RastrWin3 из выгрузки (если в CSV были столбцы V узлов и
    P_нач, Q_нач, I ветвей) в формате element_table: I, P, Q, U.

    Возвращает None, если результатов в файлах нет — тогда их вносят вручную
    в шаблон rastr_template().
    """
    nd, br = net.nodes, net.branches
    if "u_rastr" not in nd or nd["u_rastr"].isna().all():
        return None
    U = nd["u_rastr"].to_numpy(dtype=float)
    has_flows = {"p_ip_rastr", "q_ip_rastr"} <= set(br.columns)
    i_col = next((c for c in ("i_ip_rastr", "i_max_rastr") if c in br), None)
    lines, trs = [], []
    for row in br.itertuples():
        rec = {"I": getattr(row, i_col) if i_col else np.nan,
               "P": row.p_ip_rastr if has_flows else np.nan,
               "Q": row.q_ip_rastr if has_flows else np.nan,
               "U": U[row.i]}
        (trs if is_transformer(row) else lines).append(rec)
    Sl = net.load(U)
    loads = [{"I": abs(Sl[i]) / (SQRT3 * U[i]) * 1e3, "P": Sl[i].real, "Q": Sl[i].imag, "U": U[i]}
             for i, nd_row in enumerate(nd.itertuples()) if nd_row.pn or nd_row.qn]
    names = sum(_element_names(net), [])
    return pd.DataFrame(lines + loads + trs, index=pd.Index(names, name="element"))


def slack_check(res: PowerFlowResult) -> pd.DataFrame:
    """Мощность базисно-балансирующего узла: расчёт и RastrWin3 (из файла узлов)."""
    net = res.network
    rows = []
    for i in net.slack:
        nd = net.nodes.iloc[i]
        S = res.S_gen[i]
        rows.append({"Узел": int(nd["ny"]), "P расчёт, МВт": S.real, "Q расчёт, Мвар": S.imag,
                     "P RastrWin, МВт": nd.get("pg_rastr", np.nan),
                     "Q RastrWin, Мвар": nd.get("qg_rastr", np.nan)})
    df = pd.DataFrame(rows).set_index("Узел")
    df["ΔP, МВт"] = df["P расчёт, МВт"] - df["P RastrWin, МВт"]
    df["ΔQ, Мвар"] = df["Q расчёт, Мвар"] - df["Q RastrWin, Мвар"]
    return df
