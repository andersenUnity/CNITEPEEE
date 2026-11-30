"""Расчёт установившегося режима: этапы, три метода и сравнение с RastrWin3."""

from pathlib import Path

import pandas as pd

import powerflow as pf
from data.rastr_scheme import (BASE_NODE, DELTA_BASE, GENERATORS, LINES, LOADS,
                               LOAD_CHARACTERISTICS, RASTR_REFERENCE, SHUNTS,
                               TRANSFORMERS, U_BASE, U_NOM)
from powerflow import tables

pd.set_option("display.float_format", lambda v: f"{v:.4f}")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)


def step(n: int, total: int, text: str) -> None:
    print(f"\n[{n}/{total}] {text}")


def run_calculation(results_dir: Path) -> None:
    """Провести расчёт и записать таблицы в переданную папку."""
    results_dir.mkdir(exist_ok=True)

    data = {
        "U_NOM": U_NOM, "BASE_NODE": BASE_NODE, "U_BASE": U_BASE, "DELTA_BASE": DELTA_BASE,
        "GENERATORS": GENERATORS, "LOADS": LOADS, "LOAD_CHARACTERISTICS": LOAD_CHARACTERISTICS,
        "SHUNTS": SHUNTS, "LINES": LINES, "TRANSFORMERS": TRANSFORMERS,
        "RASTR_REFERENCE": RASTR_REFERENCE,
    }

    step(1, 4, "Исходные данные")
    print(f"Узлов: {len(U_NOM)}, ветвей: {len(LINES) + len(TRANSFORMERS)} "
          f"(линий {len(LINES)}, трансформаторов {len(TRANSFORMERS)}), ε={pf.EPS} МВА")
    print(f"Базисный узел: {BASE_NODE} ({U_BASE} кВ, {DELTA_BASE}°), "
          f"PV: {list(GENERATORS)}, PQ-нагрузки: {list(LOADS)}")

    step(2, 4, "Формирование модели")
    network = pf.assemble_network(data)
    S_nom = network["S"](network["U_nom"])
    pv_nodes = [network["nodes"][i] for i in network["pv"]]
    pq_nodes = [network["nodes"][i] for i in network["pq"]]
    print(f"Матрица Y: {network['Y'].shape[0]}x{network['Y'].shape[1]}, "
          f"ненулевых: {(network['Y'] != 0).sum()}")
    print(f"S при Uном: {len(S_nom)} узлов, U0: плоский старт")
    print(f"Уравнений УУР: {len(pv_nodes) + 2 * len(pq_nodes)} "
          f"(ΔP: {len(pv_nodes) + len(pq_nodes)}, ΔQ: {len(pq_nodes)})")
    (results_dir / "uur.txt").write_text(tables.equations_text(network), encoding="utf-8")
    print(f"Система УУР записана: {results_dir / 'uur.txt'}")

    step(3, 4, "Решение УУР тремя методами")
    results = {}
    for key in pf.iterations.SOLVERS:
        result = pf.solve(data, key, tol=pf.EPS)
        results[result["method"]] = result
        status = "сошёлся" if result["converged"] else "НЕ сошёлся"
        print(f"{result['method']}: {status} за {result['iterations']} ит., "
              f"max|f|={result['error_trace'][-1]:.2e}")

    step(4, 4, "Результаты и сравнение с RastrWin3")
    branch = tables.branch_table(results)
    nodes = tables.node_table(results)
    print("\nВетви")
    print(branch)
    print("\nУзлы")
    print(nodes)

    sheets = {"Ветви": branch, "Узлы": nodes}
    if data["RASTR_REFERENCE"]:
        deviations = {
            "Отклонения — ветви": tables.branch_deviation_table(results),
            "Отклонения — ветви, %": tables.branch_deviation_table(results, relative=True),
            "Отклонения — узлы": tables.node_deviation_table(results),
            "Отклонения — узлы, %": tables.node_deviation_table(results, relative=True),
        }
        for name, table in deviations.items():
            sheets[name] = table
            print(f"\n{name}")
            print(table)

    out = results_dir / "results.xlsx"
    try:
        with pd.ExcelWriter(out) as writer:
            for name, table in sheets.items():
                if table is None:
                    continue
                sheet = name[:31]
                table.to_excel(writer, sheet_name=sheet)
                # Строка под именем индекса не нужна — данных нет, только пусто.
                writer.sheets[sheet].delete_rows(table.columns.nlevels + 1)
        print(f"\nExcel: {out}")
    except PermissionError:
        print(f"\nExcel не записан (файл занят): {out}")
