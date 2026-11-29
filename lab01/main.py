"""Задание 1. Схема замещения ЭЭС и уравнения её УР.
Итерационные методы решения систем нелинейных узловых уравнений (СНАУ).

Исходные данные — input/scheme.py (общие с заданием 2): элементы схемы —
объекты, каждый сам добавляет свой вклад в матрицу Y или вектор S.
Порядок расчёта: данные → матрица Y, вектор S, вектор U0 → решение УУР тремя
методами (Ньютона, градиентный, Левенберга–Марквардта) → мощности, перетоки,
токи, баланс → таблица 1 и сравнение с RastrWin3.

Запуск:  uv run python lab01/main.py

Результаты — в lab01/results/: results.xlsx (все таблицы), uur.txt (система УУР).
"""

from pathlib import Path

import numpy as np
import pandas as pd

import powerflow as pf
from powerflow import report

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
INPUT_FILE = HERE.parent / "input" / "scheme.py"
TOL = 0.001        # точность ε: max|f_i| < ε, МВА (f — вектор невязок)

pd.set_option("display.float_format", lambda value: f"{value:.4f}")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
RESULTS_DIR.mkdir(exist_ok=True)


def header(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


# --- 1. Исходные данные ------------------------------------------------------
scheme = pf.load_input(INPUT_FILE)
header(f"1. Исходные данные — элементы схемы ({INPUT_FILE.relative_to(HERE.parent)})")
print(f"Базисно-балансирующий узел {scheme.base}: U = {scheme.U_base} кВ, δ = {scheme.delta_base}°")
for group in (scheme.nodes, scheme.generators, scheme.loads, scheme.shunts,
              scheme.lines, scheme.transformers):
    for element in group:
        print(f"  {element}")

# --- 2. Матрица узловых проводимостей Y (п. 4) -------------------------------
header("2. Формирование Y и S: Y = 0, S = 0, затем каждый элемент добавляет свой вклад")
model = pf.build_model(scheme, verbose=True)
Y_table = pd.DataFrame(model["Y"], index=model["nodes"], columns=model["nodes"])
print("\nG = Re Y:")
print(Y_table.apply(np.real))
print("\nB = Im Y:")
print(Y_table.apply(np.imag))

# --- 3. Вектор задающих мощностей S ------------------------------------------
header("3. Вектор задающих мощностей S = (Pг − Pн) + j(Qг − Qн), МВА (при Uном)")
S_nominal = model["S"](model["U_nom"])
for node, S in zip(model["nodes"], S_nominal):
    print(f"  S{node} = {S:.3f}")
print("С СХН нагрузка пересчитывается по напряжению на каждой итерации; "
      "у базисного узла S не задаётся, у генераторных используется только P.")

# --- 4. Вектор начального приближения U0 и система уравнений -----------------
header("4. Вектор начального приближения U0, кВ («плоский старт»)")
for node, U in zip(model["nodes"], model["U0"]):
    print(f"  U{node}(0) = {U:.3f}")
pv_nodes = [model["nodes"][i] for i in model["pv"]]
pq_nodes = [model["nodes"][i] for i in model["pq"]]
print(f"\nГенераторные (PV) узлы: {pv_nodes}; нагрузочные (PQ): {pq_nodes}")
print(f"Неизвестные: углы δ узлов {pv_nodes + pq_nodes}, модули U узлов {pq_nodes}")
print(f"Уравнений: {len(pv_nodes) + len(pq_nodes)} по P + {len(pq_nodes)} по Q "
      f"= {len(pv_nodes) + 2 * len(pq_nodes)}")
equations_file = RESULTS_DIR / "uur.txt"
equations_file.write_text(report.equations_text(model), encoding="utf-8")
print(f"Система УУР в численном виде — {equations_file}")

# --- 5. Решение УУР тремя методами -------------------------------------------
header(f"5. Решение УУР (ε = {TOL} МВА)")
results = {}
for key in pf.core.METHODS:
    result = pf.solve(scheme, key, tol=TOL)
    results[result["method"]] = result
    status = "сошёлся" if result["converged"] else "НЕ сошёлся"
    limited = f"; на пределе по Q: {result['q_limited']}" if result["q_limited"] else ""
    print(f"{result['method']}: {status} за {result['iterations']} итераций, "
          f"max|f| = {result['history'][-1]:.2e}{limited}")
newton = results["Метод Ньютона"]

# --- 6. Режим: узлы, перетоки, токи, мощность БУ ------------------------------
header("6. Режим (метод Ньютона): узлы")
node_table = report.node_table(newton)
print(node_table)
header("6. Перетоки мощности и токи в ветвях")
branch_table = report.branch_table(newton)
print(branch_table)
header("6. Мощность базисного узла и реактивная мощность генераторов")
base_table = report.base_and_generators(newton)
print(base_table)

# --- 7. Баланс мощностей -----------------------------------------------------
header("7. Проверка по балансу мощностей")
balance = report.power_balance(newton)
print(balance)

# --- 8–9. Таблица 1 и сравнение с RastrWin3 ----------------------------------
header("9. Таблица 1 — сравнение методов и RastrWin3")
table1 = report.table1(results)
print(table1)
excel_sheets = {
    "Матрица Y (G)": Y_table.apply(np.real), "Матрица Y (B)": Y_table.apply(np.imag),
    "Узлы": node_table, "Ветви": branch_table, "БУ и генераторы": base_table,
    "Баланс": balance, "Таблица 1": table1,
    "Итерации": pd.DataFrame({label: pd.Series(r["history"]) for label, r in results.items()}),
}
if scheme.rastr:
    header("8. Разности «расчёт − RastrWin3» по элементам сети")
    deviations = report.deviations(results)
    deviations_percent = report.deviations(results, relative=True)
    print(deviations)
    print("\nТо же, % от значения RastrWin3:")
    print(deviations_percent)
    header("8. Точность: наибольшие отклонения от RastrWin3")
    accuracy = report.accuracy_summary(results)
    print(accuracy)
    header("8. Напряжения узлов: расчёт и RastrWin3")
    nodes_vs_rastr = report.node_comparison(results)
    print(nodes_vs_rastr)
    header("8. Перетоки и токи (метод Ньютона): расчёт и RastrWin3")
    flows_vs_rastr = report.flow_comparison(newton)
    print(flows_vs_rastr)
    excel_sheets |= {"Разности с Rastr": deviations, "Разности с Rastr, %": deviations_percent,
                     "Точность": accuracy, "Узлы vs Rastr": nodes_vs_rastr,
                     "Перетоки vs Rastr": flows_vs_rastr}

excel_file = RESULTS_DIR / "results.xlsx"
with pd.ExcelWriter(excel_file) as writer:
    for sheet_name, table in excel_sheets.items():
        table.to_excel(writer, sheet_name=sheet_name[:31])
print(f"\nВсе таблицы: {excel_file}")
