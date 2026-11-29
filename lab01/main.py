"""Задание 1. Схема замещения ЭЭС и уравнения её УР.
Итерационные методы решения систем нелинейных узловых уравнений (СНАУ).

Схема — три CSV из RastrWin3 в общей папке data/scheme (узлы, ветви,
нагрузки); её же использует задание 2. Генерация — фактическая, полученная
в RastrWin3 (иначе расчёты не сойдутся).

Запуск:  uv run python lab01/main.py

Результаты — в lab01/results/:
    results.xlsx      — все таблицы (Y, режим, ветви, баланс, таблица 1);
    uur.txt           — система уравнений УР в численном виде (п. 4);
    convergence.png   — сходимость методов.
Результаты RastrWin3 (п. 8) берутся из выгрузки (столбцы V узлов, P_нач,
Q_нач, I ветвей), а если их там нет — из lab01/rastrwin.csv (шаблон
создаётся при первом запуске).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графики — в файл, без окна
import numpy as np
import pandas as pd

import powerflow as pf
from powerflow import report
from powerflow.plotting import plot_convergence

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
RASTR_MANUAL_FILE = HERE / "rastrwin.csv"

# Методы для таблицы 1 (не менее трёх, один из них — метод Ньютона)
TABLE_METHODS = {
    "Метод Ньютона": "newton",
    "Градиентный метод": "gradient",
    "Метод Левенберга–Марквардта": "levenberg_marquardt",
}
TOL = 0.001  # точность ε: max|f_i| < ε, МВА (f — вектор невязок)

pd.set_option("display.float_format", lambda value: f"{value:.4f}")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
RESULTS_DIR.mkdir(exist_ok=True)


def print_header(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


# --- пп. 1–2. Схема замещения и её параметры -------------------------------
net = pf.load_scheme(generation="actual")   # генерация — фактическая из RastrWin3
node_table, branch_table = net.source_tables()
print_header("Пп. 1–2. Параметры схемы замещения")
print(node_table[["ny", "name", "tip", "unom", "pn", "qn", "nsx", "pg", "vzd", "qmin", "qmax", "bsh"]]
      .to_string(index=False))
print()
print(branch_table.to_string(index=False))

# --- п. 4. Система уравнений УР (метод узловых напряжений) ------------------
print_header("П. 4. Матрица узловых проводимостей Y, См")
Y_table = pd.DataFrame(net.Y, index=net.nodes["ny"], columns=net.nodes["ny"])
print(Y_table.round(5))
equations_file = RESULTS_DIR / "uur.txt"
equations_file.write_text(report.uur_equations(net), encoding="utf-8")
print(f"\nСистема УУР (в численном виде) — {equations_file}")

# --- п. 5. Решение УУР разными методами ------------------------------------
print_header("П. 5. Решение УУР итерационными методами")
results_by_method = {name: pf.solve(net, name, tol=TOL) for name in pf.METHODS}
for result in results_by_method.values():
    print(result)
plot_convergence(list(results_by_method.values()), RESULTS_DIR / "convergence.png")

newton_result = results_by_method["newton"]
for result in results_by_method.values():
    if result.converged:
        max_difference = np.abs(result.U - newton_result.U).max()
        print(f"  {result.method:32s} max|U − U_Ньютон| = {max_difference:.2e} кВ")

# --- п. 6. Токи и перетоки, мощность балансирующего узла --------------------
print_header("П. 6. Режим (метод Ньютона): узлы")
print(newton_result.node_table())
print_header("П. 6. Перетоки мощности и токи в ветвях")
print(newton_result.branch_table())
print("\nМощность базисно-балансирующего узла:")
slack_table = report.slack_check(newton_result)
print(slack_table)

# --- п. 7. Баланс мощностей -------------------------------------------------
print_header("П. 7. Проверка по балансу мощностей")
balance_table = report.power_balance(newton_result)
print(balance_table)

# --- пп. 8–9. Сравнение с RastrWin3, таблица 1 ------------------------------
print_header("Пп. 8–9. Таблица 1 — сравнение методов и RastrWin3")
rastr = report.rastr_results(net)        # из выгрузки RastrWin3, если есть
if rastr is not None:
    print("Результаты RastrWin3 взяты из файлов data/scheme")
elif RASTR_MANUAL_FILE.exists():
    rastr = report.read_rastr(RASTR_MANUAL_FILE)
    if rastr.isna().all().all():
        rastr = None
if rastr is None:
    if not RASTR_MANUAL_FILE.exists():
        report.rastr_template(net, RASTR_MANUAL_FILE)
    print(f"Результаты RastrWin3 не заполнены — внесите их в {RASTR_MANUAL_FILE}")
table_results = {label: results_by_method[method] for label, method in TABLE_METHODS.items()}
if rastr is not None and rastr.attrs.get("current") == "max":
    print("I_ij — наибольший из токов по концам ветви (как «I max» в RastrWin3)")
table1 = report.comparison_table(table_results, rastr)
print(table1)
excel_sheets = {
    "Узлы": newton_result.node_table(), "Ветви": newton_result.branch_table(),
    "Баланс": balance_table, "БУ": slack_table, "Таблица 1": table1,
    "Матрица Y (G)": Y_table.apply(np.real), "Матрица Y (B)": Y_table.apply(np.imag),
    "Итерации": pd.DataFrame({result.method: pd.Series(result.residuals)
                              for result in results_by_method.values()}),
}
if rastr is not None:
    print_header("Пп. 8–9. Разности «расчёт − RastrWin3» по элементам сети")
    deviations = report.deviation_table(table_results, rastr)
    deviations_percent = report.deviation_table(table_results, rastr, relative=True)
    print(deviations)
    print("\nТо же, % от значения RastrWin3:")
    print(deviations_percent)
    print_header("Точность: наибольшие отклонения от RastrWin3")
    accuracy = report.accuracy_summary(table_results, rastr)
    print(accuracy)
    excel_sheets |= {"Разности с Rastr": deviations, "Разности с Rastr, %": deviations_percent,
                     "Точность": accuracy}

node_comparison = report.node_comparison(table_results)
if node_comparison is not None:
    print_header("Напряжения узлов: расчёт и RastrWin3")
    print(node_comparison)
    excel_sheets["Узлы vs Rastr"] = node_comparison

flow_comparison = report.flow_comparison(newton_result)
if flow_comparison is not None:
    print_header("Перетоки мощности и токи (метод Ньютона): расчёт и RastrWin3")
    print(flow_comparison)
    excel_sheets["Перетоки vs Rastr"] = flow_comparison

excel_file = pf.save_excel(RESULTS_DIR / "results.xlsx", excel_sheets)
print(f"\nВсе таблицы: {excel_file}\nГрафик сходимости: {RESULTS_DIR / 'convergence.png'}")
