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
OUT = HERE / "results"
RASTR = HERE / "rastrwin.csv"

# Методы для таблицы 1 (не менее трёх, один из них — метод Ньютона)
TABLE_METHODS = {
    "Метод Ньютона": "newton",
    "Градиентный метод": "gradient",
    "Метод Левенберга–Марквардта": "levenberg_marquardt",
}
TOL = 0.001  # точность ε: max|f_i| < ε, МВА (f — вектор невязок)

pd.set_option("display.float_format", lambda v: f"{v:.4f}")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
OUT.mkdir(exist_ok=True)


def section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


# --- пп. 1–2. Схема замещения и её параметры -------------------------------
net = pf.load_scheme(generation="actual")   # генерация — фактическая из RastrWin3
nodes, branches = net.source_tables()
section("Пп. 1–2. Параметры схемы замещения")
print(nodes[["ny", "name", "tip", "unom", "pn", "qn", "nsx", "pg", "vzd", "qmin", "qmax", "bsh"]]
      .to_string(index=False))
print()
print(branches.to_string(index=False))

# --- п. 4. Система уравнений УР (метод узловых напряжений) ------------------
section("П. 4. Матрица узловых проводимостей Y, См")
Y = pd.DataFrame(net.Y, index=net.nodes["ny"], columns=net.nodes["ny"])
print(Y.round(5))
uur = report.uur_equations(net)
(OUT / "uur.txt").write_text(uur, encoding="utf-8")
print(f"\nСистема УУР (в численном виде) — {OUT / 'uur.txt'}")

# --- п. 5. Решение УУР разными методами ------------------------------------
section("П. 5. Решение УУР итерационными методами")
all_results = {name: pf.solve(net, name, tol=TOL) for name in pf.METHODS}
for res in all_results.values():
    print(res)
plot_convergence(list(all_results.values()), OUT / "convergence.png")

ref = all_results["newton"]
for name, res in all_results.items():
    if res.converged:
        print(f"  {res.method:32s} max|U − U_Ньютон| = {np.abs(res.U - ref.U).max():.2e} кВ")

# --- п. 6. Токи и перетоки, мощность балансирующего узла --------------------
section("П. 6. Режим (метод Ньютона): узлы")
print(ref.node_table())
section("П. 6. Перетоки мощности и токи в ветвях")
print(ref.branch_table())
print("\nМощность базисно-балансирующего узла:")
slack = report.slack_check(ref)
print(slack)

# --- п. 7. Баланс мощностей -------------------------------------------------
section("П. 7. Проверка по балансу мощностей")
balance = report.power_balance(ref)
print(balance)

# --- пп. 8–9. Сравнение с RastrWin3, таблица 1 ------------------------------
section("Пп. 8–9. Таблица 1 — сравнение методов и RastrWin3")
rastr = report.rastr_results(net)        # из выгрузки RastrWin3, если есть
if rastr is not None:
    print("Результаты RastrWin3 взяты из файлов data/scheme")
elif RASTR.exists():
    rastr = report.read_rastr(RASTR)
    if rastr.isna().all().all():
        rastr = None
if rastr is None:
    if not RASTR.exists():
        report.rastr_template(net, RASTR)
    print(f"Результаты RastrWin3 не заполнены — внесите их в {RASTR}")
chosen = {label: all_results[m] for label, m in TABLE_METHODS.items()}
if rastr is not None and rastr.attrs.get("current") == "max":
    print("I_ij — наибольший из токов по концам ветви (как «I max» в RastrWin3)")
table1 = report.comparison_table(chosen, rastr)
print(table1)
sheets = {
    "Узлы": ref.node_table(), "Ветви": ref.branch_table(), "Баланс": balance, "БУ": slack,
    "Таблица 1": table1, "Матрица Y (G)": Y.apply(np.real), "Матрица Y (B)": Y.apply(np.imag),
    "Итерации": pd.DataFrame({r.method: pd.Series(r.history) for r in all_results.values()}),
}
if rastr is not None:
    section("Пп. 8–9. Разности «расчёт − RastrWin3» по элементам сети")
    dev = report.deviation_table(chosen, rastr)
    dev_pct = report.deviation_table(chosen, rastr, relative=True)
    print(dev)
    print("\nТо же, % от значения RastrWin3:")
    print(dev_pct)
    section("Точность: наибольшие отклонения от RastrWin3")
    acc = report.accuracy_summary(chosen, rastr)
    print(acc)
    sheets |= {"Разности с Rastr": dev, "Разности с Rastr, %": dev_pct, "Точность": acc}

nodes_cmp = report.node_comparison(chosen)
if nodes_cmp is not None:
    section("Напряжения узлов: расчёт и RastrWin3")
    print(nodes_cmp)
    sheets["Узлы vs Rastr"] = nodes_cmp

flows_cmp = report.flow_comparison(ref)
if flows_cmp is not None:
    section("Перетоки мощности и токи (метод Ньютона): расчёт и RastrWin3")
    print(flows_cmp)
    sheets["Перетоки vs Rastr"] = flows_cmp

path = pf.save_excel(OUT / "results.xlsx", sheets)
print(f"\nВсе таблицы: {path}\nГрафик сходимости: {OUT / 'convergence.png'}")
