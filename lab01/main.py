"""Лабораторная работа 1. Расчёт установившегося режима методом узловых напряжений.

Пример: кольцевая сеть 110 кВ (узлы 1–2–3) и подстанция 110/10 кВ (узел 4).
Замените данные на свой вариант (или загрузите их из Excel, см. ниже)
и сравните результаты с расчётом в RastrWin3.

Запуск:  uv run python lab01/main.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # сохранять графики в файл без открытия окна
import matplotlib.pyplot as plt
import pandas as pd

import powerflow as pf

HERE = Path(__file__).parent

# --- Исходные данные ---------------------------------------------------------
# Узлы: tip = slack (балансирующий) / pq (нагрузочный) / pv (генераторный)
nodes = pd.DataFrame([
    # ny  tip      unom   pn    qn    vzd
    (1, "slack", 110, 0.0, 0.0, 115.0),
    (2, "pq",    110, 25.0, 12.0, None),
    (3, "pq",    110, 30.0, 15.0, None),
    (4, "pq",     10, 10.0,  5.0, None),
], columns=["ny", "tip", "unom", "pn", "qn", "vzd"])

# Линии АС-120/19: r0 = 0.249 Ом/км, x0 = 0.427 Ом/км, b0 = 2.66 мкСм/км.
# Трансформатор ТДН-16000/110: R = 4.38 Ом, X = 86.7 Ом (приведены к 115 кВ),
# g = ΔPх/U² ≈ 1.36 мкСм, b = −ΔQх/U² ≈ −8.47 мкСм, kт = 11/115.
r0, x0, b0 = 0.249, 0.427, 2.66
branches = pd.DataFrame([
    # ip iq  r         x         g     b         ktr
    (1, 2, r0 * 40, x0 * 40, 0.0, b0 * 40, 0),
    (2, 3, r0 * 30, x0 * 30, 0.0, b0 * 30, 0),
    (1, 3, r0 * 50, x0 * 50, 0.0, b0 * 50, 0),
    (3, 4, 4.38,    86.7,    1.36, -8.47,  11 / 115),
], columns=["ip", "iq", "r", "x", "g", "b", "ktr"])

# Альтернатива — загрузка из Excel (листы "nodes" и "branches"):
# nodes = pd.read_excel(HERE / "data.xlsx", sheet_name="nodes")
# branches = pd.read_excel(HERE / "data.xlsx", sheet_name="branches")

# --- Расчёт ------------------------------------------------------------------
net = pf.build_network(nodes, branches)

pd.set_option("display.precision", 4)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)
print("Матрица узловых проводимостей Y, См:")
print(pd.DataFrame(net.Y, index=net.nodes.index, columns=net.nodes.index).round(5))
print()

results = [method(net) for method in pf.METHODS.values()]
for res in results:
    print(res)
print()

best = pf.newton(net)
print("Напряжения и мощности узлов:")
print(best.node_table())
print("\nПотоки мощности по ветвям:")
print(best.branch_table())
print(f"\nСуммарные потери: {best.S.sum().real:.3f} МВт, {best.S.sum().imag:.3f} Мвар")

# --- График сходимости -------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
for res in results:
    ax.semilogy(range(1, len(res.history) + 1), res.history, marker="o", ms=3,
                label=f"{res.method} ({res.iterations} ит.)")
ax.set_xscale("log")  # градиентный метод делает тысячи итераций
ax.set_xlabel("Номер итерации")
ax.set_ylabel("Невязка (кВ или МВА)")
ax.set_title("Сходимость итерационных методов")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "convergence.png", dpi=150)
print(f"\nГрафик сходимости: {HERE / 'convergence.png'}")
