"""Задание 2. Расчёт предельных режимов электроэнергетической системы.

Исходные данные — input/scheme.py (общие с заданием 1). Генераторы — с АРВ:
держат заданное напряжение в пределах Qmin…Qmax.

Запуск:  uv run python lab02/main.py

Результаты — в lab02/results/:
    region.png      — траектории утяжеления и граница области устойчивости;
    results.xlsx    — точки траекторий, предельные режимы.
Предельные точки из RastrWin3 (п. 4) внесите в RASTR_LIMITS ниже.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

import powerflow as pf
from input.scheme import (
    BASE_NODE,
    DELTA_BASE,
    GENERATORS,
    LINES,
    LOAD_CHARACTERISTICS,
    LOADS,
    RASTR,
    SHUNTS,
    TRANSFORMERS,
    U_BASE,
    U_NOM,
)
from powerflow import weighting
from powerflow.plotting import plot_region

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)
pd.set_option("display.precision", 2)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# --- п. 1. Контролируемые сечения (должны быть полными) ---------------------
# Связи задаются парами (ip, iq) в направлении, в котором считается переток.
SECTIONS = [
    {"name": "P_КС1", "links": [(6, 3), (6, 8)]},   # выдача Г-7 (узлы 6, 7)
    {"name": "P_КС2", "links": [(3, 4)]},           # питание района нагрузки 4–5
]

# --- п. 2. Векторы изменения режима (не менее трёх) --------------------------
# Приращения на единицу параметра утяжеления t, МВт; небаланс покрывает БУ.
# dP_gen — генерация (только генераторные узлы), dP_load — нагрузка.
TRAJECTORIES = [
    {"name": "ВИР-1", "dP_load": {5: 1}, "description": "рост нагрузки узла 5"},
    {"name": "ВИР-2", "dP_gen": {7: 1}, "dP_load": {5: 1},
     "description": "рост Г-7 и нагрузки узла 5"},
    {"name": "ВИР-3", "dP_gen": {7: 1}, "dP_load": {3: 0.5, 5: 0.5},
     "description": "рост Г-7, нагрузки узлов 3 и 5 поровну"},
    {"name": "ВИР-4", "dP_gen": {7: 1}, "dP_load": {3: 1},
     "description": "рост Г-7 и нагрузки узла 3"},
]

# Параметры утяжеления
METHOD = "newton"     # метод расчёта режима на каждом шаге
STEP = 10.0           # начальный шаг по t, МВт
MIN_STEP = 0.05       # точность определения предела, МВт

# --- п. 3. Координаты области устойчивости -----------------------------------
X_AXIS, Y_AXIS = SECTIONS[0]["name"], SECTIONS[1]["name"]

# --- п. 4. Предельные точки из RastrWin3 (заполните после утяжеления в RastrWin3)
RASTR_LIMITS = {
    # "ВИР-1": (P_КС1, P_КС2),
}

# Исходные данные (input/scheme.py) — одним словарем для расчёта
data = {
    "U_NOM": U_NOM, "BASE_NODE": BASE_NODE, "U_BASE": U_BASE, "DELTA_BASE": DELTA_BASE,
    "GENERATORS": GENERATORS, "LOADS": LOADS, "LOAD_CHARACTERISTICS": LOAD_CHARACTERISTICS,
    "SHUNTS": SHUNTS, "LINES": LINES, "TRANSFORMERS": TRANSFORMERS, "RASTR": RASTR,
}
model = pf.build_model(data)

print("Контролируемые сечения:")
for section in SECTIONS:
    print("  " + weighting.describe_section(model, section))
    if weighting.section_split(model, section) is None:
        raise SystemExit(f"{section['name']} — сечение не полное, исправьте состав связей")
print("\nВекторы изменения режима:")
for trajectory in TRAJECTORIES:
    print("  " + weighting.describe_trajectory(trajectory))

# --- пп. 5–6. Утяжеление и граница области -----------------------------------
weightings = []
print(f"\nУтяжеление ({METHOD}, шаг {STEP} → {MIN_STEP} МВт):")
for trajectory in TRAJECTORIES:
    result = weighting.weigh(data, trajectory, SECTIONS, method=METHOD, step=STEP,
                             min_step=MIN_STEP)
    weightings.append(result)
    limit = result["limit"]
    q_limited = result["limit_result"]["q_limited"] or "нет"
    print(f"  {trajectory['name']}: t_пред = {limit['t']:.2f} МВт, {X_AXIS} = {limit[X_AXIS]:.1f}, "
          f"{Y_AXIS} = {limit[Y_AXIS]:.1f} МВт, Umin = {limit['Umin, о.е.']:.3f} о.е. (узел "
          f"{int(limit['Узел Umin'])}), на пределе по Q: {q_limited}")

boundary = weighting.region_boundary(weightings, X_AXIS, Y_AXIS)
base_point = weightings[0]["points"].iloc[0]
print(f"\nИсходный режим: {X_AXIS} = {base_point[X_AXIS]:.1f} МВт, "
      f"{Y_AXIS} = {base_point[Y_AXIS]:.1f} МВт")
print("Граница области устойчивости (предельные точки):")
print(boundary)

# --- п. 7. Сравнение с RastrWin3 ---------------------------------------------
rastr_limits = None
if RASTR_LIMITS:
    rastr_limits = pd.DataFrame([{"ВИР": name, X_AXIS: x, Y_AXIS: y}
                                 for name, (x, y) in RASTR_LIMITS.items()])
    comparison = boundary.merge(rastr_limits, on="ВИР", suffixes=(" Python", " Rastr"))
    for axis in (X_AXIS, Y_AXIS):
        python_value, rastr_value = comparison[f"{axis} Python"], comparison[f"{axis} Rastr"]
        comparison[f"Δ{axis}, %"] = (python_value - rastr_value) / rastr_value.abs() * 100
    print("\nСравнение с RastrWin3:")
    print(comparison)
else:
    print("\nПредельные точки RastrWin3 не заданы — внесите их в RASTR_LIMITS")

plot_region(weightings, X_AXIS, Y_AXIS, rastr_limits, RESULTS_DIR / "region.png")
excel_file = RESULTS_DIR / "results.xlsx"
with pd.ExcelWriter(excel_file) as writer:
    boundary.to_excel(writer, sheet_name="Граница")
    for result in weightings:
        result["points"].to_excel(writer, sheet_name=result["trajectory"]["name"][:31])
print(f"\nРисунок: {RESULTS_DIR / 'region.png'}\nТаблицы: {excel_file}")
