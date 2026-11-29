"""Задание 2. Расчёт предельных режимов электроэнергетической системы.

Схема — общая (data/scheme), та же, что в задании 1.

Запуск:  uv run python lab02/main.py

Результаты — в lab02/results/:
    region.png      — траектории утяжеления и граница области устойчивости;
    results.xlsx    — точки траекторий, предельные режимы.
Предельные точки из RastrWin3 (п. 4) внесите в lab02/rastrwin_limits.csv —
шаблон создаётся при первом запуске.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

import powerflow as pf
from powerflow.plotting import plot_region

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
RASTR_LIMITS_FILE = HERE / "rastrwin_limits.csv"
RESULTS_DIR.mkdir(exist_ok=True)
pd.set_option("display.precision", 2)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# --- п. 1. Контролируемые сечения (должны быть полными) ---------------------
# Связи задаются парами (ip, iq) в направлении, в котором считается переток.
SECTIONS = [
    pf.Section("P_КС1", [(6, 3), (6, 8)]),   # 6-3, 6-8: выдача Г-7 (узлы 6, 7)
    pf.Section("P_КС2", [(3, 4)]),           # 3-4: питание района нагрузки 4–5
]

# --- п. 2. Векторы изменения режима (не менее трёх) --------------------------
# Приращения на единицу параметра утяжеления t, МВт; небаланс покрывает БУ.
# dP_gen — приращения генерации, dP_load — приращения нагрузки {номер узла: МВт}.
TRAJECTORIES = [
    pf.Trajectory("ВИР-1", dP_load={5: 1}, description="рост нагрузки узла 5"),
    pf.Trajectory("ВИР-2", dP_gen={7: 1}, dP_load={5: 1},
                  description="рост Г-7 и нагрузки узла 5"),
    pf.Trajectory("ВИР-3", dP_gen={7: 1}, dP_load={3: 0.5, 5: 0.5},
                  description="рост Г-7, нагрузки узлов 3 и 5 поровну"),
    pf.Trajectory("ВИР-4", dP_gen={7: 1}, dP_load={3: 1},
                  description="рост Г-7 и нагрузки узла 3"),
]

# Параметры утяжеления
METHOD = "newton"     # метод расчёта режима на каждом шаге
STEP = 10.0           # начальный шаг по t, МВт
MIN_STEP = 0.05       # точность определения предела, МВт

# --- п. 3. Координаты области устойчивости -----------------------------------
X_AXIS, Y_AXIS = SECTIONS[0].name, SECTIONS[1].name

# Генераторы — с АРВ (pv-узлы, держат V_зд в пределах Q_min…Q_max):
# при утяжелении их реактивная мощность должна меняться.
net = pf.load_scheme(generation="regulated")

print("Контролируемые сечения:")
for section in SECTIONS:
    print("  " + section.describe(net))
    if section.split(net) is None:
        raise SystemExit(f"{section.name} — сечение не полное, исправьте состав связей")
print("\nВекторы изменения режима:")
for trajectory in TRAJECTORIES:
    print("  " + trajectory.describe())

# --- пп. 5–6. Утяжеление и граница области -----------------------------------
weighting_results = []
print(f"\nУтяжеление ({METHOD}, шаг {STEP} → {MIN_STEP} МВт):")
for trajectory in TRAJECTORIES:
    weighting = pf.weigh(net, trajectory, SECTIONS, method=METHOD, step=STEP, min_step=MIN_STEP)
    weighting_results.append(weighting)
    limit = weighting.limit
    q_limited = weighting.limit_result.q_limited_nodes or "нет"
    print(f"  {trajectory.name}: t_пред = {limit['t']:.2f} МВт, {X_AXIS} = {limit[X_AXIS]:.1f}, "
          f"{Y_AXIS} = {limit[Y_AXIS]:.1f} МВт, Umin = {limit['Umin, о.е.']:.3f} о.е. (узел "
          f"{int(limit['Узел Umin'])}), на пределе по Q: {q_limited}")

boundary = pf.region_boundary(weighting_results, X_AXIS, Y_AXIS)
base_point = weighting_results[0].points.iloc[0]
print(f"\nИсходный режим: {X_AXIS} = {base_point[X_AXIS]:.1f} МВт, "
      f"{Y_AXIS} = {base_point[Y_AXIS]:.1f} МВт")
print("Граница области устойчивости (предельные точки):")
print(boundary)

# --- п. 7. Сравнение с RastrWin3 ---------------------------------------------
rastr_limits = None
if RASTR_LIMITS_FILE.exists():
    rastr_limits = pd.read_csv(RASTR_LIMITS_FILE, encoding="utf-8-sig").dropna()
    if rastr_limits.empty:
        rastr_limits = None
else:
    pd.DataFrame({"ВИР": [trajectory.name for trajectory in TRAJECTORIES],
                  X_AXIS: None, Y_AXIS: None}
                 ).to_csv(RASTR_LIMITS_FILE, index=False, encoding="utf-8-sig")
if rastr_limits is None:
    print(f"\nПредельные точки RastrWin3 не заполнены — внесите их в {RASTR_LIMITS_FILE}")
else:
    comparison = boundary.merge(rastr_limits, on="ВИР", suffixes=(" Python", " Rastr"))
    for axis in (X_AXIS, Y_AXIS):
        python_value, rastr_value = comparison[f"{axis} Python"], comparison[f"{axis} Rastr"]
        comparison[f"Δ{axis}, %"] = (python_value - rastr_value) / rastr_value.abs() * 100
    print("\nСравнение с RastrWin3:")
    print(comparison)

plot_region(weighting_results, X_AXIS, Y_AXIS, rastr_limits, RESULTS_DIR / "region.png")
excel_sheets = {"Граница": boundary}
excel_sheets |= {weighting.trajectory.name: weighting.points for weighting in weighting_results}
excel_file = pf.save_excel(RESULTS_DIR / "results.xlsx", excel_sheets)
print(f"\nРисунок: {RESULTS_DIR / 'region.png'}\nТаблицы: {excel_file}")
