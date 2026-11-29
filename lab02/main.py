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
OUT = HERE / "results"
RASTR = HERE / "rastrwin_limits.csv"
OUT.mkdir(exist_ok=True)
pd.set_option("display.precision", 2)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# --- п. 1. Контролируемые сечения (должны быть полными) ---------------------
# Связи задаются парами (ip, iq) в направлении, в котором считается переток.
SECTIONS = [
    pf.Section("P_КС1", [(1, 3), (2, 3)]),   # Л-2, Л-3: питание района ПС-3 / 110 кВ
    pf.Section("P_КС2", [(4, 6), (5, 6)]),   # Л-5, Л-6: питание ПС-6
]

# --- п. 2. Векторы изменения режима (не менее трёх) --------------------------
# Приращения на единицу параметра утяжеления t, МВт; небаланс покрывает БУ.
TRAJECTORIES = [
    pf.Trajectory("ВИР-1", dpn={6: 1}, description="рост нагрузки ПС-6"),
    pf.Trajectory("ВИР-2", dpn={4: 1}, description="рост нагрузки ПС-4"),
    pf.Trajectory("ВИР-3", dpg={5: 1}, dpn={2: 1},
                  description="рост выдачи ЭС-5 в сеть 220 кВ (нагрузка ПС-2)"),
    pf.Trajectory("ВИР-4", dpg={5: 1}, dpn={6: 1},
                  description="рост выдачи ЭС-5 на ПС-6"),
    pf.Trajectory("ВИР-5", dpg={7: 1}, dpn={4: 1, 6: 1},
                  description="рост Г-7 и нагрузки района 110 кВ"),
]

# Параметры утяжеления
METHOD = "newton"     # метод расчёта режима на каждом шаге
STEP = 10.0           # начальный шаг по t, МВт
MIN_STEP = 0.05       # точность определения предела, МВт

# --- п. 3. Координаты области устойчивости -----------------------------------
X, Y = SECTIONS[0].name, SECTIONS[1].name

# Генераторы — с АРВ (pv-узлы, держат V_зд в пределах Q_min…Q_max):
# при утяжелении их реактивная мощность должна меняться.
net = pf.load_scheme(generation="regulated")

print("Контролируемые сечения:")
for s in SECTIONS:
    print("  " + s.describe(net))
    if s.split(net) is None:
        raise SystemExit(f"{s.name} — сечение не полное, исправьте состав связей")
print("\nВекторы изменения режима:")
for t in TRAJECTORIES:
    print("  " + t.describe())

# --- пп. 5–6. Утяжеление и граница области -----------------------------------
results = []
print(f"\nУтяжеление ({METHOD}, шаг {STEP} → {MIN_STEP} МВт):")
for traj in TRAJECTORIES:
    r = pf.weigh(net, traj, SECTIONS, method=METHOD, step=STEP, min_step=MIN_STEP)
    results.append(r)
    lim = r.limit
    print(f"  {traj.name}: t_пред = {lim['t']:.2f} МВт, {X} = {lim[X]:.1f}, "
          f"{Y} = {lim[Y]:.1f} МВт, Umin = {lim['Umin, о.е.']:.3f} о.е. (узел "
          f"{int(lim['Узел Umin'])}), на пределе по Q: {r.limit_result.q_limited or 'нет'}")

boundary = pf.region_boundary(results, X, Y)
base = results[0].points.iloc[0]
print(f"\nИсходный режим: {X} = {base[X]:.1f} МВт, {Y} = {base[Y]:.1f} МВт")
print("Граница области устойчивости (предельные точки):")
print(boundary)

# --- п. 7. Сравнение с RastrWin3 ---------------------------------------------
rastr = None
if RASTR.exists():
    rastr = pd.read_csv(RASTR, encoding="utf-8-sig").dropna()
    if rastr.empty:
        rastr = None
else:
    pd.DataFrame({"ВИР": [t.name for t in TRAJECTORIES], X: None, Y: None}
                 ).to_csv(RASTR, index=False, encoding="utf-8-sig")
if rastr is None:
    print(f"\nПредельные точки RastrWin3 не заполнены — внесите их в {RASTR}")
else:
    cmp = boundary.merge(rastr, on="ВИР", suffixes=(" Python", " Rastr"))
    for c in (X, Y):
        cmp[f"Δ{c}, %"] = (cmp[f"{c} Python"] - cmp[f"{c} Rastr"]) / cmp[f"{c} Rastr"].abs() * 100
    print("\nСравнение с RastrWin3:")
    print(cmp)

plot_region(results, X, Y, rastr, OUT / "region.png")
sheets = {"Граница": boundary}
sheets |= {r.trajectory.name: r.points for r in results}
path = pf.save_excel(OUT / "results.xlsx", sheets)
print(f"\nРисунок: {OUT / 'region.png'}\nТаблицы: {path}")
