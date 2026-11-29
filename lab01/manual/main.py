"""Задание 1, вариант 2: все матрицы формируются вручную.

Без CSV, таблиц и классов схемы: исходные данные — переменные в этом файле,
матрица проводимостей Y, вектор задающих мощностей S и вектор начального
приближения U0 собираются по шагам, затем режим считается тремя методами
функциями расчётного ядра powerflow.core (они работают только с массивами).

Схема — та же, что в data/scheme (8 узлов, 8 ветвей): узел 8 — базисно-
балансирующий, генераторы в узлах 1 и 7 (PV), нагрузки в узлах 2, 3, 5,
БСК в узле 5. Параметры — из выгрузки RastrWin3; при изменении схемы
поменяйте их в разделе 1.

Знаки проводимостей — аналитические: ёмкостная (линии, БСК) с плюсом,
индуктивная (намагничивание трансформаторов) с минусом.

Запуск:  uv run python lab01/manual/main.py
"""

import numpy as np

from powerflow import core

np.set_printoptions(precision=4, suppress=True, linewidth=160)
MICRO = 1e-6       # мкСм → См
SQRT3 = np.sqrt(3)
TOL = 0.001        # точность ε: max|f_i| < ε, МВА


def header(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


# =============================================================================
# 1. Исходные данные
# =============================================================================

N = 8                       # число узлов; узел k → строка/столбец k − 1 в матрицах


def idx(node: int) -> int:
    """Индекс узла в матрицах (номера узлов 1…8 → индексы 0…7)."""
    return node - 1


U_NOM = {1: 10, 2: 110, 3: 110, 4: 110, 5: 10, 6: 110, 7: 10, 8: 110}   # Uном, кВ

# Базисно-балансирующий узел: заданы модуль и угол напряжения
BASE_NODE = 8
U_BASE = 115.0              # кВ
DELTA_BASE = 0.0            # град

# Генераторы (PV-узлы, АРВ): заданы P и модуль U; Q — из расчёта
GENERATORS = {
    # узел: (Pг, МВт, Uзад, кВ, Qmin, Мвар, Qmax, Мвар)
    1: (80.0, 10.5, -25.0, 65.0),
    7: (60.0, 10.5, -30.0, 70.0),
}

# Нагрузки (PQ-узлы): P и Q при Uном и номер СХН
LOADS = {
    # узел: (Pн, МВт, Qн, Мвар, номер СХН)
    2: (40.0, 19.0, 1),
    3: (50.0, 24.0, 1),
    5: (45.0, 20.0, 2),
}

# Статические характеристики нагрузки: P = Pн·(a0 + a1·u + a2·u²), u = U/Uном
LOAD_CHARACTERISTICS = {
    # номер: ((a0, a1, a2) для P, (b0, b1, b2) для Q)
    1: ((0.83, -0.30, 0.47), (3.7, -7.0, 4.3)),
    2: ((0.83, -0.30, 0.47), (4.9, -10.1, 6.2)),
}

# Шунты в узлах (БСК): проводимость, мкСм (ёмкостная — с плюсом)
SHUNTS = {5: 272109.0}

# Линии: П-схема замещения
LINES = [
    # (начало, конец, R, Ом, X, Ом, B, мкСм)
    (2, 3, 6.36, 10.325, 109.9),
    (3, 4, 3.975, 10.325, 68.7),
    (3, 6, 4.77, 12.39, 0.0),
    (6, 8, 5.57, 14.455, 96.1),
    (3, 8, 5.088, 13.216, 87.9),
]

# Трансформаторы: Г-схема, R и X приведены к стороне ВН (узел начала),
# проводимость намагничивания G + jB — в узле начала, Кт = Uнн / Uвн.
# Кт может быть комплексным (фазоповоротный трансформатор), например
# 0.0868 * np.exp(1j * np.deg2rad(5)) — сдвиг фазы на 5°.
TRANSFORMERS = [
    # (начало ВН, конец НН, R, Ом, X, Ом, G, мкСм, B, мкСм, Кт)
    (2, 1, 0.37, 12.3, 8.2, -47.0, 0.0868),
    (4, 5, 0.87, 22.0, 4.5, -28.6, 0.091),
    (6, 7, 0.37, 12.3, 8.2, -47.0, 0.0868),
]

# Результаты RastrWin3 — для сравнения (из выгрузки)
RASTR_U = {1: 10.5, 2: 117.1427, 3: 114.225, 4: 112.8586, 5: 10.3358,
           6: 117.5289, 7: 10.5, 8: 115.0}                                 # кВ
RASTR_DELTA = {1: 4.18, 2: 0.25, 3: -1.15, 4: -3.33, 5: -7.89,
               6: 0.76, 7: 3.68, 8: 0.0}                                   # град
RASTR_S_BASE = 2.177 - 15.1428j                                            # МВА
RASTR_Q_GEN = {1: 37.9136, 7: 33.5219}                                     # Мвар


# =============================================================================
# 2. Матрица узловых проводимостей Y
# =============================================================================
header("2. Формирование матрицы узловых проводимостей Y, См")

Y = np.zeros((N, N), dtype=complex)

print("Линии (П-схема):  Yii += y + jB/2,  Yjj += y + jB/2,  Yij = Yji −= y,  y = 1/(R + jX)")
for start, end, R, X, B in LINES:
    i, j = idx(start), idx(end)
    y = 1 / complex(R, X)                 # продольная проводимость
    y_half_shunt = 1j * B * MICRO / 2     # половина ёмкостной проводимости
    Y[i, i] += y + y_half_shunt
    Y[j, j] += y + y_half_shunt
    Y[i, j] -= y
    Y[j, i] -= y
    print(f"  {start}-{end}: y = {y:.5f}, jB/2 = {y_half_shunt:.6f}")

print("\nТрансформаторы:  Yii += y + (G + jB),  Yjj += y/|Кт|²,  Yij −= y/Кт,  Yji −= y/conj(Кт)")
for start, end, R, X, G, B, kt in TRANSFORMERS:
    i, j = idx(start), idx(end)
    y = 1 / complex(R, X)                         # продольная, приведена к ВН
    y_magnetizing = complex(G, B) * MICRO         # намагничивание (в узле ВН)
    Y[i, i] += y + y_magnetizing
    Y[j, j] += y / abs(kt) ** 2        # сначала модуль Кт, потом квадрат
    Y[i, j] -= y / kt
    Y[j, i] -= y / np.conj(kt)         # при вещественном Кт — то же, что Y[i, j]
    print(f"  {start}-{end}: y = {y:.5f}, G + jB = {y_magnetizing:.7f}, Кт = {kt}, "
          f"y/Кт = {y / kt:.4f}, y/|Кт|² = {y / abs(kt) ** 2:.4f}")

print("\nШунты узлов (БСК):  Yii += jB")
for node, B in SHUNTS.items():
    Y[idx(node), idx(node)] += 1j * B * MICRO
    print(f"  узел {node}: jB = {1j * B * MICRO:.6f}")

print("\nG = Re Y:")
print(Y.real)
print("B = Im Y:")
print(Y.imag)


# =============================================================================
# 3. Вектор задающих мощностей S = (Pг − Pн) + j(Qг − Qн)
# =============================================================================
header("3. Вектор задающих мощностей S, МВА")

U_nom = np.array([U_NOM[node] for node in range(1, N + 1)], dtype=float)
S_gen = np.zeros(N, dtype=complex)        # генерация (для PV-узлов — только P)
S_load_nom = np.zeros(N, dtype=complex)   # нагрузка при Uном
coef_P = np.tile([1.0, 0.0, 0.0], (N, 1))   # СХН по умолчанию — P, Q = const
coef_Q = np.tile([1.0, 0.0, 0.0], (N, 1))

for node, (P, U_set, Q_min, Q_max) in GENERATORS.items():
    S_gen[idx(node)] = P
for node, (P, Q, characteristic) in LOADS.items():
    S_load_nom[idx(node)] = complex(P, Q)
    coef_P[idx(node)], coef_Q[idx(node)] = LOAD_CHARACTERISTICS[characteristic]


def S_specified(U_abs: np.ndarray) -> np.ndarray:
    """Задающие мощности с учётом СХН: S = Sг − Sн(U)."""
    u = U_abs / U_nom
    P_load = S_load_nom.real * (coef_P[:, 0] + coef_P[:, 1] * u + coef_P[:, 2] * u ** 2)
    Q_load = S_load_nom.imag * (coef_Q[:, 0] + coef_Q[:, 1] * u + coef_Q[:, 2] * u ** 2)
    return S_gen - (P_load + 1j * Q_load)


def dS_specified_dU(U_abs: np.ndarray) -> np.ndarray:
    """Производная задающей мощности по |U| (нужна матрице Якоби из-за СХН)."""
    u = U_abs / U_nom
    dP = S_load_nom.real * (coef_P[:, 1] + 2 * coef_P[:, 2] * u)
    dQ = S_load_nom.imag * (coef_Q[:, 1] + 2 * coef_Q[:, 2] * u)
    return -(dP + 1j * dQ) / U_nom


S_at_nominal = S_specified(U_nom)
for node in range(1, N + 1):
    print(f"  S{node} = {S_at_nominal[idx(node)]:.3f}")
print("(при U = Uном; с СХН нагрузка пересчитывается по напряжению на каждой итерации;"
      " у базисного узла S не задаётся)")


# =============================================================================
# 4. Вектор начального приближения напряжений U0 («плоский старт»)
# =============================================================================
header("4. Вектор начального приближения U0, кВ")

U0 = U_nom.astype(complex)                                   # нагрузочные: Uном, δ = 0
U0[idx(BASE_NODE)] = U_BASE * np.exp(1j * np.deg2rad(DELTA_BASE))   # базисный: заданы U и δ
for node, (P, U_set, Q_min, Q_max) in GENERATORS.items():
    U0[idx(node)] = U_set                                    # генераторные: заданный модуль
for node in range(1, N + 1):
    print(f"  U{node}(0) = {U0[idx(node)]:.3f}")

pv = [idx(node) for node in GENERATORS]                                     # генераторные
pq = [idx(node) for node in range(1, N + 1)
      if node != BASE_NODE and node not in GENERATORS]                      # нагрузочные
print(f"\nГенераторные (PV) узлы: {[n + 1 for n in pv]}; нагрузочные (PQ): {[n + 1 for n in pq]}")
print(f"Неизвестные: углы δ узлов {[n + 1 for n in pv + pq]}, модули U узлов {[n + 1 for n in pq]}")
print(f"Уравнений: {len(pv) + len(pq)} по P + {len(pq)} по Q = {len(pv) + 2 * len(pq)}")


# =============================================================================
# 5. Расчёт режима тремя методами
# =============================================================================
header(f"5. Расчёт режима (ε = {TOL} МВА)")

METHOD_NAMES = {"newton": "Метод Ньютона", "gradient": "Градиентный метод",
                "levenberg_marquardt": "Метод Левенберга–Марквардта"}
results = {}
for key, method in core.METHODS.items():
    options = {"U_nom": U_nom} if key == "gradient" else {}
    U, converged, iterations, history = method(Y, S_specified, U0, pv, pq, tol=TOL,
                                               dS_dU=dS_specified_dU, **options)
    results[key] = U
    status = "сошёлся" if converged else "НЕ сошёлся"
    print(f"{METHOD_NAMES[key]}: {status} за {iterations} итераций, max|f| = {history[-1]:.2e}")

print(f"\n{'Узел':>4} | {'RastrWin':^17} | " + " | ".join(f"{name[:17]:^17}" for name in METHOD_NAMES.values()))
print(f"{'':>4} | {'U, кВ':>8} {'δ, °':>8} | " + " | ".join(f"{'U, кВ':>8} {'δ, °':>8}" for _ in METHOD_NAMES))
for node in range(1, N + 1):
    cells = [f"{abs(U[idx(node)]):8.4f} {np.rad2deg(np.angle(U[idx(node)])):8.4f}"
             for U in results.values()]
    print(f"{node:>4} | {RASTR_U[node]:8.4f} {RASTR_DELTA[node]:8.4f} | " + " | ".join(cells))


# =============================================================================
# 6. Результаты метода Ньютона: мощности узлов, перетоки, токи, баланс
# =============================================================================
header("6. Метод Ньютона: мощности, перетоки, токи, баланс")

U = results["newton"]
S_nodes = core.node_powers(Y, U)          # мощность, втекающая в сеть из узла
S_load = S_gen - S_specified(np.abs(U))   # нагрузка при расчётных напряжениях (СХН)

S_base = S_nodes[idx(BASE_NODE)] + S_load[idx(BASE_NODE)]
print(f"Мощность базисного узла {BASE_NODE}: {S_base:.4f} МВА   (RastrWin: {RASTR_S_BASE})")
for node, (P, U_set, Q_min, Q_max) in GENERATORS.items():
    Q_gen = (S_nodes[idx(node)] + S_load[idx(node)]).imag
    limit = "в пределах" if Q_min <= Q_gen <= Q_max else "ВНЕ пределов"
    print(f"Генератор {node}: Q = {Q_gen:.4f} Мвар ({limit} {Q_min}…{Q_max}), RastrWin: {RASTR_Q_GEN[node]}")


def flow(i, j, I_start, I_end):
    """Мощности по концам ветви по токам, втекающим в неё из узлов i и j."""
    S_start = U[i] * np.conj(I_start)
    S_end = U[j] * np.conj(I_end)
    return S_start, S_end


print(f"\n{'Ветвь':>7} | {'Pнач':>9} {'Qнач':>9} | {'Pкон':>9} {'Qкон':>9} | {'dP':>7} {'dQ':>8} | {'Iнач, А':>8} {'Iкон, А':>8}")
losses_total = 0j
branches = ([(s, e, 1 / complex(R, X), 1j * B * MICRO, None) for s, e, R, X, B in LINES]
            + [(s, e, 1 / complex(R, X), complex(G, B) * MICRO, kt)
               for s, e, R, X, G, B, kt in TRANSFORMERS])
for start, end, y, y_shunt, kt in branches:
    i, j = idx(start), idx(end)
    if kt is None:     # линия: П-схема
        I_start = y * (U[i] - U[j]) + y_shunt / 2 * U[i]
        I_end = y * (U[j] - U[i]) + y_shunt / 2 * U[j]
    else:              # трансформатор
        I_start = (y + y_shunt) * U[i] - y / kt * U[j]
        I_end = y / abs(kt) ** 2 * U[j] - y / np.conj(kt) * U[i]
    S_start, S_end = flow(i, j, I_start, I_end)
    losses = S_start + S_end
    losses_total += losses
    print(f"{start:>3}-{end:<3} | {S_start.real:9.3f} {S_start.imag:9.3f} | {-S_end.real:9.3f} {-S_end.imag:9.3f} | "
          f"{losses.real:7.3f} {losses.imag:8.3f} | {abs(I_start) / SQRT3 * 1e3:8.2f} {abs(I_end) / SQRT3 * 1e3:8.2f}")

S_shunts = sum(abs(U[idx(node)]) ** 2 * np.conj(1j * B * MICRO) for node, B in SHUNTS.items())
generation = S_nodes.sum() + S_load.sum()
imbalance = generation - S_load.sum() - losses_total - S_shunts
print(f"\nБаланс: генерация {generation:.3f} = нагрузка {S_load.sum():.3f} + потери {losses_total:.3f}"
      f" + шунты {S_shunts:.3f};  небаланс {imbalance:.2e} МВА")

max_dU = max(abs(abs(U[idx(node)]) - RASTR_U[node]) for node in range(1, N + 1))
print(f"Наибольшее расхождение напряжений с RastrWin3: {max_dU:.4f} кВ")
