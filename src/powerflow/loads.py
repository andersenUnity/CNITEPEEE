"""Статические характеристики нагрузки (СХН).

Нагрузка узла зависит от напряжения по полиному второй степени:

    P(U) = Pн · (a0 + a1·u + a2·u²)
    Q(U) = Qн · (b0 + b1·u + b2·u²),      u = U / Uном

При u = 1 нагрузка равна номинальной: a0 + a1 + a2 = 1, b0 + b1 + b2 = 1.

Номер СХН задаётся в столбце `nsx` таблицы узлов (как в RastrWin3):
    0 — постоянная мощность (P, Q не зависят от U);
    1 — типовая СХН для узлов 110 кВ и выше;
    2 — типовая СХН для узлов 35 кВ.

Коэффициенты типовых СХН 1 и 2 — общепринятые значения (они же встроены
в RastrWin3). Сверьте их с лекциями. Свои характеристики добавляйте
в словарь LOAD_CHARACTERISTICS под новым номером.

В RastrWin3 при глубоком снижении напряжения нагрузка дополнительно
переводится в шунт — здесь это не моделируется.
"""

from __future__ import annotations

import numpy as np

LOAD_CHARACTERISTICS: dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    # номер СХН: ((a0, a1, a2) для P, (b0, b1, b2) для Q)
    0: ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    1: ((0.83, -0.30, 0.47), (3.7, -7.0, 4.3)),
    2: ((0.83, -0.30, 0.47), (4.9, -10.1, 6.2)),
}


def coefficients(characteristic_numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Коэффициенты СХН узлов: две матрицы (число узлов × 3) — для P и для Q."""
    try:
        coef_P = [LOAD_CHARACTERISTICS[int(number)][0] for number in characteristic_numbers]
        coef_Q = [LOAD_CHARACTERISTICS[int(number)][1] for number in characteristic_numbers]
    except KeyError as error:
        raise ValueError(f"Неизвестный номер СХН {error}. Добавьте его в "
                         "powerflow.loads.LOAD_CHARACTERISTICS") from None
    return (np.array(coef_P, dtype=float).reshape(-1, 3),
            np.array(coef_Q, dtype=float).reshape(-1, 3))


def characteristic(coef: np.ndarray, U_rel: np.ndarray) -> np.ndarray:
    """Значение СХН в долях от номинальной нагрузки: c0 + c1·u + c2·u²."""
    return coef[:, 0] + coef[:, 1] * U_rel + coef[:, 2] * U_rel ** 2


def characteristic_derivative(coef: np.ndarray, U_rel: np.ndarray) -> np.ndarray:
    """Производная СХН по относительному напряжению u: c1 + 2·c2·u."""
    return coef[:, 1] + 2 * coef[:, 2] * U_rel
