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
    # nsx: ((a0, a1, a2) для P, (b0, b1, b2) для Q)
    0: ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    1: ((0.83, -0.30, 0.47), (3.7, -7.0, 4.3)),
    2: ((0.83, -0.30, 0.47), (4.9, -10.1, 6.2)),
}


def coefficients(nsx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Матрицы коэффициентов (n×3) для P и Q по номерам СХН узлов."""
    try:
        a = np.array([LOAD_CHARACTERISTICS[int(k)][0] for k in nsx], dtype=float)
        b = np.array([LOAD_CHARACTERISTICS[int(k)][1] for k in nsx], dtype=float)
    except KeyError as e:
        raise ValueError(f"Неизвестный номер СХН {e}. Добавьте его в "
                         "powerflow.loads.LOAD_CHARACTERISTICS") from None
    return a.reshape(-1, 3), b.reshape(-1, 3)


def factor(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Множитель СХН: c0 + c1·u + c2·u²."""
    return c[:, 0] + c[:, 1] * u + c[:, 2] * u ** 2


def factor_derivative(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Производная множителя СХН по u: c1 + 2·c2·u."""
    return c[:, 1] + 2 * c[:, 2] * u
