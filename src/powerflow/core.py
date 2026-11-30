"""Расчётное ядро: решение уравнений установившегося режима (УУР).

Модуль ничего не знает о схеме сети, таблицах и RastrWin3: на вход — только
массивы numpy, на выход — массивы и числа. Поэтому все матрицы можно
записать вручную и вызвать функции напрямую (см. README, раздел «Методы расчёта УР»).

Входные данные (n — число узлов, индексы узлов — с 0):

    Y   — матрица узловых проводимостей n×n (complex), См;
    S   — задающие мощности узлов S = (Pг − Pн) + j(Qг − Qн), МВА:
          массив длины n или функция S(U_abs) → массив (если нагрузка с СХН);
          для генераторных (pv) узлов используется только P;
    U0  — начальное приближение напряжений, n (complex), кВ;
          для базисного и генераторных узлов — заданные напряжения
          (у базисного — модуль и угол, у генераторного — модуль);
    pv  — индексы генераторных узлов (заданы P и U);
    pq  — индексы нагрузочных узлов (заданы P и Q);
          все остальные узлы — базисно-балансирующие (заданы U и δ);
    dS_dU — (необязательно) функция dS/d|U| (U_abs) → массив — для СХН;
    tol — точность ε: расчёт заканчивается, когда max|f_i| < ε, МВА.

Результат каждого метода — кортеж (U, converged, iterations, history):

    U          — комплексные напряжения узлов, кВ;
    converged  — сошёлся ли расчёт;
    iterations — число итераций;
    history    — max|f_i| на каждой итерации, МВА.

Обозначения (как в docs/methods.md):

    x = [δ_i (i ∈ pv, pq);  U_i (i ∈ pq)]                       — неизвестные
    f(x) = [P_i(x) − P_i зад (i ∈ pv, pq);  Q_i(x) − Q_i зад (i ∈ pq)] — невязки
    J = ∂f/∂x                                                     — матрица Якоби
    Φ(x) = ½·fᵀf                                                  — сумма квадратов невязок
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

EPS = 1e-3
"""Точность расчёта ε по умолчанию: max|f_i| < ε, МВА."""

DIVERGENCE_LIMIT = 1e10
"""Невязка, при которой процесс считается расходящимся, МВА."""

Array = np.ndarray
Specified = Array | Callable[[Array], Array]


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


def _as_function(S: Specified) -> Callable[[Array], Array]:
    """Задающие мощности как функция модулей напряжений (для СХН)."""
    if callable(S):
        return S
    S = np.asarray(S, dtype=complex)
    return lambda U_abs: S


def _indices(pv, pq) -> tuple[Array, Array, Array]:
    """Индексы: узлы с неизвестным углом (pv + pq) и с неизвестным модулем (pq)."""
    pv = np.asarray(pv, dtype=int)
    pq = np.asarray(pq, dtype=int)
    return pv, pq, np.concatenate([pv, pq])


def voltages(delta: Array, U_abs: Array) -> Array:
    """Комплексные напряжения из углов (рад) и модулей (кВ)."""
    return U_abs * np.exp(1j * delta)


def node_powers(Y: Array, U: Array) -> Array:
    """Мощности, втекающие в сеть из узлов: S_i = U_i · conj(Σ_j Y_ij·U_j), МВА."""
    return U * np.conj(Y @ U)


def mismatch(Y: Array, U: Array, S: Specified, pv, pq) -> Array:
    """Вектор невязок f = [ΔP (pv, pq); ΔQ (pq)], МВт / Мвар."""
    _, pq, angle_idx = _indices(pv, pq)
    return _mismatch(Y, U, np.abs(U), _as_function(S), angle_idx, pq)


def jacobian(Y: Array, U: Array, pv, pq,
             dS_dU: Callable[[Array], Array] | None = None) -> Array:
    """Матрица Якоби J = ∂f/∂x:

        | ∂P/∂δ  ∂P/∂U |     строки P — узлы pv, pq; строки Q — узлы pq;
        | ∂Q/∂δ  ∂Q/∂U |     столбцы δ — узлы pv, pq; столбцы U — узлы pq.

    dS_dU — производная задающей мощности по |U| (СХН); вычитается из диагонали ∂/∂U.
    """
    _, pq, angle_idx = _indices(pv, pq)
    return _jacobian(Y, U, np.abs(U), angle_idx, pq, dS_dU)


def _mismatch(Y, U, U_abs, S_function, angle_idx, pq) -> Array:
    S_mismatch = node_powers(Y, U) - S_function(U_abs)
    return np.concatenate([S_mismatch[angle_idx].real, S_mismatch[pq].imag])


def _jacobian(Y, U, U_abs, angle_idx, pq, dS_dU) -> Array:
    I = Y @ U                                   # токи узлов
    U_unit = U / np.abs(U)                      # единичные векторы напряжений
    dS_dUabs = np.diag(U) @ np.conj(Y * U_unit) + np.diag(np.conj(I) * U_unit)
    if dS_dU is not None:
        dS_dUabs -= np.diag(dS_dU(U_abs))
    dS_ddelta = 1j * np.diag(U) @ np.conj(np.diag(I) - Y * U)
    return np.block([
        [dS_ddelta[np.ix_(angle_idx, angle_idx)].real, dS_dUabs[np.ix_(angle_idx, pq)].real],
        [dS_ddelta[np.ix_(pq, angle_idx)].imag, dS_dUabs[np.ix_(pq, pq)].imag],
    ])


def _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq) -> Array:
    """Невязки f по углам и модулям напряжений (внутренняя, для методов)."""
    return _mismatch(Y, voltages(delta, U_abs), U_abs, S_function, angle_idx, pq)


def _jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq) -> Array:
    """Матрица Якоби по углам и модулям напряжений (внутренняя, для методов)."""
    return _jacobian(Y, voltages(delta, U_abs), U_abs, angle_idx, pq, dS_dU)


def _apply(delta: Array, U_abs: Array, dx: Array, angle_idx: Array, pq: Array) -> tuple[Array, Array]:
    """Новые (δ, |U|) = x + Δx: поправки углов (рад), затем модулей (кВ). Входные массивы не меняются."""
    n_angles = len(angle_idx)
    new_delta, new_U_abs = delta.copy(), U_abs.copy()
    new_delta[angle_idx] += dx[:n_angles]
    new_U_abs[pq] += dx[n_angles:]
    return new_delta, new_U_abs


def _max_residual(f: Array) -> float:
    return float(np.max(np.abs(f), initial=0.0))


def _start(U0: Array) -> tuple[Array, Array]:
    U0 = np.asarray(U0, dtype=complex)
    if U0.size == 0:
        raise ValueError("Пустая схема")
    return np.angle(U0), np.abs(U0)


# ---------------------------------------------------------------------------
# Методы
# ---------------------------------------------------------------------------


def newton(Y: Array, S: Specified, U0: Array, pv, pq, tol: float = EPS,
           max_iter: int = 50, dS_dU: Callable[[Array], Array] | None = None):
    """Метод Ньютона–Рафсона (полярные координаты).

        J(x_k) · Δx = −f(x_k),     x_{k+1} = x_k + Δx.

    Возвращает (U, converged, iterations, history).
    """
    S_function = _as_function(S)
    pv, pq, angle_idx = _indices(pv, pq)
    delta, U_abs = _start(U0)
    history = []
    f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq)
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return voltages(delta, U_abs), True, iteration, history
        if iteration == max_iter or not max_residual < DIVERGENCE_LIMIT:
            break
        try:
            dx = np.linalg.solve(_jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq), -f)
        except np.linalg.LinAlgError:          # вырожденная матрица Якоби
            break
        delta, U_abs = _apply(delta, U_abs, dx, angle_idx, pq)
        f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq)
    return voltages(delta, U_abs), False, iteration, history


def gradient(Y: Array, S: Specified, U0: Array, pv, pq, tol: float = EPS,
             max_iter: int = 20000, dS_dU: Callable[[Array], Array] | None = None,
             U_nom: Array | None = None):
    """Градиентный метод (наискорейший спуск по антиградиенту Φ = ½·fᵀf).

        g = Jᵀ·f,   h = (gᵀg) / ((J·g)ᵀ(J·g)),   x_{k+1} = x_k − h·g.

    Расчёт ведётся в относительных переменных (δ, U/Uном); U_nom — номинальные
    напряжения узлов (по умолчанию |U0|). Возвращает (U, converged, iterations, history).
    """
    S_function = _as_function(S)
    pv, pq, angle_idx = _indices(pv, pq)
    delta, U_abs = _start(U0)
    U_nom = np.abs(np.asarray(U0)) if U_nom is None else np.asarray(U_nom, dtype=float)
    D = np.concatenate([np.ones(len(angle_idx)), U_nom[pq]])   # масштабы неизвестных
    history = []
    f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq)
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return voltages(delta, U_abs), True, iteration, history
        if iteration == max_iter or not np.isfinite(max_residual):
            break
        Jz = _jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq) * D                   # якобиан по относительным переменным z = x/D
        grad = Jz.T @ f                  # градиент Φ: g = Jᵀ·f
        Jg = Jz @ grad                   # J·g
        if not Jg @ Jg > 0:
            break
        h = (grad @ grad) / (Jg @ Jg)    # оптимальная длина шага
        delta, U_abs = _apply(delta, U_abs, -h * grad * D, angle_idx, pq)   # шаг по антиградиенту
        f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq)
    return voltages(delta, U_abs), False, iteration, history


def levenberg_marquardt(Y: Array, S: Specified, U0: Array, pv, pq, tol: float = EPS,
                        max_iter: int = 100, dS_dU: Callable[[Array], Array] | None = None,
                        damping: float = 1e-3, damping_factor: float = 10.0):
    """Метод Левенберга–Марквардта.

        (JᵀJ + λ·diag(JᵀJ)) · Δx = −Jᵀf,      λ = damping.

    Удачный шаг (Φ уменьшилась): λ ← λ/ν; неудачный: откат, λ ← λ·ν (ν = damping_factor).
    Возвращает (U, converged, iterations, history).
    """
    max_retries = 50                  # попыток подобрать λ на одной итерации
    S_function = _as_function(S)
    pv, pq, angle_idx = _indices(pv, pq)
    delta, U_abs = _start(U0)
    history = []
    f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq)
    Phi = 0.5 * f @ f
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return voltages(delta, U_abs), True, iteration, history
        if iteration == max_iter:
            break
        J = _jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq)
        JtJ, grad = J.T @ J, J.T @ f
        JtJ_diag = np.diag(np.diag(JtJ))
        for _ in range(max_retries):
            dx = np.linalg.solve(JtJ + damping * JtJ_diag, -grad)
            delta_trial, U_abs_trial = _apply(delta, U_abs, dx, angle_idx, pq)
            f_trial = _residuals_polar(Y, S_function, delta_trial, U_abs_trial, angle_idx, pq)
            Phi_trial = 0.5 * f_trial @ f_trial
            if Phi_trial < Phi:       # удачный шаг — ближе к методу Ньютона
                delta, U_abs = delta_trial, U_abs_trial
                damping /= damping_factor
                f, Phi = f_trial, Phi_trial
                break
            damping *= damping_factor  # неудачный шаг — шаг короче
        else:
            break                      # не удалось уменьшить Φ
    return voltages(delta, U_abs), False, iteration, history


METHODS = {
    "newton": newton,
    "gradient": gradient,
    "levenberg_marquardt": levenberg_marquardt,
}
