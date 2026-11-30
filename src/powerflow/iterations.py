"""Итерационные решатели УУР: Ньютон, Зейделя, Левенберг–Марквардт.

Входные величины:
    admittance        — узловая матрица проводимостей, См;
    specified_power   — задающие мощности МВА или функция S(|U|) для СХН;
    initial_voltages  — начальные модули/углы напряжений, кВ;
    generator_buses   — индексы узлов с заданным модулем U;
    load_buses        — индексы узлов с заданными P и Q;
    tol               — допуск по невязке, МВА.

Возвращается кортеж (voltages, converged, iterations, error_trace), где
error_trace — история max|f_i| на каждой проверенной итерации.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

EPS = 1e-3
DIVERGENCE_LIMIT = 1e10

Array = np.ndarray
Specified = Array | Callable[[Array], Array]


def as_power_function(S: Specified) -> Callable[[Array], Array]:
    """Привести задание мощности к функции от модулей напряжений."""
    if callable(S):
        return S
    S = np.asarray(S, dtype=complex)
    return lambda _voltage_abs: S


def as_index_arrays(pv, pq) -> tuple[Array, Array]:
    """Индексы PV- и PQ-узлов в виде целочисленных массивов numpy."""
    return np.asarray(pv, dtype=int), np.asarray(pq, dtype=int)


def power_injection(Y: Array, U: Array) -> Array:
    """Инжекция мощности узла: U_i · conj(Σ_j Y_ij·U_j), МВА."""
    return U * np.conj(Y @ U)


def power_mismatch(Y: Array, U: Array, U_abs: Array,
                   S: Callable[[Array], Array], angle_idx: Array, pq: Array) -> Array:
    """Вектор невязок: ΔP по узлам углов и ΔQ по нагрузочным узлам."""
    dS = power_injection(Y, U) - S(U_abs)
    return np.concatenate([dS[angle_idx].real, dS[pq].imag])


def jacobian(Y: Array, U: Array, U_abs: Array, angle_idx: Array, pq: Array,
             dS_dU: Callable[[Array], Array] | None) -> Array:
    """Матрица Якоби невязок по углам и модулям напряжений."""
    I = Y @ U
    U_unit = U / np.abs(U)
    dS_dUabs = np.diag(U) @ np.conj(Y * U_unit) + np.diag(np.conj(I) * U_unit)
    if dS_dU is not None:
        dS_dUabs -= np.diag(dS_dU(U_abs))
    dS_ddelta = 1j * np.diag(U) @ np.conj(np.diag(I) - Y * U)
    return np.block([
        [dS_ddelta[np.ix_(angle_idx, angle_idx)].real, dS_dUabs[np.ix_(angle_idx, pq)].real],
        [dS_ddelta[np.ix_(pq, angle_idx)].imag, dS_dUabs[np.ix_(pq, pq)].imag],
    ])


def split_voltage_state(initial_voltages: Array) -> tuple[Array, Array]:
    """Разложить комплексное напряжение на фазы и модули."""
    initial_voltages = np.asarray(initial_voltages, dtype=complex)
    if initial_voltages.size == 0:
        raise ValueError("Пустая схема")
    return np.angle(initial_voltages), np.abs(initial_voltages)


def update_state(delta: Array, U_abs: Array, dx: Array, angle_idx: Array, pq: Array) -> None:
    """Прибавить приращение к фазовым углам и модулям PQ-узлов."""
    n = len(angle_idx)
    delta[angle_idx] += dx[:n]
    U_abs[pq] += dx[n:]


def newton(Y: Array, S: Specified, U0: Array, pv, pq, tol: float = EPS,
           max_iter: int = 50, dS_dU: Callable[[Array], Array] | None = None):
    """Ньютон–Рафсон: на каждом шаге решаем J·Δx = −f."""
    S = as_power_function(S)
    pv, pq = as_index_arrays(pv, pq)
    angle_idx = np.concatenate([pv, pq])
    delta, U_abs = split_voltage_state(U0)
    error_trace = []
    for iteration in range(max_iter + 1):
        U = U_abs * np.exp(1j * delta)
        f = power_mismatch(Y, U, U_abs, S, angle_idx, pq)
        err = float(np.max(np.abs(f), initial=0.0))
        error_trace.append(err)
        if err < tol:
            return U, True, iteration, error_trace
        if iteration == max_iter or not err < DIVERGENCE_LIMIT:
            break
        try:
            dx = np.linalg.solve(jacobian(Y, U, U_abs, angle_idx, pq, dS_dU), -f)
        except np.linalg.LinAlgError:
            break
        update_state(delta, U_abs, dx, angle_idx, pq)
    return U_abs * np.exp(1j * delta), False, iteration, error_trace


def seidel(Y: Array, S: Specified, U0: Array, pv, pq, tol: float = EPS,
           max_iter: int = 20000, dS_dU: Callable[[Array], Array] | None = None,
           relaxation: float = 1.0):
    """Зейделя: последовательно уточняем напряжение каждого узла."""
    S = as_power_function(S)
    pv, pq = as_index_arrays(pv, pq)
    angle_idx = np.concatenate([pv, pq])
    U = np.asarray(U0, dtype=complex).copy()
    if U.size == 0:
        raise ValueError("Пустая схема")
    pq_set, pv_set = set(pq.tolist()), set(pv.tolist())
    U_set = np.abs(U).copy()
    error_trace = []
    for iteration in range(max_iter + 1):
        f = power_mismatch(Y, U, np.abs(U), S, angle_idx, pq)
        err = float(np.max(np.abs(f), initial=0.0))
        error_trace.append(err)
        if err < tol:
            return U, True, iteration, error_trace
        if iteration == max_iter or not np.isfinite(err) or err > DIVERGENCE_LIMIT:
            break
        for i in range(U.size):
            if i not in pv_set and i not in pq_set:
                continue
            Ui = U[i]
            A = Y[i] @ U - Y[i, i] * Ui
            Si = S(np.abs(U))[i]
            if i in pv_set:
                Si = complex(Si.real, np.imag(Ui * np.conj(Y[i] @ U)))
            cand = (np.conj(Si) / np.conj(Ui) - A) / Y[i, i]
            if i in pv_set:
                cand = U_set[i] * np.exp(1j * np.angle(cand))
            U[i] = Ui + relaxation * (cand - Ui)
    return U, False, iteration, error_trace


def levenberg_marquardt(Y: Array, S: Specified, U0: Array, pv, pq, tol: float = EPS,
                        max_iter: int = 100, dS_dU: Callable[[Array], Array] | None = None,
                        damping: float = 1e-3, damping_factor: float = 10.0):
    """Левенберг–Марквардт: минимизируем сумму квадратов невязок."""
    S = as_power_function(S)
    pv, pq = as_index_arrays(pv, pq)
    angle_idx = np.concatenate([pv, pq])
    delta, U_abs = split_voltage_state(U0)
    error_trace = []
    U = U_abs * np.exp(1j * delta)
    f = power_mismatch(Y, U, U_abs, S, angle_idx, pq)
    Phi = 0.5 * f @ f
    for iteration in range(max_iter + 1):
        err = float(np.max(np.abs(f), initial=0.0))
        error_trace.append(err)
        if err < tol:
            return U, True, iteration, error_trace
        if iteration == max_iter:
            break
        J = jacobian(Y, U, U_abs, angle_idx, pq, dS_dU)
        JtJ, g = J.T @ J, J.T @ f
        D = np.diag(np.diag(JtJ))
        accepted = False
        for _ in range(50):
            dx = np.linalg.solve(JtJ + damping * D, -g)
            d2, U2 = delta.copy(), U_abs.copy()
            update_state(d2, U2, dx, angle_idx, pq)
            U2c = U2 * np.exp(1j * d2)
            f2 = power_mismatch(Y, U2c, U2, S, angle_idx, pq)
            Phi2 = 0.5 * f2 @ f2
            if Phi2 < Phi:
                delta, U_abs, U, f, Phi = d2, U2, U2c, f2, Phi2
                damping /= damping_factor
                accepted = True
                break
            damping *= damping_factor
        if not accepted:
            break
    return U, False, iteration, error_trace


SOLVERS = {
    "newton": newton,
    "seidel": seidel,
    "levenberg_marquardt": levenberg_marquardt,
}
