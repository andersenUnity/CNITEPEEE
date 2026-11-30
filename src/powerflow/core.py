"""Методы решения уравнений установившегося режима на массивах numpy.

Теория и разбор кода — docs/methods.md (разделы 2–6).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

EPS = 1e-3                  # точность по умолчанию: max|f| < ε, МВА
DIVERGENCE_LIMIT = 1e10     # невязка, при которой расчёт считается расходящимся, МВА

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
PowerFunction = Callable[[FloatArray], ComplexArray]
Specified = ComplexArray | PowerFunction
Indices = Sequence[int] | IntArray

Method = Literal["newton", "modified_newton", "gradient"]


class Solution(NamedTuple):
    U: ComplexArray         # кВ
    converged: bool
    iterations: int
    history: list[float]    # max|f| по итерациям, МВА


# ---------------------------------------------------------------------------
# Невязки и матрица Якоби (docs/methods.md, разделы 2–3)
# ---------------------------------------------------------------------------


def _as_function(S: Specified) -> PowerFunction:
    if callable(S):
        return S
    constant = np.asarray(S, dtype=np.complex128)
    return lambda U_abs: constant


def _indices(pv: Indices, pq: Indices) -> tuple[IntArray, IntArray, IntArray]:
    """(pv, pq, pv + pq) — узлы с неизвестным углом: pv + pq; с неизвестным модулем: pq."""
    pv_idx = np.asarray(pv, dtype=np.intp)
    pq_idx = np.asarray(pq, dtype=np.intp)
    return pv_idx, pq_idx, np.concatenate([pv_idx, pq_idx])


def voltages(delta: FloatArray, U_abs: FloatArray) -> ComplexArray:
    return (U_abs * np.exp(1j * delta)).astype(np.complex128, copy=False)


def node_powers(Y: ComplexArray, U: ComplexArray) -> ComplexArray:
    """S_i = U_i · conj(Σ Y_ij U_j), МВА."""
    return U * np.conj(Y @ U)


def mismatch(Y: ComplexArray, U: ComplexArray, S: Specified, pv: Indices, pq: Indices) -> FloatArray:
    """f = [ΔP (pv, pq); ΔQ (pq)]."""
    _, pq_idx, angle_idx = _indices(pv, pq)
    return _mismatch(Y, U, np.abs(U), _as_function(S), angle_idx, pq_idx)


def jacobian(Y: ComplexArray, U: ComplexArray, pv: Indices, pq: Indices,
             dS_dU: PowerFunction | None = None) -> FloatArray:
    """J = ∂f/∂x, x = [δ (pv, pq); U (pq)]."""
    _, pq_idx, angle_idx = _indices(pv, pq)
    return _jacobian(Y, U, np.abs(U), angle_idx, pq_idx, dS_dU)


def _mismatch(Y: ComplexArray, U: ComplexArray, U_abs: FloatArray, S_function: PowerFunction,
              angle_idx: IntArray, pq: IntArray) -> FloatArray:
    S_mismatch = node_powers(Y, U) - S_function(U_abs)
    return np.concatenate([S_mismatch[angle_idx].real, S_mismatch[pq].imag])


def _jacobian(Y: ComplexArray, U: ComplexArray, U_abs: FloatArray, angle_idx: IntArray,
              pq: IntArray, dS_dU: PowerFunction | None) -> FloatArray:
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


def _residuals_polar(Y: ComplexArray, S_function: PowerFunction, delta: FloatArray,
                     U_abs: FloatArray, angle_idx: IntArray, pq: IntArray) -> FloatArray:
    return _mismatch(Y, voltages(delta, U_abs), U_abs, S_function, angle_idx, pq)


def _jacobian_polar(Y: ComplexArray, dS_dU: PowerFunction | None, delta: FloatArray,
                    U_abs: FloatArray, angle_idx: IntArray, pq: IntArray) -> FloatArray:
    return _jacobian(Y, voltages(delta, U_abs), U_abs, angle_idx, pq, dS_dU)


def _apply(delta: FloatArray, U_abs: FloatArray, dx: FloatArray, angle_idx: IntArray,
           pq: IntArray) -> tuple[FloatArray, FloatArray]:
    """x + Δx как новые (δ, |U|)."""
    n_angles = len(angle_idx)
    new_delta, new_U_abs = delta.copy(), U_abs.copy()
    new_delta[angle_idx] += dx[:n_angles]
    new_U_abs[pq] += dx[n_angles:]
    return new_delta, new_U_abs


def _max_residual(f: FloatArray) -> float:
    return float(np.max(np.abs(f), initial=0.0))


def _start(U0: ComplexArray) -> tuple[FloatArray, FloatArray]:
    U_start = np.asarray(U0, dtype=np.complex128)
    if U_start.size == 0:
        raise ValueError("Пустая схема")
    return np.angle(U_start), np.abs(U_start)


# ---------------------------------------------------------------------------
# Методы
# ---------------------------------------------------------------------------


def newton(Y: ComplexArray, S: Specified, U0: ComplexArray, pv: Indices, pq: Indices,
           tol: float = EPS, max_iter: int = 50, dS_dU: PowerFunction | None = None) -> Solution:
    """Метод Ньютона: J(x_k)·Δx = −f(x_k). docs/methods.md, раздел 4."""
    S_function = _as_function(S)
    _, pq_idx, angle_idx = _indices(pv, pq)
    delta, U_abs = _start(U0)
    history: list[float] = []
    f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq_idx)
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return Solution(voltages(delta, U_abs), True, iteration, history)
        if iteration == max_iter or not max_residual < DIVERGENCE_LIMIT:
            break
        try:
            dx = np.linalg.solve(_jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq_idx), -f)
        except np.linalg.LinAlgError:
            break
        delta, U_abs = _apply(delta, U_abs, dx, angle_idx, pq_idx)
        f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq_idx)
    return Solution(voltages(delta, U_abs), False, iteration, history)


def modified_newton(Y: ComplexArray, S: Specified, U0: ComplexArray, pv: Indices, pq: Indices,
                    tol: float = EPS, max_iter: int = 100, dS_dU: PowerFunction | None = None,
                    jacobian_update: int | None = None) -> Solution:
    """Модифицированный метод Ньютона: J(x_0)·Δx = −f(x_k). docs/methods.md, раздел 5.

    jacobian_update — пересчитывать J каждые m итераций (None — только в начале).
    """
    S_function = _as_function(S)
    _, pq_idx, angle_idx = _indices(pv, pq)
    delta, U_abs = _start(U0)
    history: list[float] = []
    f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq_idx)
    J_inv: FloatArray | None = None
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return Solution(voltages(delta, U_abs), True, iteration, history)
        if iteration == max_iter or not max_residual < DIVERGENCE_LIMIT:
            break
        if J_inv is None or (jacobian_update and iteration % jacobian_update == 0):
            try:
                J_inv = np.linalg.inv(_jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq_idx))
            except np.linalg.LinAlgError:
                break
        delta, U_abs = _apply(delta, U_abs, -J_inv @ f, angle_idx, pq_idx)
        f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq_idx)
    return Solution(voltages(delta, U_abs), False, iteration, history)


def gradient(Y: ComplexArray, S: Specified, U0: ComplexArray, pv: Indices, pq: Indices,
             tol: float = EPS, max_iter: int = 20000, dS_dU: PowerFunction | None = None,
             U_nom: FloatArray | None = None) -> Solution:
    """Наискорейший спуск по Φ = ½fᵀf. docs/methods.md, раздел 6.

    U_nom — масштаб модулей напряжений (по умолчанию |U0|).
    """
    S_function = _as_function(S)
    _, pq_idx, angle_idx = _indices(pv, pq)
    delta, U_abs = _start(U0)
    U_nom = np.abs(np.asarray(U0)) if U_nom is None else np.asarray(U_nom, dtype=float)
    D = np.concatenate([np.ones(len(angle_idx)), U_nom[pq_idx]])
    history: list[float] = []
    f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq_idx)
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return Solution(voltages(delta, U_abs), True, iteration, history)
        if iteration == max_iter or not np.isfinite(max_residual):
            break
        Jz = _jacobian_polar(Y, dS_dU, delta, U_abs, angle_idx, pq_idx) * D
        grad = Jz.T @ f
        Jg = Jz @ grad
        if not Jg @ Jg > 0:
            break
        h = (grad @ grad) / (Jg @ Jg)
        delta, U_abs = _apply(delta, U_abs, -h * grad * D, angle_idx, pq_idx)
        f = _residuals_polar(Y, S_function, delta, U_abs, angle_idx, pq_idx)
    return Solution(voltages(delta, U_abs), False, iteration, history)


METHODS: dict[Method, Callable[..., Solution]] = {
    "newton": newton,
    "modified_newton": modified_newton,
    "gradient": gradient,
}
