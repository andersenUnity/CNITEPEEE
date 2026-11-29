"""Расчётное ядро core.py: только массивы numpy."""

import numpy as np

from powerflow import core


def _three_node_network():
    """Базисный узел 0 (115 кВ), генератор 1 (PV, 40 МВт, 112 кВ), нагрузка 2 (50 + j25)."""
    z = {(0, 1): 12 + 24j, (0, 2): 10 + 20j, (1, 2): 8 + 16j}
    Y = np.zeros((3, 3), complex)
    for (i, j), impedance in z.items():
        y = 1 / impedance
        Y[i, i] += y
        Y[j, j] += y
        Y[i, j] -= y
        Y[j, i] -= y
    S = np.array([0, 40, -(50 + 25j)])
    U0 = np.array([115, 112, 110], dtype=complex)
    return Y, S, U0


def test_methods_on_plain_arrays():
    """Матрицы вручную; S — массив; индексы — списки. Все методы — одно решение."""
    Y, S, U0 = _three_node_network()
    U, converged, _, history = core.newton(Y, S, U0, pv=[1], pq=[2], tol=1e-9)
    assert converged and history[-1] < 1e-9
    assert np.isclose(abs(U[1]), 112) and abs(U[0]) == 115      # заданные напряжения
    S_nodes = core.node_powers(Y, U)
    assert np.isclose(S_nodes[1].real, 40) and np.isclose(S_nodes[2], S[2])
    for name in ("gradient", "levenberg_marquardt"):
        U_other, ok, _, _ = core.METHODS[name](Y, S, U0, [1], [2], tol=1e-7)
        assert ok and np.allclose(U_other, U, atol=1e-4), name


def test_default_tolerance():
    """ε = 0,001: итерации заканчиваются, когда max|f| < 0,001 МВА."""
    assert core.EPS == 0.001
    Y, S, U0 = _three_node_network()
    for name, method in core.METHODS.items():
        _, _, iterations, history = method(Y, S, U0, [1], [2])
        assert history[-1] < 0.001, name
        assert iterations == 0 or history[-2] >= 0.001, name


def test_jacobian_matches_finite_differences():
    Y, S, U0 = _three_node_network()
    U = core.newton(Y, S, U0, [1], [2], tol=1e-9)[0] * 1.01
    pv, pq = [1], [2]
    J = core.jacobian(Y, U, pv, pq)
    delta, U_abs = np.angle(U), np.abs(U)

    def residuals(x):
        d, m = delta.copy(), U_abs.copy()
        d[[1, 2]] = x[:2]
        m[2] = x[2]
        return core.mismatch(Y, core.voltages(d, m), S, pv, pq)

    x0 = np.array([delta[1], delta[2], U_abs[2]])
    J_numeric = np.column_stack([(residuals(x0 + 1e-6 * np.eye(3)[k]) - residuals(x0)) / 1e-6
                                 for k in range(3)])
    assert np.allclose(J, J_numeric, rtol=1e-4, atol=1e-3)


def test_gradient_slower_than_newton():
    Y, S, U0 = _three_node_network()
    assert core.gradient(Y, S, U0, [1], [2])[2] > 10 * core.newton(Y, S, U0, [1], [2])[2]


def test_infeasible_mode():
    """Режим не существует: Ньютон расходится, градиентный и Л–М
    приходят к одному минимуму Φ > 0."""
    Y, S, U0 = _three_node_network()
    heavy = S * np.array([1, 1, 12])
    _, newton_ok, _, _ = core.newton(Y, heavy, U0, [1], [2])
    U_gradient, gradient_ok, _, gradient_history = core.gradient(Y, heavy, U0, [1], [2])
    U_lm, lm_ok, _, lm_history = core.levenberg_marquardt(Y, heavy, U0, [1], [2])
    assert not (newton_ok or gradient_ok or lm_ok)
    assert gradient_history[-1] > 1 and lm_history[-1] > 1
    assert np.allclose(U_gradient, U_lm, atol=0.5)
