import numpy as np
import pandas as pd
import pytest

import powerflow as pf


@pytest.fixture
def net():
    nodes = pd.DataFrame([
        (1, "slack", 110, 0, 0, 115.0),
        (2, "pq", 110, 25, 12, None),
        (3, "pq", 110, 30, 15, None),
        (4, "pq", 10, 10, 5, None),
    ], columns=["ny", "tip", "unom", "pn", "qn", "vzd"])
    branches = pd.DataFrame([
        (1, 2, 9.96, 17.08, 0, 106.4, 0),
        (2, 3, 7.47, 12.81, 0, 79.8, 0),
        (1, 3, 12.45, 21.35, 0, 133.0, 0),
        (3, 4, 4.38, 86.7, 1.36, -8.47, 11 / 115),
    ], columns=["ip", "iq", "r", "x", "g", "b", "ktr"])
    return pf.build_network(nodes, branches)


def test_y_matrix_symmetric(net):
    assert np.allclose(net.Y, net.Y.T)


def test_line_two_nodes():
    """Y-матрица одной линии без поперечной проводимости."""
    nodes = pd.DataFrame({"ny": [1, 2], "tip": ["slack", "pq"], "unom": [110, 110]})
    branches = pd.DataFrame({"ip": [1], "iq": [2], "r": [3.0], "x": [4.0]})
    Y = pf.build_network(nodes, branches).Y
    y = 1 / (3 + 4j)
    assert np.allclose(Y, [[y, -y], [-y, y]])


@pytest.mark.parametrize("name", list(pf.METHODS))
def test_methods_converge_to_same_solution(net, name):
    ref = pf.newton(net, tol=1e-9)
    res = pf.METHODS[name](net, tol=1e-7)
    assert res.converged
    assert np.allclose(res.U, ref.U, atol=1e-4)


def test_power_balance(net):
    res = pf.newton(net, tol=1e-9)
    S = res.S
    # в нагрузочных узлах расчётная мощность равна заданной
    assert np.allclose(S[net.pq], net.S[net.pq], atol=1e-6)
    # потери = сумма потерь по ветвям
    br = res.branch_table()
    assert np.isclose(S.sum().real, br["dP, МВт"].sum())
    assert np.isclose(S.sum().imag, br["dQ, Мвар"].sum())


def test_pv_node():
    nodes = pd.DataFrame([
        (1, "slack", 110, 0, 0, 0, 115.0),
        (2, "pv", 110, 0, 0, 20, 112.0),
        (3, "pq", 110, 40, 20, 0, None),
    ], columns=["ny", "tip", "unom", "pn", "qn", "pg", "vzd"])
    branches = pd.DataFrame([
        (1, 3, 10.0, 20.0), (2, 3, 8.0, 16.0), (1, 2, 12.0, 24.0),
    ], columns=["ip", "iq", "r", "x"])
    net = pf.build_network(nodes, branches)
    ref = pf.newton(net, tol=1e-9)
    assert ref.converged
    assert np.isclose(abs(ref.U[1]), 112.0)
    for name in ("gradient", "levenberg_marquardt"):
        res = pf.METHODS[name](net, tol=1e-8)
        assert res.converged, name
        assert np.allclose(res.U, ref.U, atol=1e-4), name


def test_only_three_methods():
    assert list(pf.METHODS) == ["newton", "gradient", "levenberg_marquardt"]


def test_default_tolerance(net):
    """ε = 0,001: итерации заканчиваются, когда max|f| < 0,001 МВА."""
    assert pf.EPS == 0.001
    for name, method in pf.METHODS.items():
        res = method(net)
        assert res.history[-1] < 0.001, name
        assert res.iterations == 0 or res.history[-2] >= 0.001, name


def test_gradient_slower_than_newton(net):
    """Градиентный метод сходится линейно — итераций намного больше."""
    assert pf.gradient(net).iterations > 10 * pf.newton(net).iterations


def test_levenberg_marquardt_from_bad_start(net):
    """Л–М сходится и из плохого начального приближения (U = 0.7·Uном).
    Напряжение базисно-балансирующего узла не меняется — оно задано."""
    U0 = net.U0.copy()
    U0[net.pq] *= 0.7
    res = pf.levenberg_marquardt(net, U0=U0, tol=1e-8)
    assert res.converged
    assert np.allclose(res.U, pf.newton(net, tol=1e-9).U, atol=1e-4)


def test_infeasible_mode(net):
    """Режим не существует (перегрузка трансформатора): Ньютон расходится,
    градиентный и Л–М сходятся к одному минимуму Φ > 0."""
    nodes = net.nodes.reset_index(drop=True)
    nodes[["pn", "qn"]] *= 3
    heavy = pf.build_network(nodes, net.branches)
    assert not pf.newton(heavy).converged
    gr, lm = pf.gradient(heavy), pf.levenberg_marquardt(heavy)
    assert not gr.converged and not lm.converged
    assert gr.history[-1] > 1 and lm.history[-1] > 1
    assert np.allclose(gr.U, lm.U, atol=0.1)
