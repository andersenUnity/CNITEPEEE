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
    for name in ("gauss_seidel", "inverse_matrix", "gauss"):
        res = pf.METHODS[name](net, tol=1e-8)
        assert res.converged, name
        assert np.allclose(res.U, ref.U, atol=1e-4), name
