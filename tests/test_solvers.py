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
    reference = pf.newton(net, tol=1e-9)
    result = pf.METHODS[name](net, tol=1e-7)
    assert result.converged
    assert np.allclose(result.U, reference.U, atol=1e-4)


def test_power_balance(net):
    result = pf.newton(net, tol=1e-9)
    S_injected = result.S_injected
    # в нагрузочных узлах расчётная мощность равна заданной
    assert np.allclose(S_injected[net.pq_idx], net.S_nominal[net.pq_idx], atol=1e-6)
    # сумма мощностей узлов = сумма потерь по ветвям
    branches = result.branch_table()
    assert np.isclose(S_injected.sum().real, branches["dP, МВт"].sum())
    assert np.isclose(S_injected.sum().imag, branches["dQ, Мвар"].sum())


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
    reference = pf.newton(net, tol=1e-9)
    assert reference.converged
    assert np.isclose(abs(reference.U[1]), 112.0)
    for name in ("gradient", "levenberg_marquardt"):
        result = pf.METHODS[name](net, tol=1e-8)
        assert result.converged, name
        assert np.allclose(result.U, reference.U, atol=1e-4), name


def test_only_three_methods():
    assert list(pf.METHODS) == ["newton", "gradient", "levenberg_marquardt"]


def test_default_tolerance(net):
    """ε = 0,001: итерации заканчиваются, когда max|f| < 0,001 МВА."""
    assert pf.EPS == 0.001
    for name, method in pf.METHODS.items():
        result = method(net)
        assert result.history[-1] < 0.001, name
        assert result.iterations == 0 or result.history[-2] >= 0.001, name


def test_gradient_slower_than_newton(net):
    """Градиентный метод сходится линейно — итераций намного больше."""
    assert pf.gradient(net).iterations > 10 * pf.newton(net).iterations


def test_levenberg_marquardt_from_bad_start(net):
    """Л–М сходится и из плохого начального приближения (U = 0.7·Uном).
    Напряжение базисно-балансирующего узла не меняется — оно задано."""
    U0 = net.U0.copy()
    U0[net.pq_idx] *= 0.7
    result = pf.levenberg_marquardt(net, U0=U0, tol=1e-8)
    assert result.converged
    assert np.allclose(result.U, pf.newton(net, tol=1e-9).U, atol=1e-4)


def test_infeasible_mode(net):
    """Режим не существует (перегрузка трансформатора): Ньютон расходится,
    градиентный и Л–М сходятся к одному минимуму Φ > 0."""
    nodes, branches = net.source_tables()
    nodes[["pn", "qn"]] *= 3
    heavy = pf.build_network(nodes, branches)
    assert not pf.newton(heavy).converged
    gradient_result = pf.gradient(heavy)
    marquardt_result = pf.levenberg_marquardt(heavy)
    assert not gradient_result.converged and not marquardt_result.converged
    assert gradient_result.history[-1] > 1 and marquardt_result.history[-1] > 1
    assert np.allclose(gradient_result.U, marquardt_result.U, atol=0.1)


def test_phase_shifting_transformer():
    """Комплексный Кт (фазоповоротный трансформатор): Y несимметрична,
    Yjj = y/|Кт|², Yij = −y/Кт, Yji = −y/conj(Кт); мощность через идеальный
    трансформатор не теряется — потери только в сопротивлении."""
    shift = np.deg2rad(10)
    ratio = 0.0868 * np.exp(1j * shift)
    nodes = pd.DataFrame({"ny": [1, 2], "tip": ["slack", "pq"], "unom": [110, 10],
                          "vzd": [115, None], "pn": [0, 20], "qn": [0, 8]})
    branches = pd.DataFrame({"ip": [1], "iq": [2], "r": [0.37], "x": [12.3],
                             "ktr": [ratio.real], "kti": [ratio.imag]})
    net = pf.build_network(nodes, branches)
    y = 1 / complex(0.37, 12.3)
    assert np.isclose(net.Y[1, 1], y / abs(ratio) ** 2)
    assert np.isclose(net.Y[0, 1], -y / ratio) and np.isclose(net.Y[1, 0], -y / np.conj(ratio))
    assert not np.isclose(net.Y[0, 1], net.Y[1, 0])            # несимметрична
    result = pf.solve(net, tol=1e-9)
    assert result.converged
    flow = result.branch_flows()[0]
    I_series = flow["Ii"]                                      # ток через сопротивление (шунта нет)
    assert np.isclose(flow["Sij"] + flow["Sji"], abs(I_series) ** 2 * complex(0.37, 12.3))
    # угол напряжения узла 2 сдвинут примерно на угол Кт
    real_net = pf.build_network(nodes, branches.assign(kti=0.0, ktr=abs(ratio)))
    real_result = pf.solve(real_net, tol=1e-9)
    angle_difference = np.angle(result.U[1]) - np.angle(real_result.U[1])
    assert np.isclose(angle_difference, shift, atol=1e-6)
