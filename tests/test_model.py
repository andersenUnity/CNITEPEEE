"""Элементы схемы → матрицы, расчёт с пределами Q, отчёты."""

import math

import numpy as np
import pytest

import powerflow as pf
from input.scheme import scheme as input_scheme
from powerflow import core, report
from powerflow.elements import Generator, Line, Load, Node, Scheme, Transformer


@pytest.fixture(scope="module")
def scheme():
    return input_scheme


@pytest.fixture(scope="module")
def newton_result(scheme):
    return pf.solve(scheme, "newton", tol=1e-9)


def _two_node_data(kt=0.0868, B_line=None):
    """Узел 1 — база 110 кВ, узел 2 — нагрузка 10 кВ за трансформатором (или линией)."""
    scheme = Scheme(base=1, U_base=115.0).add(Node(1, 110), Load(2, 20.0, 8.0))
    if B_line is None:
        scheme.add(Node(2, 10), Transformer(1, 2, R=0.37, X=12.3, kt=kt))
    else:
        scheme.add(Node(2, 110), Line(1, 2, R=5.0, X=10.0, B=B_line))
    return scheme


def test_line_admittances():
    model = pf.build_model(_two_node_data(B_line=100.0))
    y = 1 / complex(5, 10)
    assert np.allclose(model["Y"], [[y + 50e-6j, -y], [-y, y + 50e-6j]])


def test_phase_shifting_transformer():
    """Комплексный Кт: Yjj = y/|Кт|², Yij = −y/Кт, Yji = −y/conj(Кт); угол
    напряжения за трансформатором сдвигается на угол Кт; мощность в идеальном
    трансформаторе не теряется."""
    shift = math.radians(10)
    kt = 0.0868 * complex(math.cos(shift), math.sin(shift))
    model = pf.build_model(_two_node_data(kt))
    y = 1 / complex(0.37, 12.3)
    assert np.isclose(model["Y"][1, 1], y / abs(kt) ** 2)
    assert np.isclose(model["Y"][0, 1], -y / kt) and np.isclose(model["Y"][1, 0], -y / np.conj(kt))
    shifted = pf.solve(_two_node_data(kt), tol=1e-9)
    plain = pf.solve(_two_node_data(abs(kt)), tol=1e-9)
    assert np.isclose(np.angle(shifted["U"][1]) - np.angle(plain["U"][1]), shift, atol=1e-6)
    flow = pf.branch_flows(shifted)[0]
    assert np.isclose(flow["Sij"] + flow["Sji"], abs(flow["Ii"]) ** 2 * complex(0.37, 12.3))


def test_scheme_meets_assignment(scheme):
    """Требования методички к схеме (docs/assignment.md, общие указания)."""
    assert len(scheme.nodes) >= 5 and len(scheme.branches) >= 7
    assert len(scheme.generators) >= 2 and len(scheme.loads) >= 3
    assert len(scheme.transformers) >= 2 and any(shunt.B > 0 for shunt in scheme.shunts)
    assert all(load.characteristic.Q != (1.0, 0.0, 0.0) for load in scheme.loads)   # СХН заданы


@pytest.mark.parametrize("method", list(core.METHODS))
def test_matches_rastr(scheme, method):
    """Все методы совпадают с RastrWin3 (scheme.rastr) — до 0,001 кВ и 0,01 МВт."""
    result = pf.solve(scheme, method)
    assert result["converged"] and not result["q_limited"]
    U_rastr = np.array([scheme.rastr["nodes"][node][0] for node in result["model"]["nodes"]])
    assert np.abs(np.abs(result["U"]) - U_rastr).max() < 0.001
    accuracy = report.accuracy_summary({method: result})
    assert accuracy["max|ΔP, МВт|"].iloc[0] < 0.01


def test_power_balance(newton_result):
    balance = report.power_balance(newton_result)
    assert abs(balance.loc["Небаланс", "P, МВт"]) < 1e-6
    assert abs(balance.loc["Небаланс", "Q, Мвар"]) < 1e-6


def test_jacobian_with_load_characteristics(newton_result):
    """Аналитическая матрица Якоби (с СХН) совпадает с численной."""
    model = newton_result["model"]
    U = newton_result["U"] * 1.01
    pv, pq = model["pv"], model["pq"]
    angle_idx = pv + pq
    J = core.jacobian(model["Y"], U, pv, pq, model["dS_dU"])
    delta, U_abs = np.angle(U), np.abs(U)

    def residuals(x):
        d, m = delta.copy(), U_abs.copy()
        d[angle_idx], m[pq] = x[:len(angle_idx)], x[len(angle_idx):]
        return core.mismatch(model["Y"], core.voltages(d, m), model["S"], pv, pq)

    x0 = np.concatenate([delta[angle_idx], U_abs[pq]])
    J_numeric = np.column_stack([(residuals(x0 + 1e-6 * np.eye(len(x0))[k]) - residuals(x0)) / 1e-6
                                 for k in range(len(x0))])
    assert np.allclose(J, J_numeric, rtol=1e-4, atol=1e-3)


def test_q_limits(scheme):
    limited_data = scheme.copy()
    limited_data.generator(1).Q_max = 30.0
    result = pf.solve(limited_data)
    assert result["converged"] and result["q_limited"] == [1]
    i = result["model"]["index"][1]
    assert np.isclose(pf.model.generator_Q(result)[i], 30.0, atol=1e-4)
    assert abs(result["U"][i]) < 10.5                     # напряжение не удержано


def test_isolated_node_error(scheme):
    broken = scheme.copy()
    broken.transformers = [t for t in broken.transformers if (t.start, t.end) != (2, 1)]
    with pytest.raises(ValueError, match=r"Узлы \[1\]"):
        pf.build_model(broken)


def test_levenberg_marquardt_from_bad_start(scheme, newton_result):
    """С U0 = 0,8·Uном Л–М приходит к нормальному решению. (При 0,7·Uном на этой
    схеме он находит второе, «нижнее» решение с напряжением узла 5 около 2 кВ.)"""
    model = newton_result["model"]
    U0 = model["U0"].copy()
    U0[model["pq"]] *= 0.8
    result = pf.run_method(model, "levenberg_marquardt", tol=1e-8, U0=U0)
    assert result["converged"] and np.allclose(result["U"], newton_result["U"], atol=1e-4)


def test_report_tables(newton_result):
    results = {"Ньютон": newton_result}
    assert len(report.table1(results)) == 8 + 3                     # 8 ветвей + 3 нагрузки
    assert "RastrWin" in report.table1(results).columns.get_level_values(0)
    assert report.flow_comparison(newton_result)[("Pнач, МВт", "Δ")].abs().max() < 0.01
    assert report.node_comparison(results)[("Ньютон", "ΔU, кВ")].abs().max() < 0.001
    text = report.equations_text(newton_result["model"])
    assert "P1:" in text and "Q1:" not in text and "Q2:" in text   # PV — только по P


def test_elements_add_themselves():
    """Каждый элемент добавляет в Y и S ровно свой вклад."""
    index = {1: 0, 2: 1}
    Y = np.zeros((2, 2), dtype=complex)
    Line(1, 2, R=5.0, X=10.0, B=100.0).add_to_Y(Y, index)
    y = 1 / complex(5, 10)
    assert np.allclose(Y, [[y + 50e-6j, -y], [-y, y + 50e-6j]])
    S_gen, U0 = np.zeros(2, dtype=complex), np.array([110, 110], dtype=complex)
    Generator(2, P=50.0, U_set=112.0).add_to_S(S_gen, U0, index)
    assert S_gen[1] == 50 and U0[1] == 112
    with pytest.raises(TypeError):
        Scheme(base=1, U_base=110).add("не элемент")
