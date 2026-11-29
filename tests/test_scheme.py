"""Тесты общей части на схеме-примере data/scheme: СХН, пределы Q, отчёты."""

import numpy as np
import pandas as pd
import pytest

import powerflow as pf
from powerflow import report
from powerflow.solvers import _PolarState


@pytest.fixture(scope="module")
def net():
    return pf.load_scheme()


@pytest.fixture(scope="module")
def ref(net):
    return pf.solve(net, "newton", tol=1e-9)


def test_scheme_meets_assignment(net):
    """Требования методички к схеме (docs/assignment.md, общие указания)."""
    nd, br = net.nodes, net.branches
    assert net.n >= 5 and len(br) >= 7
    assert (nd["tip"] != "pq").sum() >= 2                       # генераторные узлы
    assert ((nd["pn"] > 0) & (nd["tip"] == "pq")).sum() >= 3    # нагрузочные узлы
    assert (br["ktr"] != 0).sum() >= 2                           # трансформаторы
    assert (nd["bsh"] > 0).sum() >= 1                            # компенсация Q
    assert (nd.loc[nd["pn"] > 0, "nsx"] > 0).all()               # СХН у нагрузок
    assert len(net.slack) == 1


@pytest.mark.parametrize("name", list(pf.METHODS))
def test_all_methods_on_scheme(net, ref, name):
    res = pf.solve(net, name)
    assert res.converged
    assert np.allclose(res.U, ref.U, atol=5e-3)


def test_jacobian_with_load_characteristics(net, ref):
    """Аналитическая матрица Якоби (с СХН) совпадает с численной."""
    st = _PolarState(net, ref.U * 1.01)
    J = st.jacobian()
    x0 = np.concatenate([st.Va[st.pvpq], st.Vm[st.pq]])
    w0, h = st.mismatch(), 1e-6
    Jn = np.zeros_like(J)
    for k in range(len(x0)):
        dx = np.zeros_like(x0)
        dx[k] = h
        st.apply(dx)
        Jn[:, k] = (st.mismatch() - w0) / h
        st.apply(-dx)
    assert np.allclose(J, Jn, rtol=1e-4, atol=1e-3)


def test_load_characteristics(net, ref):
    """При U ≠ Uном нагрузка отличается от номинальной; при U = Uном — равна."""
    assert np.allclose(net.load(net.unom), net.Sn)
    Sl = ref.S_load
    i = net.index(6)
    assert abs(ref.U[i]) < net.unom[i] * 1.05
    assert not np.isclose(Sl[i], net.Sn[i])


def test_power_balance(ref):
    bal = report.power_balance(ref)
    assert abs(bal.loc["Небаланс", "P, МВт"]) < 1e-6
    assert abs(bal.loc["Небаланс", "Q, Мвар"]) < 1e-6


def test_q_limits(net):
    nodes, branches = net.source_tables()
    nodes.loc[nodes["ny"] == 7, "qmax"] = 30.0
    res = pf.solve(pf.build_network(nodes, branches), "newton")
    assert res.converged and res.q_limited == [7]
    i = res.network.index(7)
    assert np.isclose(res.S_gen[i].imag, 30.0, atol=1e-4)
    assert abs(res.U[i]) < 15.75        # напряжение не удержано
    free = pf.solve(pf.build_network(nodes, branches), "newton", q_limits=False)
    assert free.S_gen[i].imag > 30


def test_table1(net, ref, tmp_path):
    t = report.comparison_table({"Ньютон": ref, "Зейдель": pf.solve(net, "gauss_seidel")})
    assert len(t) == len(net.branches) + 3                 # ветви + 3 нагрузки
    assert set(t.columns.get_level_values(0)) == {"Ньютон", "Зейдель"}
    p = report.rastr_template(net, tmp_path / "r.csv")
    r = report.read_rastr(p)
    r[["I", "P", "Q", "U"]] = report.element_table(ref)[["I, А", "P, МВт", "Q, Мвар", "U, кВ"]].to_numpy()
    assert np.allclose(report.deviation_table(ref, r).to_numpy(), 0, atol=1e-9)
    assert "RastrWin" in report.comparison_table({"Ньютон": ref}, r).columns.get_level_values(0)


def test_uur_equations(net):
    text = report.uur_equations(net)
    for i in net.pq:
        ny = net.nodes["ny"].iloc[i]
        assert f"P{ny}:" in text and f"Q{ny}:" in text
    for i in net.pv:
        ny = net.nodes["ny"].iloc[i]
        assert f"P{ny}:" in text and f"Q{ny}:" not in text


def test_sections(net):
    assert pf.Section("КС", [(1, 3), (2, 3)]).split(net) == ([1, 2, 7], [3, 4, 5, 6])
    assert pf.Section("не полное", [(1, 3)]).split(net) is None
    with pytest.raises(ValueError):
        pf.Section("нет ветви", [(1, 6)]).split(net)


def test_section_flow_direction(net, ref):
    fwd = pf.Section("a", [(1, 3)]).flow(ref)
    back = pf.Section("b", [(3, 1)]).flow(ref)
    assert fwd > 0 and back < 0
    assert fwd + back == pytest.approx(ref.branch_table().loc[1, "dP, МВт"])


def test_weighting_finds_limit(net):
    ks = [pf.Section("КС1", [(1, 3), (2, 3)]), pf.Section("КС2", [(4, 6), (5, 6)])]
    traj = pf.Trajectory("ВИР", dpn={6: 1})
    w = pf.weigh(net, traj, ks, step=10, min_step=0.05)
    t_lim = w.limit["t"]
    assert 50 < t_lim < 1000
    assert w.points["КС2"].is_monotonic_increasing
    # чуть дальше предела режим не рассчитывается
    beyond = pf.solve(traj.apply(net, t_lim + 1.0), U0=w.limit_result.U)
    assert not beyond.converged or np.abs(beyond.U).min() < 0.5 * net.unom.min()
