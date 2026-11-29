"""Тесты общей части на схеме-примере data/example: СХН, пределы Q, отчёты."""

import numpy as np
import pandas as pd
import pytest

import powerflow as pf
from powerflow import report
from powerflow.io import EXAMPLE_SCHEME as EXAMPLE
from powerflow.solvers import _PolarState


@pytest.fixture(scope="module")
def net():
    """Генераторы с АРВ (pv-узлы) — для проверок пределов Q и утяжеления."""
    return pf.load_scheme(EXAMPLE, generation="regulated")


@pytest.fixture(scope="module")
def net_actual():
    """Фактическая генерация из RastrWin3 (как в задании 1)."""
    return pf.load_scheme(EXAMPLE, generation="actual")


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
    t = report.comparison_table({"Ньютон": ref, "Градиентный": pf.solve(net, "gradient")})
    assert len(t) == len(net.branches) + 3                 # ветви + 3 нагрузки
    assert set(t.columns.get_level_values(0)) == {"Ньютон", "Градиентный"}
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


# --- чтение трёх CSV из RastrWin3 ------------------------------------------


def test_actual_generation_matches_regulated(net, net_actual, ref):
    """С фактической генерацией из RastrWin3 режим тот же, что с АРВ:
    генераторы выходят на заданное напряжение, мощность БУ совпадает."""
    assert len(net_actual.pv) == 0
    for name in pf.METHODS:
        res = pf.solve(net_actual, name)
        assert res.converged, name
        assert np.allclose(res.U, ref.U, atol=0.01), name
    res = pf.solve(net_actual)
    chk = report.slack_check(res)
    assert abs(chk["ΔP, МВт"]).max() < 0.05 and abs(chk["ΔQ, Мвар"]).max() < 0.05


def test_rastr_sign_convention(net):
    """В файлах — знаки RastrWin3 (линии B < 0, трансформаторы B > 0, БСК Bш < 0);
    в расчёте — аналитические (ёмкостная +, индуктивная −)."""
    br = net.branches.set_index("name")
    assert br.loc["Л-1", "b"] == 264 and br.loc["АТ-1", "b"] == -18.9
    assert net.nodes.set_index("ny").loc[4, "bsh"] == 2066


def _write(path, text, enc="utf-8"):
    path.write_bytes(text.encode(enc))
    return path


def test_read_rastr_field_names_and_formats(tmp_path):
    """Заголовки-коды полей RastrWin3, разделитель «,», cp1251, отключённая ветвь,
    результаты RastrWin3 в выгрузке, нагрузки из отдельного файла."""
    _write(tmp_path / "nodes.csv",
           "sta,tip,ny,name,uhom,pg,qg,vzd,bsh,vras,delta\n"
           "0,0,1,Система,110,,,115,,115,0\n"
           "0,1,2,ПС,110,,,,-100,110.5,-2.1\n", "cp1251")
    _write(tmp_path / "branches.csv",
           "sta,tip,ip,iq,np,name,r,x,b,ktr,pl_ip,ql_ip,ib\n"
           "0,0,1,2,0,Л-1,5,10,-50,,20.1,10.2,113\n"
           "1,0,1,2,1,Л-2,5,10,-50,,0,0,0\n", "cp1251")
    _write(tmp_path / "loads.csv", "ny,pn,qn,nsx\n2,12,6,0\n2,8,4,0\n", "cp1251")
    net = pf.load_scheme(tmp_path)
    assert len(net.branches) == 1                     # отключённая ветвь исключена
    assert net.branches["b"].iloc[0] == 50            # знак перевёрнут
    assert net.nodes["bsh"].iloc[1] == 100
    assert net.Sn[1] == 20 + 10j                       # нагрузки узла просуммированы
    r = report.rastr_results(net)
    assert r.loc["Л-1", "I"] == 113 and r.loc["Л-1", "U"] == 115
    assert np.isclose(r.loc["Нагрузка 2 (ПС)", "U"], 110.5)
    assert pf.solve(net).converged


def test_read_semicolon_decimal_comma(tmp_path):
    _write(tmp_path / "nodes.csv",
           "\ufeffО;Тип;Номер;U_ном;P_н;Q_н;V_зд\n0;База;1;10,5;;;10,5\n0;Нагр;2;10;1,5;0,7;\n")
    _write(tmp_path / "branches.csv", "О;Тип;N_нач;N_кон;R;X;B;Кт/r\n0;ЛЭП;1;2;0,5;0,8;;\n")
    net = pf.load_scheme(tmp_path)                    # без loads.csv — нагрузка из узлов
    assert net.unom[0] == 10.5 and net.Sn[1] == 1.5 + 0.7j
    assert pf.solve(net).converged


def test_missing_columns_message(tmp_path):
    _write(tmp_path / "nodes.csv", "Номер;Что-то\n1;2\n")
    _write(tmp_path / "branches.csv", "N_нач;N_кон;R;X\n1;2;1;1\n")
    with pytest.raises(ValueError, match="не найдены столбцы"):
        pf.load_scheme(tmp_path)


# --- сравнение с результатами RastrWin3 из тех же CSV -----------------------


def test_rastr_results_from_export(net_actual):
    """В примере есть столбцы результатов RastrWin3 (V, Delta, P_нач … I max):
    сравнение берётся из тех же файлов, отклонения — в пределах округления."""
    rastr = report.rastr_results(net_actual)
    assert rastr is not None and rastr.attrs["current"] == "max"
    results = {m: pf.solve(net_actual, m) for m in pf.METHODS}
    acc = report.accuracy_summary(results, rastr)
    assert (acc["max|ΔU, кВ|"] < 0.01).all()
    assert (acc["max|ΔP, МВт|"] < 0.01).all() and (acc["max|ΔQ, Мвар|"] < 0.02).all()
    assert (acc["max|ΔI, А|"] < 0.6).all()                 # I max округлён до 1 А
    dev = report.deviation_table(results, rastr)
    assert set(dev.columns.get_level_values(0)) == set(pf.METHODS)


def test_node_and_flow_comparison(net_actual):
    res = pf.solve(net_actual)
    nodes = report.node_comparison({"Ньютон": res})
    assert nodes[("Ньютон", "ΔU, кВ")].abs().max() < 0.01
    assert nodes[("Ньютон", "Δδ, град")].abs().max() < 0.01
    flows = report.flow_comparison(res)
    for c in ("Pнач, МВт", "Qнач, Мвар", "Pкон, МВт", "Qкон, Мвар"):
        assert flows[(c, "Δ")].abs().max() < 0.01, c
    assert len(flows) == len(net_actual.branches)


def test_read_headerless_rastr_export(tmp_path):
    """Выгрузка RastrWin3 без строки заголовков: cp1251, CRLF, «;», точка,
    поля в порядке DEFAULT_FIELDS (как в «Параметрах» окна экспорта)."""
    _write(tmp_path / "nodes.csv",
           "0;База;8;;110;2.2;-15.2;115.0;-10000.0;10000.0;;;115.00;\r\n"
           "0;Ген;1;;10;30.0;10.0;10.5;-25.0;65.0;;;10.50;4.18\r\n"
           "0;Нагр;2;;110;;;;;;;-150;112.0;-1.0\r\n", "cp1251")
    _write(tmp_path / "branches.csv",
           "0;ЛЭП;8;2;0;;5;20;;-100;;;;;;;\r\n"
           "0;Тр-р;2;1;0;;1;40;;10;0.0955;;;;;;\r\n", "cp1251")
    _write(tmp_path / "loads.csv", "2;;40.0;19.0;1\r\n", "cp1251")
    net = pf.load_scheme(tmp_path)
    assert list(net.nodes["tip"]) == ["slack", "pq", "pq"]      # Ген → фактическая генерация
    assert net.nodes["bsh"].iloc[2] == 150 and net.branches["b"].tolist() == [100, -10]
    assert net.Sn[2] == 40 + 19j and net.nodes["nsx"].iloc[2] == 1
    assert pf.solve(net).converged


def test_headerless_wrong_column_count(tmp_path):
    """Типичная ошибка: для ветвей указан список полей узлов (14 столбцов)."""
    _write(tmp_path / "nodes.csv", "0;База;1;;110;;;115;;;;;115;0\r\n", "cp1251")
    _write(tmp_path / "branches.csv", "0;ЛЭП;; - ;;;;;;;;;;\r\n", "cp1251")
    with pytest.raises(ValueError, match="столбцов 14 вместо 17"):
        pf.load_scheme(tmp_path)


def test_skip_rows_left_from_previous_export(tmp_path):
    """Режим «Дополнить»: в файле остались строки прошлой выгрузки с другим
    числом полей — они пропускаются с предупреждением."""
    _write(tmp_path / "nodes.csv", "0;База;1;;110;;;115;;;;;115;0\r\n0;Нагр;2;;110;;;;;;;;;\r\n", "cp1251")
    _write(tmp_path / "branches.csv",
           "0;ЛЭП;; - ;;;;;;;;;;\r\n"
           "0;ЛЭП;1;2;0; - ;5;20;;-100;;-10;-5;-9.9;-5.5;55;56\r\n", "cp1251")
    _write(tmp_path / "loads.csv", "2;;10;5;0\r\n", "cp1251")
    with pytest.warns(UserWarning, match=r"пропущены строки \[1\]"):
        net = pf.load_scheme(tmp_path)
    assert len(net.branches) == 1 and net.branches["name"].iloc[0] == ""
    assert net.branches["p_ip_rastr"].iloc[0] == 10      # знак перетока RastrWin3 перевёрнут
