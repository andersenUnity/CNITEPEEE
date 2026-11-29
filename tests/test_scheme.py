"""Тесты общей части на схеме-примере data/example: СХН, пределы Q, отчёты."""

import numpy as np
import pytest

import powerflow as pf
from powerflow import report
from powerflow.io import EXAMPLE_SCHEME as EXAMPLE
from powerflow import core


@pytest.fixture(scope="module")
def net():
    """Генераторы с АРВ (pv-узлы) — для проверок пределов Q и утяжеления."""
    return pf.load_scheme(EXAMPLE, generation="regulated")


@pytest.fixture(scope="module")
def net_actual():
    """Фактическая генерация из RastrWin3 (как в задании 1)."""
    return pf.load_scheme(EXAMPLE, generation="actual")


@pytest.fixture(scope="module")
def reference(net):
    """Эталонный режим: метод Ньютона с высокой точностью."""
    return pf.solve(net, "newton", tol=1e-9)


def test_scheme_meets_assignment(net):
    """Требования методички к схеме (docs/assignment.md, общие указания)."""
    nodes, branches = net.nodes, net.branches
    assert net.n_nodes >= 5 and len(branches) >= 7
    assert (nodes["tip"] != "pq").sum() >= 2                          # генераторные узлы
    assert ((nodes["pn"] > 0) & (nodes["tip"] == "pq")).sum() >= 3    # нагрузочные узлы
    assert (branches["ktr"] != 0).sum() >= 2                          # трансформаторы
    assert (nodes["bsh"] > 0).sum() >= 1                              # компенсация Q
    assert (nodes.loc[nodes["pn"] > 0, "nsx"] > 0).all()              # СХН у нагрузок
    assert len(net.slack_idx) == 1


@pytest.mark.parametrize("name", list(pf.METHODS))
def test_all_methods_on_scheme(net, reference, name):
    result = pf.solve(net, name)
    assert result.converged
    assert np.allclose(result.U, reference.U, atol=5e-3)


def test_jacobian_with_load_characteristics(net, reference):
    """Аналитическая матрица Якоби (с СХН) совпадает с численной (конечные разности)."""
    U = reference.U * 1.01
    J = core.jacobian(net.Y, U, net.pv_idx, net.pq_idx, net.dS_specified_dU)
    angle_idx, pq = np.concatenate([net.pv_idx, net.pq_idx]), net.pq_idx
    delta, U_abs = np.angle(U), np.abs(U)

    def residuals(x):
        d, m = delta.copy(), U_abs.copy()
        d[angle_idx] = x[:len(angle_idx)]
        m[pq] = x[len(angle_idx):]
        return core.mismatch(net.Y, core.voltages(d, m), net.S_specified, net.pv_idx, pq)

    x0 = np.concatenate([delta[angle_idx], U_abs[pq]])
    f_base, increment = residuals(x0), 1e-6
    J_numeric = np.column_stack([(residuals(x0 + increment * np.eye(len(x0))[k]) - f_base)
                                 / increment for k in range(len(x0))])
    assert np.allclose(J, J_numeric, rtol=1e-4, atol=1e-3)


def test_load_characteristics(net, reference):
    """При U ≠ Uном нагрузка отличается от номинальной; при U = Uном — равна."""
    assert np.allclose(net.load_power(net.U_nom), net.S_load_nom)
    i = net.node_index(6)
    assert abs(reference.U[i]) < net.U_nom[i] * 1.05
    assert not np.isclose(reference.S_load[i], net.S_load_nom[i])


def test_power_balance(reference):
    balance = report.power_balance(reference)
    assert abs(balance.loc["Небаланс", "P, МВт"]) < 1e-6
    assert abs(balance.loc["Небаланс", "Q, Мвар"]) < 1e-6


def test_q_limits(net):
    nodes, branches = net.source_tables()
    nodes.loc[nodes["ny"] == 7, "qmax"] = 30.0
    limited = pf.solve(pf.build_network(nodes, branches), "newton")
    assert limited.converged and limited.q_limited_nodes == [7]
    i = limited.network.node_index(7)
    assert np.isclose(limited.S_gen[i].imag, 30.0, atol=1e-4)
    assert abs(limited.U[i]) < 15.75        # напряжение не удержано
    unlimited = pf.solve(pf.build_network(nodes, branches), "newton", q_limits=False)
    assert unlimited.S_gen[i].imag > 30


def test_table1(net, reference, tmp_path):
    table1 = report.comparison_table({"Ньютон": reference,
                                      "Градиентный": pf.solve(net, "gradient")})
    assert len(table1) == len(net.branches) + 3                 # ветви + 3 нагрузки
    assert set(table1.columns.get_level_values(0)) == {"Ньютон", "Градиентный"}
    template = report.rastr_template(net, tmp_path / "rastr.csv")
    rastr = report.read_rastr(template)
    calculated = report.element_table(reference)[["I, А", "P, МВт", "Q, Мвар", "U, кВ"]]
    rastr[["I", "P", "Q", "U"]] = calculated.to_numpy()
    assert np.allclose(report.deviation_table(reference, rastr).to_numpy(), 0, atol=1e-9)
    columns = report.comparison_table({"Ньютон": reference}, rastr).columns
    assert "RastrWin" in columns.get_level_values(0)


def test_uur_equations(net):
    text = report.uur_equations(net)
    for i in net.pq_idx:
        ny = net.nodes["ny"].iloc[i]
        assert f"P{ny}:" in text and f"Q{ny}:" in text
    for i in net.pv_idx:
        ny = net.nodes["ny"].iloc[i]
        assert f"P{ny}:" in text and f"Q{ny}:" not in text


def test_sections(net):
    assert pf.Section("КС", [(1, 3), (2, 3)]).split(net) == ([1, 2, 7], [3, 4, 5, 6])
    assert pf.Section("не полное", [(1, 3)]).split(net) is None
    with pytest.raises(ValueError):
        pf.Section("нет ветви", [(1, 6)]).split(net)


def test_section_flow_direction(net, reference):
    forward = pf.Section("a", [(1, 3)]).flow(reference)
    backward = pf.Section("b", [(3, 1)]).flow(reference)
    assert forward > 0 and backward < 0
    assert forward + backward == pytest.approx(reference.branch_table().loc[1, "dP, МВт"])


def test_weighting_finds_limit(net):
    sections = [pf.Section("КС1", [(1, 3), (2, 3)]), pf.Section("КС2", [(4, 6), (5, 6)])]
    trajectory = pf.Trajectory("ВИР", dP_load={6: 1})
    weighting = pf.weigh(net, trajectory, sections, step=10, min_step=0.05)
    t_limit = weighting.limit["t"]
    assert 50 < t_limit < 1000
    assert weighting.points["КС2"].is_monotonic_increasing
    # чуть дальше предела режим не рассчитывается
    beyond = pf.solve(trajectory.apply(net, t_limit + 1.0), U0=weighting.limit_result.U)
    assert not beyond.converged or np.abs(beyond.U).min() < 0.5 * net.U_nom.min()


# --- чтение трёх CSV из RastrWin3 ------------------------------------------


def test_actual_generation_matches_regulated(net, net_actual, reference):
    """С фактической генерацией из RastrWin3 режим тот же, что с АРВ:
    генераторы выходят на заданное напряжение, мощность БУ совпадает."""
    assert len(net_actual.pv_idx) == 0
    for name in pf.METHODS:
        result = pf.solve(net_actual, name)
        assert result.converged, name
        assert np.allclose(result.U, reference.U, atol=0.01), name
    slack = report.slack_check(pf.solve(net_actual))
    assert abs(slack["ΔP, МВт"]).max() < 0.05 and abs(slack["ΔQ, Мвар"]).max() < 0.05


def test_rastr_sign_convention(net):
    """В файлах — знаки RastrWin3 (линии B < 0, трансформаторы B > 0, БСК Bш < 0);
    в расчёте — аналитические (ёмкостная +, индуктивная −)."""
    branches = net.branches.set_index("name")
    assert branches.loc["Л-1", "b"] == 264 and branches.loc["АТ-1", "b"] == -18.9
    assert net.nodes.set_index("ny").loc[4, "bsh"] == 2066


def _write(path, text, encoding="utf-8"):
    path.write_bytes(text.encode(encoding))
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
    assert net.S_load_nom[1] == 20 + 10j               # нагрузки узла просуммированы
    rastr = report.rastr_results(net)
    assert rastr.loc["Л-1", "I"] == 113 and rastr.loc["Л-1", "U"] == 115
    assert np.isclose(rastr.loc["Нагрузка 2 (ПС)", "U"], 110.5)
    assert pf.solve(net).converged


def test_read_semicolon_decimal_comma(tmp_path):
    _write(tmp_path / "nodes.csv",
           "\ufeffО;Тип;Номер;U_ном;P_н;Q_н;V_зд\n0;База;1;10,5;;;10,5\n0;Нагр;2;10;1,5;0,7;\n")
    _write(tmp_path / "branches.csv", "О;Тип;N_нач;N_кон;R;X;B;Кт/r\n0;ЛЭП;1;2;0,5;0,8;;\n")
    net = pf.load_scheme(tmp_path)                    # без loads.csv — нагрузка из узлов
    assert net.U_nom[0] == 10.5 and net.S_load_nom[1] == 1.5 + 0.7j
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
    results = {name: pf.solve(net_actual, name) for name in pf.METHODS}
    accuracy = report.accuracy_summary(results, rastr)
    assert (accuracy["max|ΔU, кВ|"] < 0.01).all()
    assert (accuracy["max|ΔP, МВт|"] < 0.01).all() and (accuracy["max|ΔQ, Мвар|"] < 0.02).all()
    assert (accuracy["max|ΔI, А|"] < 0.6).all()                 # I max округлён до 1 А
    deviations = report.deviation_table(results, rastr)
    assert set(deviations.columns.get_level_values(0)) == set(pf.METHODS)


def test_node_and_flow_comparison(net_actual):
    result = pf.solve(net_actual)
    nodes = report.node_comparison({"Ньютон": result})
    assert nodes[("Ньютон", "ΔU, кВ")].abs().max() < 0.01
    assert nodes[("Ньютон", "Δδ, град")].abs().max() < 0.01
    flows = report.flow_comparison(result)
    for column in ("Pнач, МВт", "Qнач, Мвар", "Pкон, МВт", "Qкон, Мвар"):
        assert flows[(column, "Δ")].abs().max() < 0.01, column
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
    assert net.S_load_nom[2] == 40 + 19j and net.nodes["nsx"].iloc[2] == 1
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


def test_read_export_with_field_codes(tmp_path):
    """Выгрузка с заголовками-кодами полей: «;», десятичная точка,
    полная точность, cp1251, CRLF, тип узла и ветви текстом."""
    _write(tmp_path / "nodes.csv",
           "sta;tip;ny;name;uhom;pg;qg;vzd;qmin;qmax;gsh;bsh;vras;delta\r\n"
           "0;База;8;;110;2.176;-15.111;115;-10000;10000;0;0;115;0\r\n"
           "0;Ген;1;;10;30;10.2;10.5;-25;65;0;0;10.5;4.1\r\n"
           "0;Нагр;2;;110;0;0;0;0;0;0;-150;112.3;-1.2\r\n"
           "1;Нагр;9;;110;0;0;0;0;0;0;0;0;0\r\n", "cp1251")
    _write(tmp_path / "branches.csv",
           "sta;tip;ip;iq;np;name;r;x;g;b;ktr;pl_ip;ql_ip;pl_iq;ql_iq;ib;ie\r\n"
           "0;ЛЭП;8;2;0; - ;5;20;0;-100;0;-41.2;-20.1;-40.8;-22.3;233.4;233.9\r\n"
           "0;Тр-р;2;1;0; - ;1;40;0;10;0.0867768595;30.1;9.9;30;10.2;160.2;1750.3\r\n"
           "1;ЛЭП;8;9;0; - ;5;20;0;-100;0;0;0;0;0;0;0\r\n", "cp1251")
    _write(tmp_path / "loads.csv", "ny;name;pn;qn;nsx\r\n2;;40;19;1\r\n", "cp1251")
    net = pf.load_scheme(tmp_path)
    assert list(net.nodes["ny"]) == [8, 1, 2]                    # отключённый узел 9 исключён
    assert len(net.branches) == 2                               # и ветвь к нему тоже
    assert net.branches["ktr"].iloc[1] == pytest.approx(0.0867768595)   # полная точность
    assert net.nodes["vzd"].iloc[2] == 110                      # vzd = 0 → Uном
    assert net.branches["p_ip_rastr"].iloc[0] == pytest.approx(41.2)   # знак RastrWin3 перевёрнут
    assert report.rastr_results(net).attrs["current"] == "start"      # есть ib — ток начала
    assert pf.solve(net).converged


def test_warn_admittances_in_siemens(tmp_path):
    """Проводимости, выгруженные в См (Z(...) в макросе), а не в мкСм — предупреждение."""
    _write(tmp_path / "nodes.csv",
           "sta;tip;ny;uhom;vzd;bsh\r\n0;База;1;110;115;0\r\n0;Нагр;2;10;0;-0.2721\r\n", "cp1251")
    _write(tmp_path / "branches.csv",
           "sta;tip;ip;iq;r;x;b;ktr\r\n0;ЛЭП;1;2;5;20;-0.0001;0\r\n", "cp1251")
    with pytest.warns(UserWarning, match="в См"):
        pf.load_scheme(tmp_path)


def test_disconnected_branch(net):
    """Отключённая ветвь (sta = 1) не входит в матрицу Y; если узел остался без
    связи с базисным — он исключается с предупреждением, как в RastrWin3."""
    nodes, branches = net.source_tables()
    without_line = pf.build_network(nodes, branches[~((branches["ip"] == 1) & (branches["iq"] == 3))])
    i, j = without_line.node_index(1), without_line.node_index(3)
    assert without_line.Y[i, j] == 0 and pf.solve(without_line).converged
    without_transformer = branches[~((branches["ip"] == 2) & (branches["iq"] == 7))]  # отрезает Г-7
    with pytest.warns(UserWarning, match=r"Узлы \[7\]"):
        islanded = pf.build_network(nodes, without_transformer)
    assert 7 not in islanded.nodes["ny"].tolist()
    assert pf.solve(islanded).converged
