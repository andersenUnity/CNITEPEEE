"""Расчётное ядро core.py: только массивы numpy, без схемы и классов."""

import runpy
from pathlib import Path

import numpy as np
import pytest

import powerflow as pf
from powerflow import core
from powerflow.io import EXAMPLE_SCHEME


@pytest.mark.parametrize("name", list(core.METHODS))
def test_core_matches_network_solver(name):
    """Ядро на голых массивах даёт то же, что расчёт по схеме (с СХН и PV-узлами)."""
    net = pf.load_scheme(EXAMPLE_SCHEME, generation="regulated")
    options = {"U_nom": net.U_nom} if name == "gradient" else {}
    U, converged, iterations, history = core.METHODS[name](
        net.Y, net.S_specified, net.U0, net.pv_idx, net.pq_idx,
        dS_dU=net.dS_specified_dU, **options)
    result = pf.METHODS[name](net)
    assert converged and result.converged
    assert iterations == result.iterations
    assert np.array_equal(U, result.U)


def test_core_with_plain_arrays():
    """Матрицы, записанные вручную; S — обычный массив (без СХН); индексы — списки."""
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
    U, converged, _, history = core.newton(Y, S, U0, pv=[1], pq=[2], tol=1e-9)
    assert converged and history[-1] < 1e-9
    assert np.isclose(abs(U[1]), 112) and abs(U[0]) == 115      # заданные напряжения
    S_nodes = core.node_powers(Y, U)
    assert np.isclose(S_nodes[1].real, 40) and np.isclose(S_nodes[2], S[2])
    for name in ("gradient", "levenberg_marquardt"):
        U_other, ok, _, _ = core.METHODS[name](Y, S, U0, [1], [2], tol=1e-7)
        assert ok and np.allclose(U_other, U, atol=1e-4), name


def test_manual_matrices_example_runs(capsys):
    root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(root / "examples" / "manual_matrices.py"))
    assert capsys.readouterr().out.count("сошёлся: True") == 3


def test_lab01_manual_variant(capsys):
    """Вариант 2 задания 1: матрицы вручную — все три метода сходятся,
    результат совпадает с RastrWin3 и с расчётом по CSV."""
    root = Path(__file__).resolve().parents[1]
    namespace = runpy.run_path(str(root / "lab01" / "manual" / "main.py"))
    output = capsys.readouterr().out
    assert output.count("сошёлся за") == 3 and "НЕ сошёлся" not in output
    assert namespace["max_dU"] < 0.001
    assert abs(namespace["imbalance"]) < 1e-6
