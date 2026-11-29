"""Итерационные методы решения уравнений узловых напряжений.

    Y · U = conj(S) / conj(U)

Методы:
    gauss          — метод простой итерации (Гаусса, «по Якоби»);
    gauss_seidel   — метод Зейделя (новые значения используются сразу);
    inverse_matrix — метод обратной матрицы (Z = Y⁻¹ нагрузочных узлов);
    newton         — метод Ньютона–Рафсона в полярных координатах.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

from .network import Network, _branch_admittances


@dataclass
class PowerFlowResult:
    network: Network
    U: np.ndarray                 # комплексные напряжения узлов, кВ
    converged: bool
    iterations: int
    method: str
    history: list[float] = field(default_factory=list)
    """Невязка на каждой итерации: max|ΔU|, кВ (методы Гаусса)
    или max небаланс мощности, МВА (метод Ньютона)."""

    @property
    def S(self) -> np.ndarray:
        """Расчётные мощности, втекающие в сеть из узлов, МВА."""
        return self.U * np.conj(self.network.Y @ self.U)

    def node_table(self) -> pd.DataFrame:
        net = self.network
        S = self.S
        return pd.DataFrame({
            "ny": net.nodes["ny"].to_numpy(),
            "tip": net.nodes["tip"].to_numpy(),
            "U, кВ": np.abs(self.U),
            "δ, град": np.rad2deg(np.angle(self.U)),
            "P, МВт": S.real,
            "Q, Мвар": S.imag,
        }).set_index("ny")

    def branch_table(self) -> pd.DataFrame:
        """Перетоки мощности в начале и конце ветвей и потери."""
        U = self.U
        rows = []
        for br in self.network.branches.itertuples():
            y, ysh, kt = _branch_admittances(br)
            Ui, Uj = U[br.i], U[br.j]
            if kt == 0:
                Ii = y * (Ui - Uj) + ysh / 2 * Ui
                Ij = y * (Uj - Ui) + ysh / 2 * Uj
            else:
                Ii = (y + ysh) * Ui - y / kt * Uj
                Ij = y / abs(kt) ** 2 * Uj - y / np.conj(kt) * Ui
            Sij, Sji = Ui * np.conj(Ii), Uj * np.conj(Ij)
            rows.append({
                "ip": br.ip, "iq": br.iq,
                "Pнач, МВт": Sij.real, "Qнач, Мвар": Sij.imag,
                "Pкон, МВт": -Sji.real, "Qкон, Мвар": -Sji.imag,
                "dP, МВт": (Sij + Sji).real, "dQ, Мвар": (Sij + Sji).imag,
                "I, А": abs(Ii) / np.sqrt(3) * 1e3,
            })
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        status = "сошёлся" if self.converged else "НЕ сошёлся"
        return f"{self.method}: {status} за {self.iterations} итераций"


def _check(net: Network, method: str) -> None:
    if net.n == 0:
        raise ValueError("Пустая схема")


def _update_pv_q(net: Network, U: np.ndarray, S: np.ndarray, k: int | None = None) -> None:
    """Пересчёт реактивной мощности pv-узлов по текущему приближению."""
    idx = net.pv if k is None else [k]
    for i in idx:
        S[i] = S[i].real + 1j * (U[i] * np.conj(net.Y[i] @ U)).imag


def _fix_pv_magnitude(net: Network, U: np.ndarray) -> None:
    pv = net.pv
    U[pv] = net.nodes["vzd"].to_numpy()[pv] * U[pv] / np.abs(U[pv])


def gauss(net: Network, tol: float = 1e-4, max_iter: int = 1000,
          U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод простой итерации (Гаусса):

        U_i^(k+1) = [ conj(S_i)/conj(U_i^(k)) − Σ_{j≠i} Y_ij·U_j^(k) ] / Y_ii

    Все узлы пересчитываются по значениям предыдущей итерации.
    Критерий окончания: max|U^(k+1) − U^(k)| < tol, кВ.
    """
    _check(net, "gauss")
    Y = net.Y
    U = (net.U0 if U0 is None else U0).astype(complex).copy()
    S = net.S.copy()
    free = np.concatenate([net.pq, net.pv])
    diag = np.diag(Y)
    history = []
    for k in range(1, max_iter + 1):
        _update_pv_q(net, U, S)
        U_new = U.copy()
        I = np.conj(S[free]) / np.conj(U[free])
        U_new[free] = (I - Y[free] @ U + diag[free] * U[free]) / diag[free]
        _fix_pv_magnitude(net, U_new)
        dU = np.max(np.abs(U_new - U), initial=0.0)
        history.append(dU)
        U = U_new
        if dU < tol:
            return PowerFlowResult(net, U, True, k, "Метод Гаусса", history)
    return PowerFlowResult(net, U, False, max_iter, "Метод Гаусса", history)


def gauss_seidel(net: Network, tol: float = 1e-4, max_iter: int = 1000,
                 U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Зейделя: как метод Гаусса, но уточнённое напряжение узла
    сразу используется при расчёте следующих узлов той же итерации."""
    _check(net, "gauss_seidel")
    Y = net.Y
    U = (net.U0 if U0 is None else U0).astype(complex).copy()
    S = net.S.copy()
    is_pv = np.zeros(net.n, bool)
    is_pv[net.pv] = True
    vzd = net.nodes["vzd"].to_numpy()
    free = np.sort(np.concatenate([net.pq, net.pv]))
    history = []
    for k in range(1, max_iter + 1):
        dU = 0.0
        for i in free:
            if is_pv[i]:
                _update_pv_q(net, U, S, i)
            old = U[i]
            new = (np.conj(S[i]) / np.conj(old) - Y[i] @ U + Y[i, i] * old) / Y[i, i]
            if is_pv[i]:
                new = vzd[i] * new / abs(new)
            U[i] = new
            dU = max(dU, abs(new - old))
        history.append(dU)
        if dU < tol:
            return PowerFlowResult(net, U, True, k, "Метод Зейделя", history)
    return PowerFlowResult(net, U, False, max_iter, "Метод Зейделя", history)


def inverse_matrix(net: Network, tol: float = 1e-4, max_iter: int = 1000,
                   U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод обратной матрицы (Z-метод):

        U_n^(k+1) = Y_nn⁻¹ · [ conj(S_n)/conj(U_n^(k)) − Y_nб · U_б ]

    где n — небалансирующие узлы, б — балансирующие. Вместо явного
    обращения используется однократное LU-разложение Y_nn.
    """
    _check(net, "inverse_matrix")
    Y = net.Y
    U = (net.U0 if U0 is None else U0).astype(complex).copy()
    S = net.S.copy()
    free = np.concatenate([net.pq, net.pv])
    s = net.slack
    lu = lu_factor(Y[np.ix_(free, free)])
    Ib = Y[np.ix_(free, s)] @ U[s]
    history = []
    for k in range(1, max_iter + 1):
        _update_pv_q(net, U, S)
        U_new = U.copy()
        U_new[free] = lu_solve(lu, np.conj(S[free]) / np.conj(U[free]) - Ib)
        _fix_pv_magnitude(net, U_new)
        dU = np.max(np.abs(U_new - U), initial=0.0)
        history.append(dU)
        U = U_new
        if dU < tol:
            return PowerFlowResult(net, U, True, k, "Метод обратной матрицы", history)
    return PowerFlowResult(net, U, False, max_iter, "Метод обратной матрицы", history)


def newton(net: Network, tol: float = 1e-4, max_iter: int = 50,
           U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Ньютона–Рафсона в полярных координатах.

    Неизвестные: углы δ всех небалансирующих узлов и модули U нагрузочных.
    Критерий окончания: максимальный небаланс P, Q < tol, МВА.
    """
    _check(net, "newton")
    Y = net.Y
    U = (net.U0 if U0 is None else U0).astype(complex).copy()
    pq, pvpq = net.pq, np.concatenate([net.pv, net.pq])
    n1 = len(pvpq)
    Va, Vm = np.angle(U), np.abs(U)
    history = []

    def mismatch(U):
        dS = U * np.conj(Y @ U) - net.S
        return np.concatenate([dS[pvpq].real, dS[pq].imag])

    F = mismatch(U)
    for k in range(0, max_iter + 1):
        err = np.max(np.abs(F), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, U, True, k, "Метод Ньютона", history)
        if k == max_iter:
            break
        # Матрица Якоби: производные S по углам и модулям напряжений
        I = Y @ U
        dU_norm = U / np.abs(U)
        dS_dVm = np.diag(U) @ np.conj(Y * dU_norm) + np.diag(np.conj(I) * dU_norm)
        dS_dVa = 1j * np.diag(U) @ np.conj(np.diag(I) - Y * U)
        J = np.block([
            [dS_dVa[np.ix_(pvpq, pvpq)].real, dS_dVm[np.ix_(pvpq, pq)].real],
            [dS_dVa[np.ix_(pq, pvpq)].imag, dS_dVm[np.ix_(pq, pq)].imag],
        ])
        dx = np.linalg.solve(J, -F)
        Va[pvpq] += dx[:n1]
        Vm[pq] += dx[n1:]
        U = Vm * np.exp(1j * Va)
        F = mismatch(U)
    return PowerFlowResult(net, U, False, max_iter, "Метод Ньютона", history)


METHODS = {
    "gauss": gauss,
    "gauss_seidel": gauss_seidel,
    "inverse_matrix": inverse_matrix,
    "newton": newton,
}
