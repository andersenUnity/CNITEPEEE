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


# ---------------------------------------------------------------------------
# Методы, основанные на минимизации небалансов мощности
# (Ньютон, градиентный, Левенберг–Марквардт)
#
# Вектор неизвестных x = [δ_i (i ∈ pv, pq);  U_i (i ∈ pq)]
# Вектор небалансов  w(x) = [P_i(x) − P_i зад (i ∈ pv, pq);  Q_i(x) − Q_i зад (i ∈ pq)]
# Матрица Якоби      J = ∂w/∂x
# Целевая функция    Φ(x) = ½·Σ w_i² = ½·wᵀw
# ---------------------------------------------------------------------------


class _PolarState:
    """Неизвестные режима в полярных координатах и связанные с ними величины."""

    def __init__(self, net: Network, U0: np.ndarray | None):
        self.net = net
        self.pq = net.pq
        self.pvpq = np.concatenate([net.pv, net.pq])
        self.n1 = len(self.pvpq)
        U = (net.U0 if U0 is None else U0).astype(complex)
        self.Va, self.Vm = np.angle(U), np.abs(U)
        # Номинальные напряжения — для перехода к относительным единицам U/Uном
        self.unom = net.nodes["unom"].to_numpy(dtype=float)[self.pq]

    @property
    def U(self) -> np.ndarray:
        return self.Vm * np.exp(1j * self.Va)

    def apply(self, dx: np.ndarray) -> None:
        """x ← x + Δx (Δx: поправки углов, рад, и модулей напряжений, кВ)."""
        self.Va[self.pvpq] += dx[:self.n1]
        self.Vm[self.pq] += dx[self.n1:]

    def mismatch(self, U: np.ndarray | None = None) -> np.ndarray:
        """Вектор небалансов w = S_расч − S_зад, МВт / Мвар."""
        U = self.U if U is None else U
        dS = U * np.conj(self.net.Y @ U) - self.net.S
        return np.concatenate([dS[self.pvpq].real, dS[self.pq].imag])

    def jacobian(self) -> np.ndarray:
        """Матрица Якоби J = ∂w/∂x:

            | ∂P/∂δ  ∂P/∂U |
            | ∂Q/∂δ  ∂Q/∂U |
        """
        Y, U = self.net.Y, self.U
        I = Y @ U
        U_dir = U / np.abs(U)
        dS_dVm = np.diag(U) @ np.conj(Y * U_dir) + np.diag(np.conj(I) * U_dir)
        dS_dVa = 1j * np.diag(U) @ np.conj(np.diag(I) - Y * U)
        pvpq, pq = self.pvpq, self.pq
        return np.block([
            [dS_dVa[np.ix_(pvpq, pvpq)].real, dS_dVm[np.ix_(pvpq, pq)].real],
            [dS_dVa[np.ix_(pq, pvpq)].imag, dS_dVm[np.ix_(pq, pq)].imag],
        ])

    def scale(self) -> np.ndarray:
        """Масштабы неизвестных: 1 для углов (рад), Uном для модулей (кВ).
        Переход к z = x / scale делает переменные соизмеримыми (о.е.)."""
        return np.concatenate([np.ones(self.n1), self.unom])


def newton(net: Network, tol: float = 1e-4, max_iter: int = 50,
           U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Ньютона–Рафсона (полярные координаты).

    На каждой итерации нелинейные уравнения небалансов линеаризуются
    в текущей точке и решается линейная система

        J(x_k) · Δx = −w(x_k),     x_{k+1} = x_k + Δx.

    Критерий окончания: max|w| < tol, МВА. Подробно — docs/methods.md.
    """
    st = _PolarState(net, U0)
    history = []
    w = st.mismatch()
    for k in range(max_iter + 1):
        err = np.max(np.abs(w), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, st.U, True, k, "Метод Ньютона", history)
        if k == max_iter or not err < 1e10:   # процесс расходится
            break
        dx = np.linalg.solve(st.jacobian(), -w)
        st.apply(dx)
        w = st.mismatch()
    return PowerFlowResult(net, st.U, False, k, "Метод Ньютона", history)


def gradient(net: Network, tol: float = 1e-4, max_iter: int = 20000,
             U0: np.ndarray | None = None) -> PowerFlowResult:
    """Градиентный метод (метод наискорейшего спуска, движение по антиградиенту).

    Режим ищется как минимум функции Φ(x) = ½·wᵀw. Её градиент
    g = ∇Φ = Jᵀ·w. Шаг делается в сторону антиградиента:

        x_{k+1} = x_k − h_k · g_k,
        h_k = (gᵀg) / ((J·g)ᵀ(J·g))   — оптимальный шаг (наискорейший спуск).

    Расчёт ведётся в относительных переменных (δ, U/Uном), иначе
    производные по углам и по модулям отличаются на порядки и метод
    почти не движется. Сходится медленно (линейно), зато не требует
    решения системы линейных уравнений.
    """
    st = _PolarState(net, U0)
    D = st.scale()
    history = []
    w = st.mismatch()
    for k in range(max_iter + 1):
        err = np.max(np.abs(w), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, st.U, True, k, "Градиентный метод", history)
        if k == max_iter:
            break
        Jz = st.jacobian() * D          # якобиан по относительным переменным z
        g = Jz.T @ w                    # градиент Φ
        Jg = Jz @ g
        h = (g @ g) / (Jg @ Jg)         # оптимальная длина шага
        st.apply(-h * g * D)            # шаг по антиградиенту, обратно в кВ
        w = st.mismatch()
    return PowerFlowResult(net, st.U, False, max_iter, "Градиентный метод", history)


def levenberg_marquardt(net: Network, tol: float = 1e-4, max_iter: int = 100,
                        U0: np.ndarray | None = None, lam: float = 1e-3,
                        nu: float = 10.0) -> PowerFlowResult:
    """Метод Левенберга–Марквардта.

    Шаг находится из системы

        (JᵀJ + λ·diag(JᵀJ)) · Δx = −Jᵀw.

    При малом λ это шаг метода Ньютона (Гаусса–Ньютона), при большом —
    короткий шаг по антиградиенту. Если Φ уменьшилась — шаг принимается,
    λ уменьшается в ν раз; иначе шаг отбрасывается, λ увеличивается в ν раз.
    """
    st = _PolarState(net, U0)
    history = []
    w = st.mismatch()
    phi = 0.5 * w @ w
    for k in range(max_iter + 1):
        err = np.max(np.abs(w), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, st.U, True, k, "Метод Левенберга–Марквардта", history)
        if k == max_iter:
            break
        J = st.jacobian()
        A, g = J.T @ J, J.T @ w
        dA = np.diag(np.diag(A))
        for _ in range(50):             # подбор λ, пока Φ не уменьшится
            dx = np.linalg.solve(A + lam * dA, -g)
            Va, Vm = st.Va.copy(), st.Vm.copy()
            st.apply(dx)
            w_new = st.mismatch()
            phi_new = 0.5 * w_new @ w_new
            if phi_new < phi:
                lam /= nu
                w, phi = w_new, phi_new
                break
            st.Va, st.Vm = Va, Vm       # откат шага
            lam *= nu
        else:
            break                        # не удалось уменьшить Φ
    return PowerFlowResult(net, st.U, False, k, "Метод Левенберга–Марквардта", history)


METHODS = {
    "gauss": gauss,
    "gauss_seidel": gauss_seidel,
    "inverse_matrix": inverse_matrix,
    "newton": newton,
    "gradient": gradient,
    "levenberg_marquardt": levenberg_marquardt,
}
