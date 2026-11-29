"""Итерационные методы решения уравнений установившегося режима (УУР).

    Y · U = conj(S(U)) / conj(U)

S(U) — задающие мощности узлов; зависят от напряжения через СХН нагрузки.

Методы (алгоритмы с пояснениями — docs/methods.md):
    gauss               — метод простой итерации (Гаусса);
    gauss_seidel        — метод Зейделя;
    inverse_matrix      — метод обратной матрицы;
    newton              — метод Ньютона–Рафсона (полярные координаты);
    gradient            — градиентный метод (наискорейший спуск);
    levenberg_marquardt — метод Левенберга–Марквардта.

solve() — запуск любого метода с учётом пределов реактивной мощности
генераторов (генератор с АРВ, вышедший на предел по Q, становится pq-узлом).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import lu_factor, lu_solve

from .network import Network, _branch_admittances, build_network, is_transformer


@dataclass
class PowerFlowResult:
    network: Network
    U: np.ndarray                 # комплексные напряжения узлов, кВ
    converged: bool
    iterations: int
    method: str
    history: list[float] = field(default_factory=list)
    """Невязка на каждой итерации: max|ΔU|, кВ (методы Гаусса, Зейделя,
    обратной матрицы) или max небаланс мощности, МВА (остальные)."""
    q_limited: list[int] = field(default_factory=list)
    """Номера генераторных узлов, переведённых в pq из-за предела по Q."""

    # --- мощности узлов -------------------------------------------------------

    @property
    def S(self) -> np.ndarray:
        """Расчётные мощности, втекающие в сеть из узлов (включая шунты), МВА."""
        return self.U * np.conj(self.network.Y @ self.U)

    @property
    def S_load(self) -> np.ndarray:
        """Мощность нагрузки узлов при расчётных напряжениях (с учётом СХН)."""
        return self.network.load(np.abs(self.U))

    @property
    def S_gen(self) -> np.ndarray:
        """Мощность генерации узлов: инъекция в сеть + нагрузка
        (для pq-узлов — заданная генерация, без численной погрешности)."""
        Sg = self.S + self.S_load
        pq = self.network.pq
        Sg[pq] = self.network.Sg[pq]
        return Sg

    @property
    def Q_shunt(self) -> np.ndarray:
        """Реактивная мощность, выдаваемая шунтами узлов (БСК > 0, реактор < 0), Мвар."""
        bsh = self.network.nodes["bsh"].to_numpy() * 1e-6
        return np.abs(self.U) ** 2 * bsh

    def node_table(self) -> pd.DataFrame:
        net = self.network
        Sg, Sl = self.S_gen, self.S_load
        return pd.DataFrame({
            "ny": net.nodes["ny"].to_numpy(),
            "Название": net.nodes["name"].to_numpy(),
            "Тип": net.nodes["tip"].to_numpy(),
            "U, кВ": np.abs(self.U),
            "δ, град": np.rad2deg(np.angle(self.U)),
            "Pг, МВт": Sg.real,
            "Qг, Мвар": Sg.imag,
            "Pн, МВт": Sl.real,
            "Qн, Мвар": Sl.imag,
            "Qш, Мвар": self.Q_shunt,
        }).set_index("ny")

    # --- ветви -----------------------------------------------------------------

    def branch_flows(self) -> list[dict]:
        """Токи и мощности по концам ветвей (комплексные величины)."""
        U = self.U
        out = []
        for br in self.network.branches.itertuples():
            y, ysh, kt = _branch_admittances(br)
            Ui, Uj = U[br.i], U[br.j]
            if kt == 0:
                Ii = y * (Ui - Uj) + ysh / 2 * Ui
                Ij = y * (Uj - Ui) + ysh / 2 * Uj
            else:
                Ii = (y + ysh) * Ui - y / kt * Uj
                Ij = y / abs(kt) ** 2 * Uj - y / np.conj(kt) * Ui
            out.append({"branch": br, "Ii": Ii, "Ij": Ij,
                        "Sij": Ui * np.conj(Ii), "Sji": Uj * np.conj(Ij)})
        return out

    def branch_table(self) -> pd.DataFrame:
        """Перетоки мощности в начале и конце ветвей, потери, токи."""
        rows = []
        for f in self.branch_flows():
            br, Sij, Sji = f["branch"], f["Sij"], f["Sji"]
            rows.append({
                "ip": br.ip, "iq": br.iq, "Название": br.name,
                "Тип": "Тр-р" if is_transformer(br) else "Линия",
                "Pнач, МВт": Sij.real, "Qнач, Мвар": Sij.imag,
                "Pкон, МВт": -Sji.real, "Qкон, Мвар": -Sji.imag,
                "dP, МВт": (Sij + Sji).real, "dQ, Мвар": (Sij + Sji).imag,
                # линейное U в кВ, S в МВА → I = |S|/(√3·U) в кА
                "Iнач, А": abs(f["Ii"]) / np.sqrt(3) * 1e3,
                "Iкон, А": abs(f["Ij"]) / np.sqrt(3) * 1e3,
            })
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        status = "сошёлся" if self.converged else "НЕ сошёлся"
        s = f"{self.method}: {status} за {self.iterations} итераций"
        if self.q_limited:
            s += f" (на пределе по Q: узлы {self.q_limited})"
        return s


# ---------------------------------------------------------------------------
# Методы, решающие уравнения в форме баланса токов
# (Гаусса, Зейделя, обратной матрицы)
# ---------------------------------------------------------------------------


def _start(net: Network, U0: np.ndarray | None) -> np.ndarray:
    if net.n == 0:
        raise ValueError("Пустая схема")
    return (net.U0 if U0 is None else U0).astype(complex).copy()


def _spec_with_pv_q(net: Network, U: np.ndarray) -> np.ndarray:
    """Задающие мощности при текущих U; для pv-узлов Q берётся из расчёта."""
    S = net.S_spec(np.abs(U))
    pv = net.pv
    S[pv] = S[pv].real + 1j * (U[pv] * np.conj(net.Y[pv] @ U)).imag
    return S


def _fix_pv_magnitude(net: Network, U: np.ndarray) -> None:
    pv = net.pv
    U[pv] = net.vzd[pv] * U[pv] / np.abs(U[pv])


def gauss(net: Network, tol: float = 1e-4, max_iter: int = 1000,
          U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод простой итерации (Гаусса):

        U_i^(k+1) = [ conj(S_i)/conj(U_i^(k)) − Σ_{j≠i} Y_ij·U_j^(k) ] / Y_ii

    Все узлы пересчитываются по значениям предыдущей итерации.
    Критерий окончания: max|U^(k+1) − U^(k)| < tol, кВ.
    """
    U = _start(net, U0)
    Y = net.Y
    free = np.concatenate([net.pq, net.pv])
    diag = np.diag(Y)
    history = []
    for k in range(1, max_iter + 1):
        S = _spec_with_pv_q(net, U)
        U_new = U.copy()
        I = np.conj(S[free]) / np.conj(U[free])
        U_new[free] = (I - Y[free] @ U + diag[free] * U[free]) / diag[free]
        _fix_pv_magnitude(net, U_new)
        dU = np.max(np.abs(U_new - U), initial=0.0)
        history.append(dU)
        U = U_new
        if dU < tol:
            return PowerFlowResult(net, U, True, k, "Метод Гаусса", history)
        if not np.isfinite(dU):
            break
    return PowerFlowResult(net, U, False, k, "Метод Гаусса", history)


def gauss_seidel(net: Network, tol: float = 1e-4, max_iter: int = 1000,
                 U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Зейделя: как метод Гаусса, но уточнённое напряжение узла
    сразу используется при расчёте следующих узлов той же итерации."""
    U = _start(net, U0)
    Y = net.Y
    is_pv = np.zeros(net.n, bool)
    is_pv[net.pv] = True
    free = np.sort(np.concatenate([net.pq, net.pv]))
    history = []
    for k in range(1, max_iter + 1):
        dU = 0.0
        for i in free:
            old = U[i]
            Si = net.S_spec(np.abs(U))[i]
            if is_pv[i]:
                Si = Si.real + 1j * (old * np.conj(Y[i] @ U)).imag
            new = (np.conj(Si) / np.conj(old) - Y[i] @ U + Y[i, i] * old) / Y[i, i]
            if is_pv[i]:
                new = net.vzd[i] * new / abs(new)
            U[i] = new
            dU = max(dU, abs(new - old))
        history.append(dU)
        if dU < tol:
            return PowerFlowResult(net, U, True, k, "Метод Зейделя", history)
        if not np.isfinite(dU):
            break
    return PowerFlowResult(net, U, False, k, "Метод Зейделя", history)


def inverse_matrix(net: Network, tol: float = 1e-4, max_iter: int = 1000,
                   U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод обратной матрицы (Z-метод):

        U_n^(k+1) = Y_nn⁻¹ · [ conj(S_n)/conj(U_n^(k)) − Y_nб · U_б ]

    где n — небалансирующие узлы, б — базисно-балансирующие. Вместо явного
    обращения используется однократное LU-разложение Y_nn.

    Генераторные (pv) узлы: Q генератора уточняется по отклонению модуля
    напряжения от заданного через собственное сопротивление узла Z_ii:

        Q_i ← Q_i + U_зад,i · (U_зад,i − |U_i|) / Im(Z_ii)

    Критерий окончания: max|ΔU| < tol и |U_зад − |U|| < tol для pv-узлов.
    """
    U = _start(net, U0)
    Y = net.Y
    free = np.concatenate([net.pq, net.pv])
    s = net.slack
    lu = lu_factor(Y[np.ix_(free, free)])
    Ib = Y[np.ix_(free, s)] @ U[s]
    pv = net.pv
    pos = np.arange(len(net.pq), len(free))      # места pv-узлов в векторе free
    E = np.zeros((len(free), len(pos)))
    E[pos, np.arange(len(pos))] = 1
    X_pv = lu_solve(lu, E)[pos, np.arange(len(pos))].imag   # Im(Z_ii) pv-узлов
    Q_pv = (U[pv] * np.conj(Y[pv] @ U)).imag + net.load(np.abs(U))[pv].imag
    history = []
    for k in range(1, max_iter + 1):
        S = net.S_spec(np.abs(U))
        S[pv] = S[pv].real + 1j * (Q_pv - net.load(np.abs(U))[pv].imag)
        rhs = np.conj(S[free]) / np.conj(U[free]) - Ib
        if not np.all(np.isfinite(rhs)):        # процесс разошёлся
            break
        U_new = U.copy()
        U_new[free] = lu_solve(lu, rhs)
        dV = net.vzd[pv] - np.abs(U_new[pv])
        Q_pv = Q_pv + net.vzd[pv] * dV / X_pv
        dU = max(np.max(np.abs(U_new - U), initial=0.0), np.max(np.abs(dV), initial=0.0))
        history.append(dU)
        U = U_new
        if dU < tol:
            return PowerFlowResult(net, U, True, k, "Метод обратной матрицы", history)
        if not np.isfinite(dU):
            break
    return PowerFlowResult(net, U, False, k, "Метод обратной матрицы", history)


# ---------------------------------------------------------------------------
# Методы, основанные на небалансах мощности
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
        U = _start(net, U0)
        self.Va, self.Vm = np.angle(U), np.abs(U)
        # Номинальные напряжения — для перехода к относительным единицам U/Uном
        self.unom = net.unom[self.pq]

    @property
    def U(self) -> np.ndarray:
        return self.Vm * np.exp(1j * self.Va)

    def apply(self, dx: np.ndarray) -> None:
        """x ← x + Δx (Δx: поправки углов, рад, и модулей напряжений, кВ)."""
        self.Va[self.pvpq] += dx[:self.n1]
        self.Vm[self.pq] += dx[self.n1:]

    def mismatch(self) -> np.ndarray:
        """Вектор небалансов w = S_расч − S_зад(U), МВт / Мвар."""
        U = self.U
        dS = U * np.conj(self.net.Y @ U) - self.net.S_spec(self.Vm)
        return np.concatenate([dS[self.pvpq].real, dS[self.pq].imag])

    def jacobian(self) -> np.ndarray:
        """Матрица Якоби J = ∂w/∂x:

            | ∂P/∂δ  ∂P/∂U |
            | ∂Q/∂δ  ∂Q/∂U |

        С учётом СХН из диагонали ∂/∂U вычитается производная мощности
        нагрузки по напряжению.
        """
        Y, U = self.net.Y, self.U
        I = Y @ U
        U_dir = U / np.abs(U)
        dS_dVm = np.diag(U) @ np.conj(Y * U_dir) + np.diag(np.conj(I) * U_dir)
        dS_dVm -= np.diag(self.net.dS_spec_dVm(self.Vm))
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
        try:
            dx = np.linalg.solve(st.jacobian(), -w)
        except np.linalg.LinAlgError:          # вырожденная матрица Якоби
            break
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
        if k == max_iter or not np.isfinite(err):
            break
        Jz = st.jacobian() * D          # якобиан по относительным переменным z
        g = Jz.T @ w                    # градиент Φ
        Jg = Jz @ g
        if not Jg @ Jg > 0:
            break
        h = (g @ g) / (Jg @ Jg)         # оптимальная длина шага
        st.apply(-h * g * D)            # шаг по антиградиенту, обратно в кВ
        w = st.mismatch()
    return PowerFlowResult(net, st.U, False, k, "Градиентный метод", history)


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


METHODS: dict[str, Callable[..., PowerFlowResult]] = {
    "gauss": gauss,
    "gauss_seidel": gauss_seidel,
    "inverse_matrix": inverse_matrix,
    "newton": newton,
    "gradient": gradient,
    "levenberg_marquardt": levenberg_marquardt,
}


# ---------------------------------------------------------------------------
# Учёт пределов реактивной мощности генераторов (АРВ)
# ---------------------------------------------------------------------------


def solve(net: Network, method: str | Callable[..., PowerFlowResult] = "newton",
          q_limits: bool = True, max_switches: int = 20,
          U0: np.ndarray | None = None, **kwargs) -> PowerFlowResult:
    """Расчёт режима выбранным методом с учётом пределов Q генераторов.

    Генератор с АРВ поддерживает заданное напряжение (pv-узел), пока его
    реактивная мощность в пределах [qmin, qmax]. Если предел нарушен,
    узел переводится в pq с Qг = qmin или qmax, и расчёт повторяется
    из найденной точки. Обратный переход (pq → pv) не моделируется.
    """
    f = METHODS[method] if isinstance(method, str) else method
    res = f(net, U0=U0, **kwargs)
    limited: list[int] = []
    for _ in range(max_switches):
        if not (q_limits and res.converged):
            break
        cur = res.network
        Qg = res.S_gen.imag
        qmin = cur.nodes["qmin"].to_numpy(dtype=float)
        qmax = cur.nodes["qmax"].to_numpy(dtype=float)
        viol = [i for i in cur.pv if not (qmin[i] - 1e-6 <= Qg[i] <= qmax[i] + 1e-6)]
        if not viol:
            break
        nodes, branches = cur.source_tables()
        for i in viol:
            nodes.loc[i, "tip"] = "pq"
            nodes.loc[i, "qg"] = qmin[i] if Qg[i] < qmin[i] else qmax[i]
            limited.append(int(nodes.loc[i, "ny"]))
        res = f(build_network(nodes, branches), U0=res.U, **kwargs)
    res.q_limited = limited
    return res
