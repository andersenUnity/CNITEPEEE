"""Итерационные методы решения уравнений установившегося режима (УУР)
в форме баланса мощностей:

    f(x) = S_расч(x) − S_зад(U) = 0,

f — вектор невязок (небалансов мощности), x — углы и модули напряжений;
S_зад зависит от напряжения через СХН нагрузки.

Методы (алгоритмы с пояснениями — docs/methods.md):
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

from .network import Network, _branch_admittances, build_network, is_transformer


@dataclass
class PowerFlowResult:
    network: Network
    U: np.ndarray                 # комплексные напряжения узлов, кВ
    converged: bool
    iterations: int
    method: str
    history: list[float] = field(default_factory=list)
    """Невязка на каждой итерации: max|f_i|, МВА."""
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


EPS = 1e-3
"""Точность расчёта ε по умолчанию: max|f_i| < ε, МВА."""


def _start(net: Network, U0: np.ndarray | None) -> np.ndarray:
    if net.n == 0:
        raise ValueError("Пустая схема")
    return (net.U0 if U0 is None else U0).astype(complex).copy()


# ---------------------------------------------------------------------------
# Методы расчёта (Ньютон, градиентный, Левенберг–Марквардт)
#
# Вектор неизвестных x = [δ_i (i ∈ pv, pq);  U_i (i ∈ pq)]
# Вектор невязок     f(x) = [P_i(x) − P_i зад (i ∈ pv, pq);  Q_i(x) − Q_i зад (i ∈ pq)]
# Матрица Якоби      J = ∂f/∂x
# Целевая функция    Φ(x) = ½·Σ f_i² = ½·fᵀf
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
        """Вектор невязок f = S_расч − S_зад(U), МВт / Мвар."""
        U = self.U
        dS = U * np.conj(self.net.Y @ U) - self.net.S_spec(self.Vm)
        return np.concatenate([dS[self.pvpq].real, dS[self.pq].imag])

    def jacobian(self) -> np.ndarray:
        """Матрица Якоби J = ∂f/∂x:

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


def newton(net: Network, tol: float = EPS, max_iter: int = 50,
           U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Ньютона–Рафсона (полярные координаты).

    На каждой итерации нелинейные уравнения небалансов линеаризуются
    в текущей точке и решается линейная система

        J(x_k) · Δx = −f(x_k),     x_{k+1} = x_k + Δx.

    Критерий окончания: max|f| < tol, МВА. Подробно — docs/methods.md.
    """
    st = _PolarState(net, U0)
    history = []
    f = st.mismatch()
    for k in range(max_iter + 1):
        err = np.max(np.abs(f), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, st.U, True, k, "Метод Ньютона", history)
        if k == max_iter or not err < 1e10:   # процесс расходится
            break
        try:
            dx = np.linalg.solve(st.jacobian(), -f)
        except np.linalg.LinAlgError:          # вырожденная матрица Якоби
            break
        st.apply(dx)
        f = st.mismatch()
    return PowerFlowResult(net, st.U, False, k, "Метод Ньютона", history)


def gradient(net: Network, tol: float = EPS, max_iter: int = 20000,
             U0: np.ndarray | None = None) -> PowerFlowResult:
    """Градиентный метод (метод наискорейшего спуска, движение по антиградиенту).

    Режим ищется как минимум функции Φ(x) = ½·fᵀf. Её градиент
    g = ∇Φ = Jᵀ·f. Шаг делается в сторону антиградиента:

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
    f = st.mismatch()
    for k in range(max_iter + 1):
        err = np.max(np.abs(f), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, st.U, True, k, "Градиентный метод", history)
        if k == max_iter or not np.isfinite(err):
            break
        Jz = st.jacobian() * D          # якобиан по относительным переменным z
        g = Jz.T @ f                    # градиент Φ
        Jg = Jz @ g
        if not Jg @ Jg > 0:
            break
        h = (g @ g) / (Jg @ Jg)         # оптимальная длина шага
        st.apply(-h * g * D)            # шаг по антиградиенту, обратно в кВ
        f = st.mismatch()
    return PowerFlowResult(net, st.U, False, k, "Градиентный метод", history)


def levenberg_marquardt(net: Network, tol: float = EPS, max_iter: int = 100,
                        U0: np.ndarray | None = None, lam: float = 1e-3,
                        nu: float = 10.0) -> PowerFlowResult:
    """Метод Левенберга–Марквардта.

    Шаг находится из системы

        (JᵀJ + λ·diag(JᵀJ)) · Δx = −Jᵀf.

    При малом λ это шаг метода Ньютона (Гаусса–Ньютона), при большом —
    короткий шаг по антиградиенту. Если Φ уменьшилась — шаг принимается,
    λ уменьшается в ν раз; иначе шаг отбрасывается, λ увеличивается в ν раз.
    """
    st = _PolarState(net, U0)
    history = []
    f = st.mismatch()
    phi = 0.5 * f @ f
    for k in range(max_iter + 1):
        err = np.max(np.abs(f), initial=0.0)
        history.append(err)
        if err < tol:
            return PowerFlowResult(net, st.U, True, k, "Метод Левенберга–Марквардта", history)
        if k == max_iter:
            break
        J = st.jacobian()
        A, g = J.T @ J, J.T @ f
        dA = np.diag(np.diag(A))
        for _ in range(50):             # подбор λ, пока Φ не уменьшится
            dx = np.linalg.solve(A + lam * dA, -g)
            Va, Vm = st.Va.copy(), st.Vm.copy()
            st.apply(dx)
            f_new = st.mismatch()
            phi_new = 0.5 * f_new @ f_new
            if phi_new < phi:
                lam /= nu
                f, phi = f_new, phi_new
                break
            st.Va, st.Vm = Va, Vm       # откат шага
            lam *= nu
        else:
            break                        # не удалось уменьшить Φ
    return PowerFlowResult(net, st.U, False, k, "Метод Левенберга–Марквардта", history)


METHODS: dict[str, Callable[..., PowerFlowResult]] = {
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
    run = METHODS[method] if isinstance(method, str) else method
    res = run(net, U0=U0, **kwargs)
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
        res = run(build_network(nodes, branches), U0=res.U, **kwargs)
    res.q_limited = limited
    return res
