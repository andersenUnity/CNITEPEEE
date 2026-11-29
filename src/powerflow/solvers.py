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

from .network import MICRO, Network, branch_admittances, build_network, is_transformer

SQRT3 = np.sqrt(3)


@dataclass
class PowerFlowResult:
    network: Network
    U: np.ndarray                 # комплексные напряжения узлов, кВ
    converged: bool
    iterations: int
    method: str
    history: list[float] = field(default_factory=list)
    """Наибольшая по модулю невязка max|f_i| на каждой итерации, МВА."""
    q_limited_nodes: list[int] = field(default_factory=list)
    """Номера генераторных узлов, переведённых в pq из-за предела по Q."""

    # --- мощности узлов -------------------------------------------------------

    @property
    def S_injected(self) -> np.ndarray:
        """Мощности, втекающие в сеть из узлов (включая шунты узлов), МВА."""
        return self.U * np.conj(self.network.Y @ self.U)

    @property
    def S_load(self) -> np.ndarray:
        """Мощность нагрузки узлов при расчётных напряжениях (с учётом СХН), МВА."""
        return self.network.load_power(np.abs(self.U))

    @property
    def S_gen(self) -> np.ndarray:
        """Мощность генерации узлов: втекающая в сеть + нагрузка, МВА
        (для pq-узлов — заданная генерация, без численной погрешности)."""
        S_gen = self.S_injected + self.S_load
        pq_idx = self.network.pq_idx
        S_gen[pq_idx] = self.network.S_gen[pq_idx]
        return S_gen

    @property
    def Q_shunt(self) -> np.ndarray:
        """Реактивная мощность, выдаваемая шунтами узлов (БСК > 0, реактор < 0), Мвар."""
        b_shunt = self.network.nodes["bsh"].to_numpy() * MICRO
        return np.abs(self.U) ** 2 * b_shunt

    def node_table(self) -> pd.DataFrame:
        net = self.network
        S_gen, S_load = self.S_gen, self.S_load
        return pd.DataFrame({
            "ny": net.nodes["ny"].to_numpy(),
            "Название": net.nodes["name"].to_numpy(),
            "Тип": net.nodes["tip"].to_numpy(),
            "U, кВ": np.abs(self.U),
            "δ, град": np.rad2deg(np.angle(self.U)),
            "Pг, МВт": S_gen.real,
            "Qг, Мвар": S_gen.imag,
            "Pн, МВт": S_load.real,
            "Qн, Мвар": S_load.imag,
            "Qш, Мвар": self.Q_shunt,
        }).set_index("ny")

    # --- ветви -----------------------------------------------------------------

    def branch_flows(self) -> list[dict]:
        """Токи и мощности по концам каждой ветви (комплексные величины):

            Ii, Sij — ток и мощность, втекающие в ветвь из узла начала i;
            Ij, Sji — то же из узла конца j.
        Потери в ветви: Sij + Sji.
        """
        U = self.U
        flows = []
        for branch in self.network.branches.itertuples():
            y_series, y_shunt, ratio = branch_admittances(branch)
            Ui, Uj = U[branch.i_start], U[branch.i_end]
            if ratio == 0:   # линия: П-схема
                Ii = y_series * (Ui - Uj) + y_shunt / 2 * Ui
                Ij = y_series * (Uj - Ui) + y_shunt / 2 * Uj
            else:            # трансформатор: Г-схема + идеальный трансформатор
                Ii = (y_series + y_shunt) * Ui - y_series / ratio * Uj
                Ij = y_series / abs(ratio) ** 2 * Uj - y_series / np.conj(ratio) * Ui
            flows.append({"branch": branch, "Ii": Ii, "Ij": Ij,
                          "Sij": Ui * np.conj(Ii), "Sji": Uj * np.conj(Ij)})
        return flows

    def branch_table(self) -> pd.DataFrame:
        """Перетоки мощности в начале и конце ветвей, потери, токи."""
        rows = []
        for flow in self.branch_flows():
            branch, Sij, Sji = flow["branch"], flow["Sij"], flow["Sji"]
            losses = Sij + Sji
            rows.append({
                "ip": branch.ip, "iq": branch.iq, "Название": branch.name,
                "Тип": "Тр-р" if is_transformer(branch) else "Линия",
                "Pнач, МВт": Sij.real, "Qнач, Мвар": Sij.imag,
                # в конце ветви — мощность, пришедшая в узел конца (направление ip → iq)
                "Pкон, МВт": -Sji.real, "Qкон, Мвар": -Sji.imag,
                "dP, МВт": losses.real, "dQ, Мвар": losses.imag,
                # линейное U в кВ, S в МВА → I = |S|/(√3·U) в кА → ×1000 в А
                "Iнач, А": abs(flow["Ii"]) / SQRT3 * 1e3,
                "Iкон, А": abs(flow["Ij"]) / SQRT3 * 1e3,
            })
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        status = "сошёлся" if self.converged else "НЕ сошёлся"
        text = f"{self.method}: {status} за {self.iterations} итераций"
        if self.q_limited_nodes:
            text += f" (на пределе по Q: узлы {self.q_limited_nodes})"
        return text


EPS = 1e-3
"""Точность расчёта ε по умолчанию: max|f_i| < ε, МВА."""

DIVERGENCE_LIMIT = 1e10
"""Невязка, при которой процесс считается расходящимся, МВА."""


def _initial_voltages(net: Network, U0: np.ndarray | None) -> np.ndarray:
    if net.n_nodes == 0:
        raise ValueError("Пустая схема")
    return (net.U0 if U0 is None else U0).astype(complex).copy()


# ---------------------------------------------------------------------------
# Общая часть методов Ньютона, градиентного и Левенберга–Марквардта
#
# Вектор неизвестных x = [δ_i (i ∈ pv, pq);  U_i (i ∈ pq)]
# Вектор невязок     f(x) = [P_i(x) − P_i зад (i ∈ pv, pq);  Q_i(x) − Q_i зад (i ∈ pq)]
# Матрица Якоби      J = ∂f/∂x
# Целевая функция    Φ(x) = ½·Σ f_i² = ½·fᵀf
# ---------------------------------------------------------------------------


class _PolarUnknowns:
    """Неизвестные режима в полярных координатах: углы δ и модули U напряжений.

    angle_idx     — узлы, у которых неизвестен угол δ (генераторные и нагрузочные);
    magnitude_idx — узлы, у которых неизвестен модуль U (нагрузочные).
    """

    def __init__(self, net: Network, U0: np.ndarray | None):
        self.net = net
        self.angle_idx = np.concatenate([net.pv_idx, net.pq_idx])
        self.magnitude_idx = net.pq_idx
        self.n_angles = len(self.angle_idx)
        U = _initial_voltages(net, U0)
        self.delta, self.U_abs = np.angle(U), np.abs(U)

    @property
    def U(self) -> np.ndarray:
        """Комплексные напряжения всех узлов."""
        return self.U_abs * np.exp(1j * self.delta)

    def apply(self, dx: np.ndarray) -> None:
        """x ← x + Δx (Δx: поправки углов, рад, затем модулей напряжений, кВ)."""
        self.delta[self.angle_idx] += dx[:self.n_angles]
        self.U_abs[self.magnitude_idx] += dx[self.n_angles:]

    def save(self) -> tuple[np.ndarray, np.ndarray]:
        return self.delta.copy(), self.U_abs.copy()

    def restore(self, saved: tuple[np.ndarray, np.ndarray]) -> None:
        self.delta, self.U_abs = saved[0].copy(), saved[1].copy()

    def mismatch(self) -> np.ndarray:
        """Вектор невязок f = S_расч − S_зад(U), МВт / Мвар."""
        U = self.U
        S_mismatch = U * np.conj(self.net.Y @ U) - self.net.S_specified(self.U_abs)
        return np.concatenate([S_mismatch[self.angle_idx].real,
                               S_mismatch[self.magnitude_idx].imag])

    def jacobian(self) -> np.ndarray:
        """Матрица Якоби J = ∂f/∂x:

            | ∂P/∂δ  ∂P/∂U |
            | ∂Q/∂δ  ∂Q/∂U |

        С учётом СХН из диагонали ∂/∂U вычитается производная мощности
        нагрузки по напряжению.
        """
        Y, U = self.net.Y, self.U
        I = Y @ U                                   # токи узлов
        U_unit = U / np.abs(U)                      # единичные векторы напряжений
        dS_dU = np.diag(U) @ np.conj(Y * U_unit) + np.diag(np.conj(I) * U_unit)
        dS_dU -= np.diag(self.net.dS_specified_dU(self.U_abs))
        dS_ddelta = 1j * np.diag(U) @ np.conj(np.diag(I) - Y * U)
        rows_P = cols_delta = self.angle_idx
        rows_Q = cols_U = self.magnitude_idx
        return np.block([
            [dS_ddelta[np.ix_(rows_P, cols_delta)].real, dS_dU[np.ix_(rows_P, cols_U)].real],
            [dS_ddelta[np.ix_(rows_Q, cols_delta)].imag, dS_dU[np.ix_(rows_Q, cols_U)].imag],
        ])

    def variable_scale(self) -> np.ndarray:
        """Масштабы неизвестных: 1 для углов (рад), Uном для модулей (кВ).
        Переход к z = x / масштаб делает переменные соизмеримыми (о.е.)."""
        return np.concatenate([np.ones(self.n_angles), self.net.U_nom[self.magnitude_idx]])


def _max_residual(f: np.ndarray) -> float:
    return float(np.max(np.abs(f), initial=0.0))


def newton(net: Network, tol: float = EPS, max_iter: int = 50,
           U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Ньютона–Рафсона (полярные координаты).

    На каждой итерации нелинейные уравнения небалансов линеаризуются
    в текущей точке и решается линейная система

        J(x_k) · Δx = −f(x_k),     x_{k+1} = x_k + Δx.

    Критерий окончания: max|f| < tol, МВА. Подробно — docs/methods.md.
    """
    name = "Метод Ньютона"
    unknowns = _PolarUnknowns(net, U0)
    history = []
    f = unknowns.mismatch()
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return PowerFlowResult(net, unknowns.U, True, iteration, name, history)
        if iteration == max_iter or not max_residual < DIVERGENCE_LIMIT:
            break
        try:
            dx = np.linalg.solve(unknowns.jacobian(), -f)
        except np.linalg.LinAlgError:          # вырожденная матрица Якоби
            break
        unknowns.apply(dx)
        f = unknowns.mismatch()
    return PowerFlowResult(net, unknowns.U, False, iteration, name, history)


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
    name = "Градиентный метод"
    unknowns = _PolarUnknowns(net, U0)
    D = unknowns.variable_scale()
    history = []
    f = unknowns.mismatch()
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return PowerFlowResult(net, unknowns.U, True, iteration, name, history)
        if iteration == max_iter or not np.isfinite(max_residual):
            break
        Jz = unknowns.jacobian() * D     # якобиан по относительным переменным z
        grad = Jz.T @ f                  # градиент Φ: g = Jᵀ·f
        Jg = Jz @ grad                   # J·g
        if not Jg @ Jg > 0:
            break
        h = (grad @ grad) / (Jg @ Jg)    # оптимальная длина шага
        unknowns.apply(-h * grad * D)    # шаг по антиградиенту, обратно в кВ
        f = unknowns.mismatch()
    return PowerFlowResult(net, unknowns.U, False, iteration, name, history)


def levenberg_marquardt(net: Network, tol: float = EPS, max_iter: int = 100,
                        U0: np.ndarray | None = None, damping: float = 1e-3,
                        damping_factor: float = 10.0) -> PowerFlowResult:
    """Метод Левенберга–Марквардта.

    Шаг находится из системы

        (JᵀJ + λ·diag(JᵀJ)) · Δx = −Jᵀf,      λ = damping.

    При малом λ это шаг метода Ньютона (Гаусса–Ньютона), при большом —
    короткий шаг по антиградиенту. Если Φ уменьшилась — шаг принимается,
    λ уменьшается в ν = damping_factor раз; иначе шаг отбрасывается,
    λ увеличивается в ν раз.
    """
    name = "Метод Левенберга–Марквардта"
    max_retries = 50                  # попыток подобрать λ на одной итерации
    unknowns = _PolarUnknowns(net, U0)
    history = []
    f = unknowns.mismatch()
    Phi = 0.5 * f @ f
    for iteration in range(max_iter + 1):
        max_residual = _max_residual(f)
        history.append(max_residual)
        if max_residual < tol:
            return PowerFlowResult(net, unknowns.U, True, iteration, name, history)
        if iteration == max_iter:
            break
        J = unknowns.jacobian()
        JtJ, grad = J.T @ J, J.T @ f
        JtJ_diag = np.diag(np.diag(JtJ))
        for _ in range(max_retries):
            dx = np.linalg.solve(JtJ + damping * JtJ_diag, -grad)
            saved = unknowns.save()
            unknowns.apply(dx)
            f_trial = unknowns.mismatch()
            Phi_trial = 0.5 * f_trial @ f_trial
            if Phi_trial < Phi:       # удачный шаг — ближе к методу Ньютона
                damping /= damping_factor
                f, Phi = f_trial, Phi_trial
                break
            unknowns.restore(saved)   # неудачный шаг — откат, шаг короче
            damping *= damping_factor
        else:
            break                     # не удалось уменьшить Φ
    return PowerFlowResult(net, unknowns.U, False, iteration, name, history)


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
          U0: np.ndarray | None = None, **method_options) -> PowerFlowResult:
    """Расчёт режима выбранным методом с учётом пределов Q генераторов.

    Генератор с АРВ поддерживает заданное напряжение (pv-узел), пока его
    реактивная мощность в пределах [qmin, qmax]. Если предел нарушен,
    узел переводится в pq с Qг = qmin или qmax, и расчёт повторяется
    из найденной точки. Обратный переход (pq → pv) не моделируется.
    """
    tolerance = 1e-6   # допуск при сравнении Q с пределом, Мвар
    method_function = METHODS[method] if isinstance(method, str) else method
    result = method_function(net, U0=U0, **method_options)
    q_limited_nodes: list[int] = []
    for _ in range(max_switches):
        if not (q_limits and result.converged):
            break
        current_net = result.network
        Q_gen = result.S_gen.imag
        Q_min = current_net.nodes["qmin"].to_numpy(dtype=float)
        Q_max = current_net.nodes["qmax"].to_numpy(dtype=float)
        violated = [i for i in current_net.pv_idx
                    if not (Q_min[i] - tolerance <= Q_gen[i] <= Q_max[i] + tolerance)]
        if not violated:
            break
        nodes, branches = current_net.source_tables()
        for i in violated:
            nodes.loc[i, "tip"] = "pq"
            nodes.loc[i, "qg"] = Q_min[i] if Q_gen[i] < Q_min[i] else Q_max[i]
            q_limited_nodes.append(int(nodes.loc[i, "ny"]))
        result = method_function(build_network(nodes, branches), U0=result.U,
                                 **method_options)
    result.q_limited_nodes = q_limited_nodes
    return result
