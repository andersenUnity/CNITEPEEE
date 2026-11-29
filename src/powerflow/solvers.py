"""Итерационные методы решения уравнений установившегося режима (УУР)
в форме баланса мощностей:

    f(x) = S_расч(x) − S_зад(U) = 0,

f — вектор невязок (небалансов мощности), x — углы и модули напряжений;
S_зад зависит от напряжения через СХН нагрузки.

Методы (алгоритмы с пояснениями — docs/methods.md):
    newton              — метод Ньютона–Рафсона (полярные координаты);
    gradient            — градиентный метод (наискорейший спуск);
    levenberg_marquardt — метод Левенберга–Марквардта.

Сами методы — в core.py (только массивы numpy, без классов). Здесь — обёртки
для схемы сети (Network) и результат расчёта с таблицами (PowerFlowResult).

solve() — запуск любого метода с учётом пределов реактивной мощности
генераторов (генератор с АРВ, вышедший на предел по Q, становится pq-узлом).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import core
from .core import EPS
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


def _initial_voltages(net: Network, U0: np.ndarray | None) -> np.ndarray:
    if net.n_nodes == 0:
        raise ValueError("Пустая схема")
    return (net.U0 if U0 is None else U0).astype(complex).copy()


# ---------------------------------------------------------------------------
# Методы для схемы сети: берут из Network матрицы и вызывают расчётное ядро
# core.py (оно работает только с массивами — см. его описание)
# ---------------------------------------------------------------------------


def _run(core_method, name: str, net: Network, U0: np.ndarray | None,
         **options) -> PowerFlowResult:
    U, converged, iterations, history = core_method(
        net.Y, net.S_specified, _initial_voltages(net, U0), net.pv_idx, net.pq_idx,
        dS_dU=net.dS_specified_dU, **options)
    return PowerFlowResult(net, U, converged, iterations, name, history)


def newton(net: Network, tol: float = EPS, max_iter: int = 50,
           U0: np.ndarray | None = None) -> PowerFlowResult:
    """Метод Ньютона–Рафсона (полярные координаты): J·Δx = −f.
    Алгоритм — core.newton и docs/methods.md."""
    return _run(core.newton, "Метод Ньютона", net, U0, tol=tol, max_iter=max_iter)


def gradient(net: Network, tol: float = EPS, max_iter: int = 20000,
             U0: np.ndarray | None = None) -> PowerFlowResult:
    """Градиентный метод (наискорейший спуск). Алгоритм — core.gradient."""
    return _run(core.gradient, "Градиентный метод", net, U0, tol=tol, max_iter=max_iter,
                U_nom=net.U_nom)


def levenberg_marquardt(net: Network, tol: float = EPS, max_iter: int = 100,
                        U0: np.ndarray | None = None, damping: float = 1e-3,
                        damping_factor: float = 10.0) -> PowerFlowResult:
    """Метод Левенберга–Марквардта. Алгоритм — core.levenberg_marquardt."""
    return _run(core.levenberg_marquardt, "Метод Левенберга–Марквардта", net, U0,
                tol=tol, max_iter=max_iter, damping=damping, damping_factor=damping_factor)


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
