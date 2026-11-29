"""Контролируемые сечения и утяжеление режима (задание 2).

Контролируемое сечение (КС) — набор связей; переток мощности в КС — сумма
активных мощностей по этим связям в заданном направлении. КС должно быть
полным: отключение всех его связей делит схему на две изолированные части.

Вектор изменения режима (ВИР, траектория утяжеления) — приращения мощностей
узлов на единицу параметра утяжеления t:

    Pг_i(t) = Pг_i(0) + t·ΔPг_i,     Pн_i(t) = Pн_i(0) + t·ΔPн_i,

(Qн меняется пропорционально Pн при keep_tg=True). Небаланс приращений
покрывает базисно-балансирующий узел.

Утяжеление: t увеличивается шагами; после каждого шага рассчитывается режим
(начальное приближение — предыдущий режим). Если режим не рассчитался,
шаг делится пополам. Расчёт заканчивается, когда шаг становится меньше
заданного — последний рассчитанный режим считается предельным
(граница апериодической статической устойчивости, как в RastrWin3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .network import Network, build_network
from .solvers import PowerFlowResult, solve


@dataclass
class Section:
    """Контролируемое сечение.

    branches — связи КС как пары (ip, iq) в направлении, в котором
    считается переток: (1, 3) — переток от узла 1 к узлу 3.
    """

    name: str
    branches: list[tuple[int, int]]

    def _branch_rows(self, net: Network) -> list[tuple[int, int]]:
        """Для каждой связи КС: (номер строки в таблице ветвей, направление).
        Направление +1 — связь задана так же, как ветвь (ip → iq), −1 — наоборот."""
        rows = []
        ends = list(zip(net.branches["ip"], net.branches["iq"]))
        for node_from, node_to in self.branches:
            matches = [(row, +1) for row, pair in enumerate(ends) if pair == (node_from, node_to)]
            matches += [(row, -1) for row, pair in enumerate(ends) if pair == (node_to, node_from)]
            if not matches:
                raise ValueError(f"{self.name}: нет ветви {node_from}-{node_to}")
            rows += matches          # параллельные ветви входят все
        return rows

    def flow(self, result: PowerFlowResult) -> float:
        """Переток активной мощности в КС, МВт (в начале связей по направлению)."""
        flows = result.branch_flows()
        total = 0.0
        for row, direction in self._branch_rows(result.network):
            branch_flow = flows[row]
            total += (branch_flow["S_start"] if direction > 0 else branch_flow["S_end"]).real
        return total

    def split(self, net: Network) -> tuple[list[int], list[int]] | None:
        """Части схемы после отключения связей КС; None, если КС не полное."""
        cut_rows = {row for row, _ in self._branch_rows(net)}
        remaining = net.branches.iloc[[row for row in range(len(net.branches))
                                       if row not in cut_rows]]
        graph = coo_matrix((np.ones(len(remaining)), (remaining["i_start"], remaining["i_end"])),
                           shape=(net.n_nodes, net.n_nodes))
        n_parts, part_of_node = connected_components(graph, directed=False)
        if n_parts != 2:
            return None
        node_numbers = net.nodes["ny"].to_numpy()
        return (sorted(node_numbers[part_of_node == 0].tolist()),
                sorted(node_numbers[part_of_node == 1].tolist()))

    def describe(self, net: Network) -> str:
        links = []
        for row, _ in self._branch_rows(net):
            branch = net.branches.iloc[row]
            links.append(f"{branch['ip']}-{branch['iq']}"
                         + (f" ({branch['name']})" if branch["name"] else ""))
        parts = self.split(net)
        text = f"{self.name}: связи {', '.join(links)}"
        if parts is None:
            return text + " — сечение НЕ полное!"
        return text + f"; делит схему на узлы {parts[0]} и {parts[1]}"


@dataclass
class Trajectory:
    """Вектор изменения режима (ВИР).

    dP_gen  — приращения генерации {номер узла: МВт на единицу t};
    dP_load — приращения нагрузки  {номер узла: МВт на единицу t};
    keep_tg — менять Qн пропорционально Pн (tg φ нагрузки постоянен).
    """

    name: str
    dP_gen: dict[int, float] = field(default_factory=dict)
    dP_load: dict[int, float] = field(default_factory=dict)
    keep_tg: bool = True
    description: str = ""

    def apply(self, net: Network, t: float) -> Network:
        """Сеть в точке t траектории утяжеления."""
        nodes, branches = net.source_tables()
        row_of_node = {ny: row for row, ny in enumerate(nodes["ny"])}
        for ny, increment in self.dP_gen.items():
            nodes.loc[row_of_node[ny], "pg"] += t * increment
        for ny, increment in self.dP_load.items():
            row = row_of_node[ny]
            P_load_0, Q_load_0 = nodes.loc[row, "pn"], nodes.loc[row, "qn"]
            P_load_t = P_load_0 + t * increment
            nodes.loc[row, "pn"] = P_load_t
            if self.keep_tg and P_load_0:
                nodes.loc[row, "qn"] = Q_load_0 * P_load_t / P_load_0
        return build_network(nodes, branches)

    def describe(self) -> str:
        changes = [f"Pг{ny} {increment:+g}" for ny, increment in self.dP_gen.items()]
        changes += [f"Pн{ny} {increment:+g}" for ny, increment in self.dP_load.items()]
        text = f"{self.name}: " + ", ".join(changes) + " МВт на шаг; небаланс — БУ"
        return text + (f". {self.description}" if self.description else "")


@dataclass
class WeightingResult:
    trajectory: Trajectory
    points: pd.DataFrame            # рассчитанные точки траектории
    limit: pd.Series                # предельный режим (последняя точка)
    limit_result: PowerFlowResult   # расчёт предельного режима


def weigh(net: Network, trajectory: Trajectory, sections: list[Section],
          method: str = "newton", step: float = 10.0, min_step: float = 0.05,
          max_t: float = 1e4, q_limits: bool = True, U_min_rel: float = 0.5,
          **method_options) -> WeightingResult:
    """Утяжеление режима по траектории до предела (алгоритм — в docstring модуля).

    step      — начальный шаг по t; min_step — точность определения предела;
    U_min_rel — режим с U < U_min_rel·Uном в каком-либо узле считается
                недопустимым (защита от перескока на нижнюю ветвь решения);
    q_limits  — учитывать пределы Q генераторов.
    """
    def trajectory_point(t: float, result: PowerFlowResult) -> dict:
        U_rel = np.abs(result.U) / result.network.U_nom
        point = {"t": t}
        for section in sections:
            point[section.name] = section.flow(result)
        point["Pбу, МВт"] = result.S_gen[result.network.slack_idx].real.sum()
        point["Umin, о.е."] = U_rel.min()
        point["Узел Umin"] = int(result.network.nodes["ny"].iloc[U_rel.argmin()])
        point["Итераций"] = result.iterations
        return point

    def is_acceptable(result: PowerFlowResult) -> bool:
        return result.converged and bool(np.all(np.abs(result.U)
                                                > U_min_rel * result.network.U_nom))

    base_result = solve(trajectory.apply(net, 0.0), method, q_limits=q_limits, **method_options)
    if not base_result.converged:
        raise RuntimeError("Исходный режим не рассчитывается — утяжеление невозможно")
    points = [trajectory_point(0.0, base_result)]
    t, last_result = 0.0, base_result
    while step >= min_step and t < max_t:
        candidate = solve(trajectory.apply(net, t + step), method, q_limits=q_limits,
                          U_start=last_result.U, **method_options)
        if is_acceptable(candidate):
            t += step
            last_result = candidate
            points.append(trajectory_point(t, candidate))
        else:
            step /= 2
    points_table = pd.DataFrame(points)
    return WeightingResult(trajectory, points_table, points_table.iloc[-1], last_result)


def region_boundary(results: list[WeightingResult], x: str, y: str) -> pd.DataFrame:
    """Предельные точки ВИР в координатах (x, y) — граница области устойчивости.

    Точки упорядочены по углу вокруг исходного режима. Граница — незамкнутая
    ломаная: разрыв делается в наибольшем угловом промежутке между ВИР, т.к.
    в этом направлении утяжеление не выполнялось и граница неизвестна.
    """
    base = results[0].points.iloc[0]
    limits = pd.DataFrame([{"ВИР": result.trajectory.name, x: result.limit[x],
                            y: result.limit[y], "t": result.limit["t"]} for result in results])
    angles = np.arctan2(limits[y] - base[y], limits[x] - base[x]).to_numpy()
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gaps = np.diff(np.append(sorted_angles, sorted_angles[0] + 2 * np.pi))
    first = (np.argmax(gaps) + 1) % len(sorted_angles)   # точка сразу после наибольшего промежутка
    return limits.iloc[np.roll(order, -first)].reset_index(drop=True)
