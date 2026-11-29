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

    def _match(self, net: Network) -> list[tuple[int, int]]:
        """(номер строки ветви, знак) для каждой связи КС."""
        found = []
        pairs = list(zip(net.branches["ip"], net.branches["iq"]))
        for a, b in self.branches:
            hits = [(k, +1) for k, p in enumerate(pairs) if p == (a, b)]
            hits += [(k, -1) for k, p in enumerate(pairs) if p == (b, a)]
            if not hits:
                raise ValueError(f"{self.name}: нет ветви {a}-{b}")
            found += hits          # параллельные ветви входят все
        return found

    def flow(self, res: PowerFlowResult) -> float:
        """Переток активной мощности в КС, МВт (в начале связей по направлению)."""
        flows = res.branch_flows()
        total = 0.0
        for k, sign in self._match(res.network):
            f = flows[k]
            total += f["Sij"].real if sign > 0 else f["Sji"].real
        return total

    def split(self, net: Network) -> tuple[list[int], list[int]] | None:
        """Части схемы после отключения связей КС; None, если КС не полное."""
        cut = {k for k, _ in self._match(net)}
        keep = [k for k in range(len(net.branches)) if k not in cut]
        br = net.branches.iloc[keep]
        g = coo_matrix((np.ones(len(br)), (br["i"], br["j"])), shape=(net.n, net.n))
        ncomp, labels = connected_components(g, directed=False)
        if ncomp != 2:
            return None
        ny = net.nodes["ny"].to_numpy()
        return sorted(ny[labels == 0].tolist()), sorted(ny[labels == 1].tolist())

    def describe(self, net: Network) -> str:
        names = []
        for k, _ in self._match(net):
            br = net.branches.iloc[k]
            names.append(f"{br['ip']}-{br['iq']}" + (f" ({br['name']})" if br["name"] else ""))
        parts = self.split(net)
        s = f"{self.name}: связи {', '.join(names)}"
        if parts is None:
            return s + " — сечение НЕ полное!"
        return s + f"; делит схему на узлы {parts[0]} и {parts[1]}"


@dataclass
class Trajectory:
    """Вектор изменения режима (ВИР).

    dpg — приращения генерации {ny: МВт на единицу t};
    dpn — приращения нагрузки  {ny: МВт на единицу t};
    keep_tg — менять Qн пропорционально Pн (tg φ нагрузки постоянен).
    """

    name: str
    dpg: dict[int, float] = field(default_factory=dict)
    dpn: dict[int, float] = field(default_factory=dict)
    keep_tg: bool = True
    description: str = ""

    def apply(self, net: Network, t: float) -> Network:
        """Сеть в точке t траектории утяжеления."""
        nodes, branches = net.source_tables()
        idx = {ny: k for k, ny in enumerate(nodes["ny"])}
        for ny, d in self.dpg.items():
            nodes.loc[idx[ny], "pg"] += t * d
        for ny, d in self.dpn.items():
            k = idx[ny]
            p0, q0 = nodes.loc[k, "pn"], nodes.loc[k, "qn"]
            nodes.loc[k, "pn"] = p0 + t * d
            if self.keep_tg and p0:
                nodes.loc[k, "qn"] = q0 * (p0 + t * d) / p0
        return build_network(nodes, branches)

    def describe(self) -> str:
        parts = [f"Pг{ny} {d:+g}" for ny, d in self.dpg.items()]
        parts += [f"Pн{ny} {d:+g}" for ny, d in self.dpn.items()]
        s = f"{self.name}: " + ", ".join(parts) + " МВт на шаг; небаланс — БУ"
        return s + (f". {self.description}" if self.description else "")


@dataclass
class WeightingResult:
    trajectory: Trajectory
    points: pd.DataFrame          # рассчитанные точки траектории
    limit: pd.Series              # предельный режим (последняя точка)
    limit_result: PowerFlowResult


def weigh(net: Network, trajectory: Trajectory, sections: list[Section],
          method: str = "newton", step: float = 10.0, min_step: float = 0.05,
          max_t: float = 1e4, q_limits: bool = True, u_min: float = 0.5,
          **kwargs) -> WeightingResult:
    """Утяжеление режима по траектории до предела (алгоритм — в docstring модуля).

    step     — начальный шаг по t; min_step — точность определения предела;
    u_min    — режим с U < u_min·Uном в каком-либо узле считается недопустимым
               (защита от перескока на нижнюю ветвь решения);
    q_limits — учитывать пределы Q генераторов.
    """
    def record(t: float, res: PowerFlowResult) -> dict:
        Vm = np.abs(res.U)
        rel = Vm / res.network.unom
        row = {"t": t}
        for s in sections:
            row[s.name] = s.flow(res)
        row["Pбу, МВт"] = res.S_gen[res.network.slack].real.sum()
        row["Umin, о.е."] = rel.min()
        row["Узел Umin"] = int(res.network.nodes["ny"].iloc[rel.argmin()])
        row["Итераций"] = res.iterations
        return row

    res = solve(trajectory.apply(net, 0.0), method, q_limits=q_limits, **kwargs)
    if not res.converged:
        raise RuntimeError("Исходный режим не рассчитывается — утяжеление невозможно")
    rows = [record(0.0, res)]
    t, h, last = 0.0, step, res
    while h >= min_step and t < max_t:
        trial = solve(trajectory.apply(net, t + h), method, q_limits=q_limits,
                      U0=last.U, **kwargs)
        ok = trial.converged and np.all(np.abs(trial.U) > u_min * trial.network.unom)
        if ok:
            t += h
            last = trial
            rows.append(record(t, trial))
        else:
            h /= 2
    points = pd.DataFrame(rows)
    return WeightingResult(trajectory, points, points.iloc[-1], last)


def region_boundary(results: list[WeightingResult], x: str, y: str) -> pd.DataFrame:
    """Предельные точки ВИР в координатах (x, y) — граница области устойчивости.

    Точки упорядочены по углу вокруг исходного режима. Граница — незамкнутая
    ломаная: разрыв делается в наибольшем угловом промежутке между ВИР, т.к.
    в этом направлении утяжеление не выполнялось и граница неизвестна.
    """
    base = results[0].points.iloc[0]
    pts = pd.DataFrame([{"ВИР": r.trajectory.name, x: r.limit[x], y: r.limit[y],
                         "t": r.limit["t"]} for r in results])
    ang = np.arctan2(pts[y] - base[y], pts[x] - base[x]).to_numpy()
    order = np.argsort(ang)
    a = ang[order]
    gaps = np.diff(np.append(a, a[0] + 2 * np.pi))
    start = (np.argmax(gaps) + 1) % len(a)
    return pts.iloc[np.roll(order, -start)].reset_index(drop=True)
