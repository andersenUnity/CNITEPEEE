"""Контролируемые сечения и утяжеление режима (задание 2). Только функции и словари.

Контролируемое сечение (КС) — словарь {"name": "P_КС1", "links": [(6, 3), (6, 8)]}:
связи КС парами (ip, iq) в направлении, в котором считается переток.
КС должно быть полным: отключение его связей делит схему на две части.

Вектор изменения режима (ВИР) — словарь
    {"name": "ВИР-1", "dP_gen": {7: 1}, "dP_load": {5: 1}, "description": "…"}:
приращения генерации и нагрузки узлов на единицу параметра утяжеления t, МВт:

    Pг_i(t) = Pг_i(0) + t·ΔPг_i,     Pн_i(t) = Pн_i(0) + t·ΔPн_i

(Qн — пропорционально Pн). Небаланс приращений покрывает базисный узел.

Утяжеление: t увеличивается шагами; после каждого шага рассчитывается режим
(начальное приближение — предыдущий режим). Если режим не рассчитался,
шаг делится пополам. Расчёт заканчивается, когда шаг меньше заданного —
последний рассчитанный режим предельный (как в RastrWin3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .elements import Scheme
from .model import branch_flows, solve, with_changes

# ---------------------------------------------------------------------------
# Сечения
# ---------------------------------------------------------------------------


def _section_branches(model: dict, section: dict) -> list[tuple[int, int]]:
    """(номер ветви в model["branches"], направление ±1) для связей КС."""
    found = []
    for a, b in section["links"]:
        matches = [(k, +1) for k, br in enumerate(model["branches"]) if (br.start, br.end) == (a, b)]
        matches += [(k, -1) for k, br in enumerate(model["branches"]) if (br.start, br.end) == (b, a)]
        if not matches:
            raise ValueError(f"{section['name']}: нет ветви {a}-{b}")
        found += matches          # параллельные ветви входят все
    return found


def section_flow(result: dict, section: dict) -> float:
    """Переток активной мощности в КС, МВт (в начале связей по направлению)."""
    flows = branch_flows(result)
    return sum((flows[k]["Sij"] if direction > 0 else flows[k]["Sji"]).real
               for k, direction in _section_branches(result["model"], section))


def section_split(model: dict, section: dict) -> tuple[list[int], list[int]] | None:
    """Части схемы после отключения связей КС; None, если КС не полное."""
    cut = {k for k, _ in _section_branches(model, section)}
    neighbours = {node: set() for node in model["nodes"]}
    for k, branch in enumerate(model["branches"]):
        if k not in cut:
            neighbours[branch.start].add(branch.end)
            neighbours[branch.end].add(branch.start)
    parts, unvisited = [], set(model["nodes"])
    while unvisited:
        start = min(unvisited)
        part, frontier = {start}, [start]
        while frontier:
            for neighbour in neighbours[frontier.pop()]:
                if neighbour not in part:
                    part.add(neighbour)
                    frontier.append(neighbour)
        parts.append(sorted(part))
        unvisited -= part
    return (parts[0], parts[1]) if len(parts) == 2 else None


def describe_section(model: dict, section: dict) -> str:
    links = [model["branches"][k].name for k, _ in _section_branches(model, section)]
    parts = section_split(model, section)
    text = f"{section['name']}: связи {', '.join(links)}"
    if parts is None:
        return text + " — сечение НЕ полное!"
    return text + f"; делит схему на узлы {parts[0]} и {parts[1]}"


# ---------------------------------------------------------------------------
# Траектории утяжеления
# ---------------------------------------------------------------------------


def apply_trajectory(scheme: Scheme, trajectory: dict, t: float) -> Scheme:
    """Копия схемы в точке t траектории утяжеления."""
    gen_P = {}
    for node, d in trajectory.get("dP_gen", {}).items():
        generator = scheme.generator(node)
        if generator is None:
            raise ValueError(f"{trajectory['name']}: в узле {node} нет генератора")
        gen_P[node] = generator.P + t * d
    load_P = {node: (scheme.load(node).P if scheme.load(node) else 0.0) + t * d
              for node, d in trajectory.get("dP_load", {}).items()}
    return with_changes(scheme, gen_P, load_P, trajectory.get("keep_tg", True))


def describe_trajectory(trajectory: dict) -> str:
    changes = [f"Pг{node} {d:+g}" for node, d in trajectory.get("dP_gen", {}).items()]
    changes += [f"Pн{node} {d:+g}" for node, d in trajectory.get("dP_load", {}).items()]
    text = f"{trajectory['name']}: " + ", ".join(changes) + " МВт на шаг; небаланс — БУ"
    return text + (f". {trajectory['description']}" if trajectory.get("description") else "")


def weigh(scheme: Scheme, trajectory: dict, sections: list[dict], method: str = "newton",
          step: float = 10.0, min_step: float = 0.05, max_t: float = 1e4,
          q_limits: bool = True, U_min_rel: float = 0.5) -> dict:
    """Утяжеление по траектории до предела.

    Возвращает словарь: trajectory, points (таблица точек), limit (предельная точка),
    limit_result (расчёт предельного режима).
    U_min_rel — режим с U < U_min_rel·Uном считается недопустимым
    (защита от перескока на нижнюю ветвь решения).
    """
    def point(t: float, result: dict) -> dict:
        U_rel = np.abs(result["U"]) / result["model"]["U_nom"]
        row = {"t": t}
        for section in sections:
            row[section["name"]] = section_flow(result, section)
        S_base = (result["U"] * np.conj(result["model"]["Y"] @ result["U"]))[result["model"]["base"]]
        row["Pбу, МВт"] = S_base.real
        row["Umin, о.е."] = U_rel.min()
        row["Узел Umin"] = result["model"]["nodes"][int(U_rel.argmin())]
        row["Итераций"] = result["iterations"]
        return row

    def acceptable(result: dict) -> bool:
        return result["converged"] and bool(np.all(np.abs(result["U"])
                                                   > U_min_rel * result["model"]["U_nom"]))

    last = solve(apply_trajectory(scheme, trajectory, 0.0), method, q_limits=q_limits)
    if not last["converged"]:
        raise RuntimeError("Исходный режим не рассчитывается — утяжеление невозможно")
    points, t = [point(0.0, last)], 0.0
    while step >= min_step and t < max_t:
        candidate = solve(apply_trajectory(scheme, trajectory, t + step), method,
                          q_limits=q_limits, U0=last["U"])
        if acceptable(candidate):
            t += step
            last = candidate
            points.append(point(t, candidate))
        else:
            step /= 2
    table = pd.DataFrame(points)
    return {"trajectory": trajectory, "points": table, "limit": table.iloc[-1], "limit_result": last}


def region_boundary(weightings: list[dict], x: str, y: str) -> pd.DataFrame:
    """Предельные точки ВИР в координатах (x, y), упорядоченные по углу вокруг
    исходного режима; разрыв — в наибольшем угловом промежутке (там утяжеление
    не выполнялось и граница неизвестна)."""
    base = weightings[0]["points"].iloc[0]
    limits = pd.DataFrame([{"ВИР": w["trajectory"]["name"], x: w["limit"][x], y: w["limit"][y],
                            "t": w["limit"]["t"]} for w in weightings])
    angles = np.arctan2(limits[y] - base[y], limits[x] - base[x]).to_numpy()
    order = np.argsort(angles)
    sorted_angles = angles[order]
    gaps = np.diff(np.append(sorted_angles, sorted_angles[0] + 2 * np.pi))
    first = (np.argmax(gaps) + 1) % len(sorted_angles)
    return limits.iloc[np.roll(order, -first)].reset_index(drop=True)
