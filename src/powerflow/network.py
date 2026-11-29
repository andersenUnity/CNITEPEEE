"""Описание схемы сети и формирование матрицы узловых проводимостей.

Единицы измерения (как в RastrWin3):
    напряжения — кВ (линейные), мощности — МВт / Мвар,
    сопротивления ветвей r, x — Ом, проводимости g, b — мкСм.

Уравнения узловых напряжений записываются в виде

    Y · U = conj(S) / conj(U),

где U — линейные напряжения узлов, кВ; S — задающие мощности узлов
(генерация минус нагрузка), МВА; Y — матрица узловых проводимостей, См.
Правая часть — задающие токи узлов, умноженные на √3 (кА).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SLACK, PQ, PV = "slack", "pq", "pv"
"""Типы узлов:
    slack — базисно-балансирующий: заданы U и δ (базисный — точка отсчёта
            напряжений), P и Q определяются расчётом (балансирующий —
            покрывает небаланс мощности и потери в сети);
    pq    — нагрузочный: заданы P и Q;
    pv    — генераторный: заданы P и модуль напряжения.
Подробно — docs/methods.md, раздел 1."""

_NODE_DEFAULTS = {"pn": 0.0, "qn": 0.0, "pg": 0.0, "qg": 0.0,
                  "vzd": np.nan, "delta": 0.0, "gsh": 0.0, "bsh": 0.0}
_BRANCH_DEFAULTS = {"g": 0.0, "b": 0.0, "ktr": 0.0}


@dataclass
class Network:
    """Подготовленная к расчёту схема сети."""

    nodes: pd.DataFrame      # таблица узлов (порядок строк = порядок в матрице Y)
    branches: pd.DataFrame   # таблица ветвей (+ столбцы i, j — индексы узлов)
    Y: np.ndarray            # матрица узловых проводимостей, См
    S: np.ndarray            # задающие мощности узлов (генерация − нагрузка), МВА
    U0: np.ndarray           # начальное приближение напряжений, кВ
    slack: np.ndarray        # индексы балансирующих узлов
    pq: np.ndarray           # индексы нагрузочных узлов
    pv: np.ndarray           # индексы генераторных узлов

    @property
    def n(self) -> int:
        return len(self.nodes)

    def index(self, ny: int) -> int:
        """Индекс узла в матрице Y по его номеру ny."""
        return int(self.nodes.index.get_loc(ny))


def _branch_admittances(row) -> tuple[complex, complex, complex]:
    """Продольная проводимость y, поперечная ysh (См) и коэффициент трансформации kt."""
    z = complex(row.r, row.x)
    if z == 0:
        raise ValueError(f"Ветвь {row.ip}-{row.iq}: нулевое сопротивление "
                         "(выключатель) — объедините такие узлы в один.")
    y = 1 / z
    ysh = complex(row.g, row.b) * 1e-6
    kt = row.ktr if pd.notna(row.ktr) and row.ktr != 0 else 0
    return y, ysh, complex(kt)


def admittance_matrix(n: int, branches: pd.DataFrame,
                      node_shunts: np.ndarray | None = None) -> np.ndarray:
    """Матрица узловых проводимостей Y (n×n, комплексная).

    Линия: П-образная схема замещения, проводимость g + jb делится пополам
    между концами.
    Трансформатор (ktr ≠ 0): Г-образная схема — сопротивление приведено
    к началу ветви ip, проводимость g + jb подключена в начале,
    идеальный трансформатор с kt = U_iq / U_ip — в конце ветви.

    Знак b: b > 0 — ёмкостная проводимость (линии),
            b < 0 — индуктивная (намагничивание трансформатора).
    """
    Y = np.zeros((n, n), dtype=complex)
    for row in branches.itertuples():
        i, j = row.i, row.j
        y, ysh, kt = _branch_admittances(row)
        if kt == 0:  # линия
            Y[i, i] += y + ysh / 2
            Y[j, j] += y + ysh / 2
            Y[i, j] -= y
            Y[j, i] -= y
        else:  # трансформатор
            Y[i, i] += y + ysh
            Y[j, j] += y / abs(kt) ** 2
            Y[i, j] -= y / kt
            Y[j, i] -= y / np.conj(kt)
    if node_shunts is not None:
        Y[np.diag_indices(n)] += node_shunts
    return Y


def build_network(nodes: pd.DataFrame, branches: pd.DataFrame) -> Network:
    """Формирует схему сети из таблиц узлов и ветвей.

    Столбцы таблицы узлов (имена как в RastrWin3):
        ny    — номер узла;
        tip   — тип узла: "slack" (базисно-балансирующий), "pq" или "pv";
        unom  — номинальное напряжение, кВ;
        pn, qn — нагрузка, МВт / Мвар;
        pg, qg — генерация, МВт / Мвар (qg для pv-узлов не задаётся);
        vzd   — заданный модуль напряжения (slack, pv), кВ; по умолчанию unom;
        delta — угол напряжения базисного узла, град (по умолчанию 0);
        gsh, bsh — шунт в узле, мкСм (необязательно).

    Столбцы таблицы ветвей:
        ip, iq — номера узлов начала и конца;
        r, x   — сопротивление, Ом;
        g, b   — проводимость, мкСм (необязательно);
        ktr    — коэффициент трансформации U_iq / U_ip (0 или пусто — линия).
    """
    nodes = nodes.copy()
    for col, val in _NODE_DEFAULTS.items():
        if col not in nodes:
            nodes[col] = val
        nodes[col] = nodes[col].fillna(val) if col != "vzd" else nodes[col]
    nodes["tip"] = nodes["tip"].str.lower()
    bad = set(nodes["tip"]) - {SLACK, PQ, PV}
    if bad:
        raise ValueError(f"Неизвестные типы узлов: {bad}")
    nodes["vzd"] = nodes["vzd"].fillna(nodes["unom"])
    nodes = nodes.set_index("ny", drop=False)
    if nodes.index.has_duplicates:
        raise ValueError("Номера узлов ny повторяются")

    branches = branches.copy()
    for col, val in _BRANCH_DEFAULTS.items():
        if col not in branches:
            branches[col] = val
        branches[col] = branches[col].fillna(val)
    try:
        branches["i"] = [nodes.index.get_loc(v) for v in branches["ip"]]
        branches["j"] = [nodes.index.get_loc(v) for v in branches["iq"]]
    except KeyError as e:
        raise ValueError(f"Ветвь ссылается на несуществующий узел {e}") from None

    n = len(nodes)
    shunts = (nodes["gsh"].to_numpy() + 1j * nodes["bsh"].to_numpy()) * 1e-6
    Y = admittance_matrix(n, branches, shunts)

    S = (nodes["pg"] - nodes["pn"]).to_numpy() + 1j * (nodes["qg"] - nodes["qn"]).to_numpy()

    tip = nodes["tip"].to_numpy()
    slack = np.flatnonzero(tip == SLACK)
    pq = np.flatnonzero(tip == PQ)
    pv = np.flatnonzero(tip == PV)
    if len(slack) == 0:
        raise ValueError("В схеме нет базисно-балансирующего узла (tip='slack')")

    # «Плоский» старт: U = Uном для нагрузочных узлов, U = Uзад для остальных
    U0 = nodes["unom"].to_numpy(dtype=complex)
    fixed = np.concatenate([slack, pv])
    U0[fixed] = nodes["vzd"].to_numpy()[fixed]
    U0[slack] = U0[slack] * np.exp(1j * np.deg2rad(nodes["delta"].to_numpy()[slack]))

    return Network(nodes, branches, Y, S, U0, slack, pq, pv)
