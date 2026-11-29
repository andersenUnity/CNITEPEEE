"""Описание схемы сети и формирование матрицы узловых проводимостей.

Единицы измерения (как в RastrWin3):
    напряжения — кВ (линейные), мощности — МВт / Мвар,
    сопротивления ветвей r, x — Ом, проводимости g, b — мкСм.

Уравнения узловых напряжений записываются в виде

    Y · U = conj(S) / conj(U),

где U — линейные напряжения узлов, кВ; S — задающие мощности узлов
(генерация минус нагрузка), МВА; Y — матрица узловых проводимостей, См.
Правая часть — задающие токи узлов, умноженные на √3 (кА).

Обозначения в коде:
    U       — комплексные напряжения узлов;  U_abs — их модули;  δ — углы;
    *_idx   — индексы узлов (позиции в матрице Y), ny — номера узлов из схемы.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import loads

SLACK, PQ, PV = "slack", "pq", "pv"
"""Типы узлов:
    slack — базисно-балансирующий: заданы U и δ (базисный — точка отсчёта
            напряжений), P и Q определяются расчётом (балансирующий —
            покрывает небаланс мощности и потери в сети);
    pq    — нагрузочный: заданы P и Q;
    pv    — генераторный: заданы P и модуль напряжения (генератор с АРВ).
Подробно — docs/methods.md, раздел 1."""

MICRO = 1e-6   # мкСм → См

_NODE_DEFAULTS = {"name": "", "pn": 0.0, "qn": 0.0, "pg": 0.0, "qg": 0.0,
                  "vzd": np.nan, "delta": 0.0, "gsh": 0.0, "bsh": 0.0,
                  "nsx": 0, "qmin": -np.inf, "qmax": np.inf}
_BRANCH_DEFAULTS = {"name": "", "g": 0.0, "b": 0.0, "ktr": 0.0, "kti": 0.0}


@dataclass
class Network:
    """Подготовленная к расчёту схема сети."""

    nodes: pd.DataFrame      # таблица узлов (порядок строк = порядок в матрице Y)
    branches: pd.DataFrame   # таблица ветвей (+ i_start, i_end — индексы узлов начала и конца)
    Y: np.ndarray            # матрица узловых проводимостей, См
    S_nominal: np.ndarray    # задающие мощности узлов при U = Uном (генерация − нагрузка), МВА
    U0: np.ndarray      # начальное приближение напряжений, кВ («плоский старт»)
    slack_idx: np.ndarray    # индексы базисно-балансирующих узлов
    pq_idx: np.ndarray       # индексы нагрузочных узлов
    pv_idx: np.ndarray       # индексы генераторных узлов

    def __post_init__(self):
        nodes = self.nodes
        self.U_nom = nodes["unom"].to_numpy(dtype=float)          # номинальные напряжения, кВ
        self.U_set = nodes["vzd"].to_numpy(dtype=float)           # заданные напряжения, кВ
        self.S_gen = (nodes["pg"] + 1j * nodes["qg"]).to_numpy()  # генерация, МВА
        self.S_load_nom = (nodes["pn"] + 1j * nodes["qn"]).to_numpy()  # нагрузка при Uном
        self.load_coef_P, self.load_coef_Q = loads.coefficients(nodes["nsx"].to_numpy())

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def node_index(self, ny: int) -> int:
        """Индекс узла в матрице Y по его номеру ny."""
        return int(self.nodes.index.get_loc(ny))

    # --- нагрузка со статическими характеристиками ---------------------------

    def load_power(self, U_abs: np.ndarray) -> np.ndarray:
        """Мощность нагрузки узлов при модулях напряжений U_abs (кВ) с учётом СХН, МВА."""
        U_rel = U_abs / self.U_nom
        return (self.S_load_nom.real * loads.characteristic(self.load_coef_P, U_rel)
                + 1j * self.S_load_nom.imag * loads.characteristic(self.load_coef_Q, U_rel))

    def S_specified(self, U_abs: np.ndarray) -> np.ndarray:
        """Задающие мощности узлов (генерация − нагрузка) при модулях напряжений U_abs."""
        return self.S_gen - self.load_power(U_abs)

    def dS_specified_dU(self, U_abs: np.ndarray) -> np.ndarray:
        """Производная задающей мощности по модулю напряжения узла (из-за СХН)."""
        U_rel = U_abs / self.U_nom
        dP = self.S_load_nom.real * loads.characteristic_derivative(self.load_coef_P, U_rel)
        dQ = self.S_load_nom.imag * loads.characteristic_derivative(self.load_coef_Q, U_rel)
        return -(dP + 1j * dQ) / self.U_nom

    # --- изменение схемы ------------------------------------------------------

    def source_tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Исходные таблицы узлов и ветвей (копии) — для изменения и пересборки."""
        nodes = self.nodes.reset_index(drop=True).copy()
        branches = self.branches.drop(columns=["i_start", "i_end"]).copy()
        return nodes, branches


def is_transformer(branch) -> bool:
    """Трансформатор — ветвь с ненулевым коэффициентом трансформации (ktr или kti)."""
    return transformation_ratio(branch) != 0


def transformation_ratio(branch) -> complex:
    """Коэффициент трансформации Кт = ktr + j·kti (комплексный у фазоповоротного
    трансформатора); 0 — линия."""
    real = branch.ktr if pd.notna(branch.ktr) else 0.0
    imag = getattr(branch, "kti", 0.0)
    imag = imag if pd.notna(imag) else 0.0
    return complex(real, imag)


def branch_admittances(branch) -> tuple[complex, complex, complex]:
    """Параметры схемы замещения ветви:
    продольная проводимость y_series = 1/(r + jx), См;
    поперечная проводимость y_shunt = g + jb, См;
    коэффициент трансформации ratio (0 — линия)."""
    z = complex(branch.r, branch.x)
    if z == 0:
        raise ValueError(f"Ветвь {branch.ip}-{branch.iq}: нулевое сопротивление "
                         "(выключатель) — объедините такие узлы в один.")
    y_series = 1 / z
    y_shunt = complex(branch.g, branch.b) * MICRO
    ratio = transformation_ratio(branch)
    return y_series, y_shunt, ratio


def admittance_matrix(n_nodes: int, branches: pd.DataFrame,
                      node_shunts: np.ndarray | None = None) -> np.ndarray:
    """Матрица узловых проводимостей Y (n×n, комплексная).

    Линия: П-образная схема замещения, проводимость g + jb делится пополам
    между концами.
    Трансформатор (Кт ≠ 0): Г-образная схема — сопротивление приведено
    к началу ветви ip, проводимость g + jb подключена в начале,
    идеальный трансформатор с Кт = U_iq / U_ip — в конце ветви:

        Yii += y + (g + jb),   Yjj += y / |Кт|²,   Yij −= y / Кт,   Yji −= y / conj(Кт).

    Кт может быть комплексным (фазоповоротный трансформатор): тогда Y
    несимметрична (Yij ≠ Yji). При вещественном Кт формулы дают y/Кт² и Yij = Yji.

    Знак b: b > 0 — ёмкостная проводимость (линии, БСК),
            b < 0 — индуктивная (намагничивание трансформатора, реактор).
    """
    Y = np.zeros((n_nodes, n_nodes), dtype=complex)
    for branch in branches.itertuples():
        i, j = branch.i_start, branch.i_end
        y_series, y_shunt, ratio = branch_admittances(branch)
        if ratio == 0:  # линия
            Y[i, i] += y_series + y_shunt / 2
            Y[j, j] += y_series + y_shunt / 2
            Y[i, j] -= y_series
            Y[j, i] -= y_series
        else:           # трансформатор
            Y[i, i] += y_series + y_shunt
            Y[j, j] += y_series / abs(ratio) ** 2
            Y[i, j] -= y_series / ratio
            Y[j, i] -= y_series / np.conj(ratio)
    if node_shunts is not None:
        Y[np.diag_indices(n_nodes)] += node_shunts
    return Y


def _drop_islands(nodes: pd.DataFrame, branches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Убрать узлы, не связанные ни с одним базисно-балансирующим узлом
    (например, после отключения ветви), — как это делает RastrWin3.
    Без этого матрица Якоби вырождена и расчёт не сходится."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_nodes = len(nodes)
    graph = coo_matrix((np.ones(len(branches)), (branches["i_start"], branches["i_end"])),
                       shape=(n_nodes, n_nodes))
    _, part_of_node = connected_components(graph, directed=False)
    slack_parts = set(part_of_node[(nodes["tip"] == SLACK).to_numpy()])
    energized = np.isin(part_of_node, list(slack_parts))
    if energized.all():
        return nodes, branches
    isolated = nodes["ny"].to_numpy()[~energized].tolist()
    warnings.warn(f"Узлы {isolated} не связаны с базисным узлом (отключена ветвь?) — "
                  "исключены из расчёта, как в RastrWin3", stacklevel=3)
    nodes = nodes[energized]
    branches = branches[branches["ip"].isin(nodes.index) & branches["iq"].isin(nodes.index)]
    branches = branches.reset_index(drop=True).copy()
    branches["i_start"] = [nodes.index.get_loc(ny) for ny in branches["ip"]]
    branches["i_end"] = [nodes.index.get_loc(ny) for ny in branches["iq"]]
    return nodes, branches


def build_network(nodes: pd.DataFrame, branches: pd.DataFrame) -> Network:
    """Формирует схему сети из таблиц узлов и ветвей.

    Столбцы таблицы узлов (имена как в RastrWin3; обязательны ny, tip, unom):
        ny    — номер узла;            name — название (для таблиц и графиков);
        tip   — тип узла: "slack" (базисно-балансирующий), "pq" или "pv";
        unom  — номинальное напряжение, кВ;
        pn, qn — нагрузка при Uном, МВт / Мвар;
        nsx   — номер СХН (0 — постоянная мощность, 1, 2 — типовые, см. loads.py);
        pg, qg — генерация, МВт / Мвар (qg для pv-узлов не задаётся);
        vzd   — заданный модуль напряжения (slack, pv), кВ; по умолчанию unom;
        qmin, qmax — пределы реактивной мощности генератора, Мвар (pv-узлы);
        delta — угол напряжения базисного узла, град (по умолчанию 0);
        gsh, bsh — шунт в узле, мкСм (bsh > 0 — БСК, bsh < 0 — реактор).

    Столбцы таблицы ветвей (обязательны ip, iq, r, x):
        ip, iq — номера узлов начала и конца;  name — название;
        r, x   — сопротивление, Ом;
        g, b   — проводимость, мкСм;
        ktr    — коэффициент трансформации U_iq / U_ip (0 или пусто — линия);
        kti    — мнимая часть Кт (фазоповоротный трансформатор), по умолчанию 0.
    """
    nodes = nodes.copy()
    for column, default in _NODE_DEFAULTS.items():
        if column not in nodes:
            nodes[column] = default
        elif column != "vzd":
            nodes[column] = nodes[column].fillna(default)
    nodes["name"] = nodes["name"].astype(str)
    nodes["tip"] = nodes["tip"].str.lower().str.strip()
    unknown_types = set(nodes["tip"]) - {SLACK, PQ, PV}
    if unknown_types:
        raise ValueError(f"Неизвестные типы узлов: {unknown_types}")
    numeric_columns = ["unom", "pn", "qn", "pg", "qg", "vzd", "delta", "gsh", "bsh", "qmin", "qmax"]
    nodes[numeric_columns] = nodes[numeric_columns].astype(float)
    nodes["vzd"] = nodes["vzd"].fillna(nodes["unom"])
    nodes["nsx"] = nodes["nsx"].astype(int)
    nodes = nodes.set_index("ny", drop=False)
    nodes.index.name = None
    if nodes.index.has_duplicates:
        raise ValueError("Номера узлов ny повторяются")

    branches = branches.reset_index(drop=True).copy()
    for column, default in _BRANCH_DEFAULTS.items():
        if column not in branches:
            branches[column] = default
        branches[column] = branches[column].fillna(default)
    numeric_branch_columns = ["r", "x", "g", "b", "ktr", "kti"]
    branches[numeric_branch_columns] = branches[numeric_branch_columns].astype(float)
    branches["name"] = branches["name"].astype(str)
    try:
        branches["i_start"] = [nodes.index.get_loc(ny) for ny in branches["ip"]]
        branches["i_end"] = [nodes.index.get_loc(ny) for ny in branches["iq"]]
    except KeyError as missing_node:
        raise ValueError(f"Ветвь ссылается на несуществующий узел {missing_node}") from None
    nodes, branches = _drop_islands(nodes, branches)

    n_nodes = len(nodes)
    node_shunts = (nodes["gsh"].to_numpy() + 1j * nodes["bsh"].to_numpy()) * MICRO
    Y = admittance_matrix(n_nodes, branches, node_shunts)

    S_nominal = ((nodes["pg"] - nodes["pn"]).to_numpy()
                 + 1j * (nodes["qg"] - nodes["qn"]).to_numpy())

    node_types = nodes["tip"].to_numpy()
    slack_idx = np.flatnonzero(node_types == SLACK)
    pq_idx = np.flatnonzero(node_types == PQ)
    pv_idx = np.flatnonzero(node_types == PV)
    if len(slack_idx) == 0:
        raise ValueError("В схеме нет базисно-балансирующего узла (tip='slack')")

    # «Плоский» старт: U = Uном для нагрузочных узлов, U = Uзад для остальных
    U0 = nodes["unom"].to_numpy(dtype=complex)
    fixed_voltage_idx = np.concatenate([slack_idx, pv_idx])
    U0[fixed_voltage_idx] = nodes["vzd"].to_numpy()[fixed_voltage_idx]
    slack_angle = np.deg2rad(nodes["delta"].to_numpy()[slack_idx])
    U0[slack_idx] = U0[slack_idx] * np.exp(1j * slack_angle)

    return Network(nodes, branches, Y, S_nominal, U0, slack_idx, pq_idx, pv_idx)
