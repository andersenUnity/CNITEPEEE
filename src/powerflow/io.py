"""Загрузка схемы из трёх CSV-файлов, выгруженных из RastrWin3.

Файлы (по умолчанию — data/scheme/):
    nodes.csv     — раздел «Узлы»;
    branches.csv  — раздел «Ветви»;
    loads.csv     — нагрузки (номер узла, Pн, Qн, номер СХН).

Формат CSV — как выгружает Excel/RastrWin3: разделитель «;» или «,»,
десятичная запятая или точка, кодировка UTF-8 или Windows-1251.
Заголовки столбцов — русские (как в таблицах RastrWin3: «Номер», «U_ном»,
«P_н», «N_нач», «Кт/r» …) или имена полей RastrWin3 (ny, uhom, pn, ip, ktr …).
Лишние столбцы игнорируются. Соответствие заголовков — словари *_ALIASES ниже.
Если строки заголовков нет, столбцы берутся в порядке DEFAULT_FIELDS.

Преобразования при чтении:

1. **Знак проводимостей.** В RastrWin3 ёмкостная проводимость (линии, БСК)
   записывается с минусом, индуктивная (трансформаторы, реакторы) — с плюсом.
   В аналитических расчётах — наоборот: индуктивная с минусом, ёмкостная с
   плюсом. Поэтому b ветвей и Bш узлов при чтении меняют знак.

2. **Генерация.** Чтобы расчёт сошёлся с RastrWin3, мощности генераторов
   берутся фактические — полученные в RastrWin3 (P_г, Q_г из файла узлов
   после расчёта режима): generation="actual" — генераторные узлы становятся
   узлами с заданными P и Q. generation="regulated" — генераторы остаются
   pv-узлами (держат V_зд в пределах Q_min…Q_max), так нужно для утяжеления.

3. **Отключённые элементы** (столбец «О»/sta ≠ 0) исключаются.

4. **Результаты RastrWin3** (если есть в файлах: V, Delta узлов; P_нач, Q_нач,
   P_кон, Q_кон, I ветвей) сохраняются в столбцах *_rastr и используются для
   сравнения (report.rastr_results, report.node_comparison,
   report.flow_comparison). Знак перетоков RastrWin3 обратный (положительное
   направление — от конца ветви к началу), при чтении он меняется.
"""

from __future__ import annotations

import io as _io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .network import Network, build_network

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEME = ROOT / "data" / "scheme"     # рабочая схема (выгрузка RastrWin3)
EXAMPLE_SCHEME = ROOT / "data" / "example"    # схема-пример (для тестов)
FILE_NAMES = {"nodes": "nodes.csv", "branches": "branches.csv", "loads": "loads.csv"}

# Внутреннее имя столбца → возможные заголовки в файле
NODE_ALIASES = {
    "sta": ["sta", "О", "Состояние"],
    "tip": ["tip", "Тип"],
    "ny": ["ny", "Номер", "N", "Узел", "N_узла"],
    "name": ["name", "Название"],
    "unom": ["uhom", "unom", "U_ном", "Uном"],
    "nsx": ["nsx", "N_схн", "СХН"],
    "pn": ["pn", "P_н", "Pн"],
    "qn": ["qn", "Q_н", "Qн"],
    "pg": ["pg", "P_г", "Pг"],
    "qg": ["qg", "Q_г", "Qг"],
    "vzd": ["vzd", "V_зд", "U_зд", "Vзд"],
    "qmin": ["qmin", "Q_min"],
    "qmax": ["qmax", "Q_max"],
    "gsh": ["gsh", "G_ш", "Gш"],
    "bsh": ["bsh", "B_ш", "Bш"],
    "u_rastr": ["vras", "V", "U", "U_расч"],
    "delta_rastr": ["delta", "Delta", "δ", "Угол"],
}
BRANCH_ALIASES = {
    "sta": ["sta", "О", "Состояние"],
    "tip_branch": ["tip", "Тип"],
    "ip": ["ip", "N_нач"],
    "iq": ["iq", "N_кон"],
    "np": ["np", "N_п"],
    "name": ["name", "Название"],
    "r": ["r", "R"],
    "x": ["x", "X"],
    "g": ["g", "G"],
    "b": ["b", "B"],
    "ktr": ["ktr", "Кт/r", "Kт/r", "Кт", "Kt/r"],
    "kti": ["kti", "Кт/i", "Kт/i", "Kt/i"],
    "p_ip_rastr": ["pl_ip", "P_нач"],
    "q_ip_rastr": ["ql_ip", "Q_нач"],
    "p_iq_rastr": ["pl_iq", "P_кон"],
    "q_iq_rastr": ["ql_iq", "Q_кон"],
    "i_ip_rastr": ["ib", "I_нач"],
    "i_iq_rastr": ["ie", "I_кон"],
    "i_max_rastr": ["i_max", "I max", "I_max", "Imax"],
}
LOAD_ALIASES = {
    "sta": ["sta", "О", "Состояние"],
    "ny": ["ny", "node", "Номер", "Узел", "N_узла", "Номер узла", "N"],
    "name": ["name", "Название"],
    "pn": ["pn", "P_н", "Pн", "P"],
    "qn": ["qn", "Q_н", "Qн", "Q"],
    "nsx": ["nsx", "N_схн", "СХН"],
}
_ALIASES_BY_KIND = {"nodes": NODE_ALIASES, "branches": BRANCH_ALIASES, "loads": LOAD_ALIASES}

REQUIRED_COLUMNS = {
    "nodes": ["ny", "tip", "unom"],
    "branches": ["ip", "iq", "r", "x"],
    "loads": ["ny", "pn", "qn"],
}
_TEXT_COLUMNS = {"name", "tip", "tip_branch"}

# Порядок полей для файлов БЕЗ строки заголовков — как в поле «Параметры»
# окна экспорта RastrWin3 (data/README.md, «Как выгрузить из RastrWin3»)
DEFAULT_FIELDS = {
    "nodes": ["sta", "tip", "ny", "name", "uhom", "pg", "qg", "vzd", "qmin", "qmax",
              "gsh", "bsh", "vras", "delta"],
    "branches": ["sta", "tip", "ip", "iq", "np", "name", "r", "x", "g", "b", "ktr",
                 "pl_ip", "ql_ip", "pl_iq", "ql_iq", "ib", "ie"],
    "loads": ["ny", "name", "pn", "qn", "nsx"],
}

# Латинские и кириллические буквы одинакового начертания — к одному виду
_LOOKALIKE_LETTERS = str.maketrans("аеорсхукАЕОРСХУКВНМТ", "aeopcxykaeopcxykbhmt")


def _normalize_header(header: str) -> str:
    """Заголовок без пробелов, «_», «/» и т.п., в нижнем регистре:
    «U_ном», «Uном» и «u ном» считаются одним и тем же."""
    text = str(header).strip().replace("﻿", "")
    for symbol in " _./\\-()[],":
        text = text.replace(symbol, "")
    return text.lower().translate(_LOOKALIKE_LETTERS)


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Не удалось определить кодировку файла (ожидается UTF-8 или Windows-1251)")


def _read_csv(path: Path, kind: str) -> pd.DataFrame:
    """Прочитать CSV как текстовую таблицу (с заголовками или без)."""
    lines = [line for line in _decode(path.read_bytes()).splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path.name}: файл пустой")
    separator = max((";", "\t", ","), key=lines[0].count)
    known_headers = {_normalize_header(alias)
                     for aliases in _ALIASES_BY_KIND[kind].values() for alias in aliases}
    has_header = any(_normalize_header(cell) in known_headers for cell in lines[0].split(separator))
    if has_header:
        return pd.read_csv(_io.StringIO("\n".join(lines)), sep=separator, dtype=str,
                           keep_default_na=False, skipinitialspace=True)

    fields = DEFAULT_FIELDS[kind]
    rows = [line.split(separator) for line in lines]
    complete_rows = [row for row in rows if len(row) == len(fields)]
    skipped_lines = [number for number, row in enumerate(rows, start=1) if len(row) != len(fields)]
    if not complete_rows:
        column_counts = sorted({len(row) for row in rows})
        raise ValueError(
            f"{path.name}: нет строки заголовков, а столбцов {', '.join(map(str, column_counts))} "
            f"вместо {len(fields)}. Выгрузите с полями в порядке: {','.join(fields)}")
    if skipped_lines:
        warnings.warn(f"{path.name}: пропущены строки {skipped_lines} — в них не {len(fields)} полей "
                      "(остатки прошлой выгрузки? выгружайте в режиме «Переписать»)",
                      stacklevel=3)
    return pd.DataFrame([[cell.strip() for cell in row] for row in complete_rows], columns=fields)


def _map_columns(table: pd.DataFrame, kind: str, path: Path) -> pd.DataFrame:
    """Переименовать столбцы файла во внутренние имена, перевести числа во float,
    убрать отключённые элементы."""
    aliases = _ALIASES_BY_KIND[kind]
    internal_name = {_normalize_header(alias): name
                     for name, names in aliases.items() for alias in names}
    renaming = {}
    for column in table.columns:
        name = internal_name.get(_normalize_header(column))
        if name and name not in renaming.values():
            renaming[column] = name
    table = table[list(renaming)].rename(columns=renaming)
    missing = [name for name in REQUIRED_COLUMNS[kind] if name not in table]
    if missing:
        expected = {name: aliases[name] for name in missing}
        raise ValueError(f"{path.name}: не найдены столбцы {expected}. "
                         f"Есть: {list(renaming.values()) or 'ничего не распознано'}. "
                         "Добавьте свои заголовки в powerflow.io.*_ALIASES")
    for column in table.columns:
        if column in _TEXT_COLUMNS:
            table[column] = table[column].astype(str).str.strip()
        else:
            text = (table[column].astype(str).str.strip().str.replace("\xa0", "")
                    .str.replace(" ", "").str.replace(",", "."))
            table[column] = pd.to_numeric(text.replace("", np.nan), errors="coerce")
    if "sta" in table:
        table = table[table["sta"].fillna(0) == 0].drop(columns="sta")
    return table.reset_index(drop=True)


def _node_type(value: str) -> str:
    """Тип узла RastrWin3 (текст «База»/«Нагр»/«Ген» или код 0/1/2…) → slack / pq / pv."""
    text = str(value).strip().lower()
    if text in ("slack", "pq", "pv"):
        return text
    if text.startswith(("баз", "бу", "ба")):
        return "slack"
    if text.startswith("нагр"):
        return "pq"
    if text.startswith(("ген", "синх")):
        return "pv"
    try:
        code = int(float(text.replace(",", ".")))
    except ValueError:
        raise ValueError(f"Неизвестный тип узла: {value!r}") from None
    return {0: "slack", 1: "pq"}.get(code, "pv")


def _merge_loads(nodes: pd.DataFrame, loads_path: Path) -> None:
    """Перенести нагрузки из файла нагрузок в таблицу узлов (суммируя по узлу)."""
    loads = _map_columns(_read_csv(loads_path, "loads"), "loads", loads_path)
    loads["ny"] = loads["ny"].astype(int)
    unknown_nodes = set(loads["ny"]) - set(nodes["ny"])
    if unknown_nodes:
        raise ValueError(f"{loads_path.name}: нагрузки в несуществующих узлах {sorted(unknown_nodes)}")
    if "nsx" not in loads:
        loads["nsx"] = 0
    loads["nsx"] = loads["nsx"].fillna(0).astype(int)
    if loads.groupby("ny")["nsx"].nunique().max() > 1:
        raise ValueError(f"{loads_path.name}: в одном узле нагрузки с разными СХН")
    loads_by_node = loads.groupby("ny").agg(pn=("pn", "sum"), qn=("qn", "sum"),
                                            nsx=("nsx", "first"))
    has_load = nodes["ny"].isin(loads_by_node.index)
    if (nodes.loc[has_load, ["pn", "qn"]].abs().sum(axis=1) > 0).any():
        warnings.warn("Нагрузка задана и в файле узлов, и в файле нагрузок — "
                      "используется файл нагрузок", stacklevel=3)
    for column in ("pn", "qn", "nsx"):
        nodes.loc[has_load, column] = nodes.loc[has_load, "ny"].map(loads_by_node[column]).to_numpy()


def _warn_if_siemens(branch_table: pd.DataFrame, node_table: pd.DataFrame, file_name: str) -> None:
    """Проводимости должны быть в мкСм. Если у всех линий |B| < 0,01, они, скорее
    всего, выгружены в См (через Z(...) в макросе RastrWin3) — расчёт будет неверным."""
    is_line = (branch_table["ktr"].fillna(0) == 0) & (branch_table["kti"].fillna(0) == 0)
    line_b = branch_table.loc[is_line, "b"].abs()
    if (line_b > 0).any() and line_b.max() < 0.01:
        warnings.warn(f"{file_name}: проводимости линий B не больше {line_b.max():g} — похоже, они в См, "
                      "а нужны мкСм (как в таблице RastrWin3). Умножьте g, b, Gш, Bш на 10⁶.",
                      stacklevel=3)
    node_b = node_table["bsh"].abs()
    if (node_b > 0).any() and node_b[node_b > 0].max() < 0.01 * 1e3:
        warnings.warn("Bш узлов подозрительно малы — проверьте, что они в мкСм, а не в См.",
                      stacklevel=3)


def read_tables(path: str | Path = DEFAULT_SCHEME, *, generation: str = "actual",
                nodes: str | Path | None = None, branches: str | Path | None = None,
                loads: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Прочитать три CSV и привести к таблицам узлов и ветвей build_network().

    path — папка с nodes.csv, branches.csv, loads.csv; отдельные файлы можно
    указать явно (nodes=, branches=, loads=). Файл нагрузок необязателен:
    без него нагрузка берётся из P_н, Q_н файла узлов.
    generation — "actual" (фактическая генерация из RastrWin3) или "regulated".
    """
    if generation not in ("actual", "regulated"):
        raise ValueError("generation: 'actual' или 'regulated'")
    folder = Path(path)
    paths = {kind: Path(explicit) if explicit else folder / FILE_NAMES[kind]
             for kind, explicit in (("nodes", nodes), ("branches", branches), ("loads", loads))}

    node_table = _map_columns(_read_csv(paths["nodes"], "nodes"), "nodes", paths["nodes"])
    branch_table = _map_columns(_read_csv(paths["branches"], "branches"), "branches",
                                paths["branches"])

    # --- узлы ---
    node_table["ny"] = node_table["ny"].astype(int)
    node_table["tip"] = node_table["tip"].map(_node_type)
    for column in ("pn", "qn", "pg", "qg", "gsh", "bsh"):
        node_table[column] = node_table[column].fillna(0.0) if column in node_table else 0.0
    node_table["pg_rastr"] = node_table["pg"]      # генерация по RastrWin3 (для сравнения)
    node_table["qg_rastr"] = node_table["qg"]
    node_table["bsh"] = 0.0 - node_table["bsh"]    # знак: RastrWin3 → аналитика
    if "vzd" in node_table:
        node_table["vzd"] = node_table["vzd"].where(node_table["vzd"] > 0)

    if paths["loads"].exists():
        _merge_loads(node_table, paths["loads"])
    elif loads is not None:
        raise FileNotFoundError(paths["loads"])
    if "nsx" in node_table:
        node_table["nsx"] = node_table["nsx"].fillna(0).astype(int)

    if generation == "actual":
        generators = node_table["tip"] == "pv"
        node_table.loc[generators, "tip"] = "pq"   # P_г и Q_г — фактические из RastrWin3

    # Угол базисного узла — из RastrWin3 (обычно 0)
    if "delta_rastr" in node_table:
        is_slack = node_table["tip"] == "slack"
        node_table["delta"] = node_table["delta_rastr"].where(is_slack, 0.0).fillna(0.0)

    # --- ветви ---
    branch_table["ip"] = branch_table["ip"].astype(int)
    branch_table["iq"] = branch_table["iq"].astype(int)
    for column in ("g", "b", "ktr", "kti"):
        branch_table[column] = branch_table[column].fillna(0.0) if column in branch_table else 0.0
    _warn_if_siemens(branch_table, node_table, paths["branches"].name)
    branch_table["b"] = 0.0 - branch_table["b"]    # знак: RastrWin3 → аналитика
    # Перетоки RastrWin3 положительны в направлении от конца ветви к началу:
    # pl_ip = −(мощность из узла начала в ветвь), pl_iq = −(мощность, пришедшая
    # в узел конца). Приводим к Pнач/Pкон branch_table (направление ip → iq).
    for column in ("p_ip_rastr", "q_ip_rastr", "p_iq_rastr", "q_iq_rastr"):
        if column in branch_table:
            branch_table[column] = 0.0 - branch_table[column]
    is_switch = (branch_table["r"].fillna(0) == 0) & (branch_table["x"].fillna(0) == 0)
    if is_switch.any():
        switches = branch_table.loc[is_switch, ["ip", "iq"]].values.tolist()
        warnings.warn(f"Ветви с нулевым сопротивлением (выключатели): {switches} — "
                      "заменены на x = 0.01 Ом", stacklevel=2)
        branch_table.loc[is_switch, "x"] = 0.01
    if "name" not in branch_table:
        branch_table["name"] = ""
    # RastrWin3 составляет название ветви из имён узлов: « - », если их нет
    names = branch_table["name"].fillna("").astype(str).str.strip()
    branch_table["name"] = names.where(names.str.strip(" -") != "", "")
    if "np" in branch_table:   # параллельные ветви — номер параллели в названии
        unnamed_parallel = (branch_table.duplicated(["ip", "iq"], keep=False)
                            & (branch_table["name"] == ""))
        branch_table.loc[unnamed_parallel, "name"] = [
            f"{ip}-{iq} ({int(parallel or 0)})"
            for ip, iq, parallel in branch_table.loc[unnamed_parallel, ["ip", "iq", "np"]].to_numpy()]
    return node_table, branch_table


def load_scheme(path: str | Path = DEFAULT_SCHEME, *, generation: str = "actual",
                **files) -> Network:
    """Загрузить схему из трёх CSV и сформировать сеть для расчёта."""
    return build_network(*read_tables(path, generation=generation, **files))


def save_excel(path: str | Path, sheets: dict[str, pd.DataFrame]) -> Path:
    """Сохранить несколько таблиц в один .xlsx (лист = ключ словаря)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as writer:
        for sheet_name, table in sheets.items():
            table.to_excel(writer, sheet_name=sheet_name[:31])   # Excel: не длиннее 31 символа
    return path
