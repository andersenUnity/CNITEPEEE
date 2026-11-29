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
FILES = {"nodes": "nodes.csv", "branches": "branches.csv", "loads": "loads.csv"}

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

REQUIRED = {
    "nodes": ["ny", "tip", "unom"],
    "branches": ["ip", "iq", "r", "x"],
    "loads": ["ny", "pn", "qn"],
}
_TEXT = {"name", "tip", "tip_branch"}

# латинские и кириллические буквы одинакового начертания — к одному виду
_LOOKALIKE = str.maketrans("аеорсхукАЕОРСХУКВНМТ", "aeopcxykaeopcxykbhmt")


def _norm(header: str) -> str:
    s = str(header).strip().replace("﻿", "")
    for ch in " _./\\-()[],":
        s = s.replace(ch, "")
    return s.lower().translate(_LOOKALIKE)


# Порядок полей для файлов БЕЗ строки заголовков — как в поле «Параметры»
# окна экспорта RastrWin3 (docs: data/README.md, «Как выгрузить из RastrWin3»)
DEFAULT_FIELDS = {
    "nodes": ["sta", "tip", "ny", "name", "uhom", "pg", "qg", "vzd", "qmin", "qmax",
              "gsh", "bsh", "vras", "delta"],
    "branches": ["sta", "tip", "ip", "iq", "np", "name", "r", "x", "g", "b", "ktr",
                 "pl_ip", "ql_ip", "pl_iq", "ql_iq", "ib", "ie"],
    "loads": ["ny", "name", "pn", "qn", "nsx"],
}


def _read_csv(path: Path, kind: str) -> pd.DataFrame:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path.name}: файл пустой")
    sep = max((";", "\t", ","), key=lines[0].count)
    known = {_norm(a) for names in _ALIASES_BY_KIND[kind].values() for a in names}
    has_header = any(_norm(c) in known for c in lines[0].split(sep))
    if has_header:
        return pd.read_csv(_io.StringIO("\n".join(lines)), sep=sep, dtype=str,
                           keep_default_na=False, skipinitialspace=True)
    fields = DEFAULT_FIELDS[kind]
    rows = [ln.split(sep) for ln in lines]
    good = [r for r in rows if len(r) == len(fields)]
    bad = [k + 1 for k, r in enumerate(rows) if len(r) != len(fields)]
    if not good:
        counts = sorted({len(r) for r in rows})
        raise ValueError(
            f"{path.name}: нет строки заголовков, а столбцов {', '.join(map(str, counts))} "
            f"вместо {len(fields)}. Выгрузите с полями в порядке: {','.join(fields)}")
    if bad:
        warnings.warn(f"{path.name}: пропущены строки {bad} — в них не {len(fields)} полей "
                      "(остатки прошлой выгрузки? выгружайте в режиме «Переписать»)",
                      stacklevel=3)
    return pd.DataFrame([[c.strip() for c in r] for r in good], columns=fields)


def _rename(df: pd.DataFrame, aliases: dict[str, list[str]], kind: str, path: Path) -> pd.DataFrame:
    lookup = {_norm(a): key for key, names in aliases.items() for a in names}
    cols = {}
    for c in df.columns:
        key = lookup.get(_norm(c))
        if key and key not in cols.values():
            cols[c] = key
    df = df[list(cols)].rename(columns=cols)
    missing = [c for c in REQUIRED[kind] if c not in df]
    if missing:
        need = {c: aliases[c] for c in missing}
        raise ValueError(f"{path.name}: не найдены столбцы {need}. "
                         f"Есть: {list(cols) or 'ничего не распознано'}. "
                         "Добавьте свои заголовки в powerflow.io.*_ALIASES")
    for c in df.columns:
        if c in _TEXT:
            df[c] = df[c].astype(str).str.strip()
        else:
            v = (df[c].astype(str).str.strip().str.replace("\xa0", "").str.replace(" ", "")
                 .str.replace(",", "."))
            df[c] = pd.to_numeric(v.replace("", np.nan), errors="coerce")
    if "sta" in df:
        df = df[df["sta"].fillna(0) == 0].drop(columns="sta")
    return df.reset_index(drop=True)


def _node_type(value: str) -> str:
    """Тип узла RastrWin3 → slack / pq / pv."""
    s = str(value).strip().lower()
    if s in ("slack", "pq", "pv"):
        return s
    if s.startswith(("баз", "бу", "ба")):
        return "slack"
    if s.startswith("нагр"):
        return "pq"
    if s.startswith(("ген", "синх")):
        return "pv"
    try:
        code = int(float(s.replace(",", ".")))
    except ValueError:
        raise ValueError(f"Неизвестный тип узла: {value!r}") from None
    return {0: "slack", 1: "pq"}.get(code, "pv")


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
    path = Path(path)
    paths = {k: Path(v) if v else path / FILES[k]
             for k, v in (("nodes", nodes), ("branches", branches), ("loads", loads))}

    nd = _rename(_read_csv(paths["nodes"], "nodes"), NODE_ALIASES, "nodes", paths["nodes"])
    br = _rename(_read_csv(paths["branches"], "branches"), BRANCH_ALIASES, "branches", paths["branches"])

    nd["ny"] = nd["ny"].astype(int)
    nd["tip"] = nd["tip"].map(_node_type)
    for c in ("pn", "qn", "pg", "qg", "gsh", "bsh"):
        nd[c] = nd[c].fillna(0.0) if c in nd else 0.0
    nd["pg_rastr"], nd["qg_rastr"] = nd["pg"], nd["qg"]    # генерация по RastrWin3
    nd["bsh"] = 0.0 - nd["bsh"]                             # знак: RastrWin3 → аналитика
    if "vzd" in nd:
        nd["vzd"] = nd["vzd"].where(nd["vzd"] > 0)

    if paths["loads"].exists():
        ld = _rename(_read_csv(paths["loads"], "loads"), LOAD_ALIASES, "loads", paths["loads"])
        ld["ny"] = ld["ny"].astype(int)
        unknown = set(ld["ny"]) - set(nd["ny"])
        if unknown:
            raise ValueError(f"{paths['loads'].name}: нагрузки в несуществующих узлах {sorted(unknown)}")
        if "nsx" not in ld:
            ld["nsx"] = 0
        ld["nsx"] = ld["nsx"].fillna(0).astype(int)
        if ld.groupby("ny")["nsx"].nunique().max() > 1:
            raise ValueError(f"{paths['loads'].name}: в одном узле нагрузки с разными СХН")
        agg = ld.groupby("ny").agg(pn=("pn", "sum"), qn=("qn", "sum"), nsx=("nsx", "first"))
        has = nd["ny"].isin(agg.index)
        if (nd.loc[has, ["pn", "qn"]].abs().sum(axis=1) > 0).any():
            warnings.warn("Нагрузка задана и в файле узлов, и в файле нагрузок — "
                          "используется файл нагрузок", stacklevel=2)
        nd.loc[has, "pn"] = nd.loc[has, "ny"].map(agg["pn"]).to_numpy()
        nd.loc[has, "qn"] = nd.loc[has, "ny"].map(agg["qn"]).to_numpy()
        nd.loc[has, "nsx"] = nd.loc[has, "ny"].map(agg["nsx"]).to_numpy()
    elif loads is not None:
        raise FileNotFoundError(paths["loads"])
    if "nsx" in nd:
        nd["nsx"] = nd["nsx"].fillna(0).astype(int)

    if generation == "actual":
        gen = nd["tip"] == "pv"
        nd.loc[gen, "tip"] = "pq"      # P_г и Q_г — фактические из RastrWin3

    # Угол базисного узла — из RastrWin3 (обычно 0)
    if "delta_rastr" in nd:
        nd["delta"] = nd["delta_rastr"].where(nd["tip"] == "slack", 0.0).fillna(0.0)

    br["ip"], br["iq"] = br["ip"].astype(int), br["iq"].astype(int)
    for c in ("g", "b", "ktr"):
        br[c] = br[c].fillna(0.0) if c in br else 0.0
    br["b"] = 0.0 - br["b"]                                 # знак: RastrWin3 → аналитика
    # Перетоки RastrWin3 положительны в направлении от конца ветви к началу:
    # pl_ip = −(мощность из узла начала в ветвь), pl_iq = −(мощность, пришедшая
    # в узел конца). Приводим к Pнач/Pкон branch_table (направление ip → iq).
    for c in ("p_ip_rastr", "q_ip_rastr", "p_iq_rastr", "q_iq_rastr"):
        if c in br:
            br[c] = 0.0 - br[c]
    switch = (br["r"].fillna(0) == 0) & (br["x"].fillna(0) == 0)
    if switch.any():
        warnings.warn(f"Ветви с нулевым сопротивлением (выключатели): "
                      f"{br.loc[switch, ['ip', 'iq']].values.tolist()} — заменены на x = 0.01 Ом",
                      stacklevel=2)
        br.loc[switch, "x"] = 0.01
    if "name" not in br:
        br["name"] = ""
    # RastrWin3 составляет название ветви из имён узлов: « - », если их нет
    br["name"] = br["name"].fillna("").astype(str).str.strip().where(
        lambda n: n.str.strip(" -") != "", "")
    if "np" in br:   # параллельные ветви — номер в названии, если его нет
        dup = br.duplicated(["ip", "iq"], keep=False) & (br["name"] == "")
        br.loc[dup, "name"] = [f"{a}-{b} ({int(n or 0)})"
                               for a, b, n in br.loc[dup, ["ip", "iq", "np"]].to_numpy()]
    return nd, br


def load_scheme(path: str | Path = DEFAULT_SCHEME, *, generation: str = "actual",
                **files) -> Network:
    """Загрузить схему из трёх CSV и сформировать сеть для расчёта."""
    return build_network(*read_tables(path, generation=generation, **files))


def save_excel(path: str | Path, sheets: dict[str, pd.DataFrame]) -> Path:
    """Сохранить несколько таблиц в один .xlsx (лист = ключ словаря)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31])
    return path
