"""Загрузка схемы сети и сохранение результатов.

Схема хранится либо в папке с двумя CSV-файлами (nodes.csv, branches.csv),
либо в Excel-файле с листами "nodes" и "branches". Строки CSV, начинающиеся
с '#', — комментарии. Описание столбцов — powerflow.network.build_network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .network import Network, build_network

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCHEME = ROOT / "data" / "scheme"


def read_tables(path: str | Path = DEFAULT_SCHEME) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Таблицы узлов и ветвей из папки с CSV или из .xlsx."""
    path = Path(path)
    if path.is_dir():
        kw = dict(comment="#", skipinitialspace=True, encoding="utf-8-sig")
        nodes = pd.read_csv(path / "nodes.csv", **kw)
        branches = pd.read_csv(path / "branches.csv", **kw)
    elif path.suffix.lower() in (".xlsx", ".xls"):
        nodes = pd.read_excel(path, sheet_name="nodes")
        branches = pd.read_excel(path, sheet_name="branches")
    else:
        raise ValueError(f"Ожидается папка с nodes.csv/branches.csv или .xlsx: {path}")
    for df in (nodes, branches):
        df.columns = df.columns.str.strip()
        for c in df.columns[df.dtypes == object]:
            df[c] = df[c].str.strip()
    return nodes, branches


def load_scheme(path: str | Path = DEFAULT_SCHEME) -> Network:
    """Загрузить схему и сформировать сеть для расчёта."""
    return build_network(*read_tables(path))


def save_excel(path: str | Path, sheets: dict[str, pd.DataFrame]) -> Path:
    """Сохранить несколько таблиц в один .xlsx (лист = ключ словаря)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31])
    return path
