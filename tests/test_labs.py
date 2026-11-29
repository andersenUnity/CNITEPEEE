"""Программы заданий запускаются и сходятся."""

import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


def test_lab01_runs(capsys):
    runpy.run_path(str(ROOT / "lab01" / "main.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert output.count("сошёлся за") == 3 and "НЕ сошёлся" not in output


def test_lab02_runs(capsys):
    runpy.run_path(str(ROOT / "lab02" / "main.py"), run_name="__main__")
    assert "Граница области устойчивости" in capsys.readouterr().out
