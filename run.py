"""Точка входа: решение системы УУР тремя методами.

Запуск:  uv run python run.py
"""

import sys
from pathlib import Path

from powerflow.cli import run_calculation

RESULTS_DIR = Path(__file__).parent / "results"


if __name__ == "__main__":
    # В Windows с кириллической консолью символ ε ломает вывод cp1251.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    run_calculation(RESULTS_DIR)
