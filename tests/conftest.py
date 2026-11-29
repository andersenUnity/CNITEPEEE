"""Общие данные тестов: схема из input/scheme.py."""

import pytest

from input.scheme import (
    BASE_NODE,
    DELTA_BASE,
    GENERATORS,
    LINES,
    LOAD_CHARACTERISTICS,
    LOADS,
    RASTR,
    SHUNTS,
    TRANSFORMERS,
    U_BASE,
    U_NOM,
)


@pytest.fixture(scope="session")
def data():
    return {
        "U_NOM": U_NOM, "BASE_NODE": BASE_NODE, "U_BASE": U_BASE, "DELTA_BASE": DELTA_BASE,
        "GENERATORS": GENERATORS, "LOADS": LOADS, "LOAD_CHARACTERISTICS": LOAD_CHARACTERISTICS,
        "SHUNTS": SHUNTS, "LINES": LINES, "TRANSFORMERS": TRANSFORMERS, "RASTR": RASTR,
    }
