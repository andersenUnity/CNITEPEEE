"""Сечения и утяжеление (задание 2)."""

import numpy as np
import pytest

import powerflow as pf
from input.scheme import scheme as input_scheme
from powerflow import weighting


@pytest.fixture(scope="module")
def scheme():
    return input_scheme


def test_sections(scheme):
    model = pf.build_model(scheme)
    assert weighting.section_split(model, {"name": "КС", "links": [(6, 3), (6, 8)]}) == (
        [1, 2, 3, 4, 5, 8], [6, 7])
    assert weighting.section_split(model, {"name": "не полное", "links": [(3, 6)]}) is None
    with pytest.raises(ValueError):
        weighting.section_split(model, {"name": "нет ветви", "links": [(1, 8)]})


def test_section_flow_direction(scheme):
    result = pf.solve(scheme)
    forward = weighting.section_flow(result, {"name": "a", "links": [(3, 4)]})
    backward = weighting.section_flow(result, {"name": "b", "links": [(4, 3)]})
    losses = pf.report.branch_table(result).loc["Линия 3-4", "dP, МВт"]
    assert forward > 0 and backward < 0 and forward + backward == pytest.approx(losses)


def test_weighting_finds_limit(scheme):
    sections = [{"name": "КС1", "links": [(6, 3), (6, 8)]}, {"name": "КС2", "links": [(3, 4)]}]
    trajectory = {"name": "ВИР", "dP_load": {5: 1}}
    result = weighting.weigh(scheme, trajectory, sections)
    t_limit = result["limit"]["t"]
    assert 50 < t_limit < 200
    flows = result["points"]["КС2"]
    assert flows.iloc[-1] > flows.iloc[0] + 50          # переток в КС2 вырос к пределу
    beyond = pf.solve(weighting.apply_trajectory(scheme, trajectory, t_limit + 1.0),
                      U0=result["limit_result"]["U"])
    U_nom = beyond["model"]["U_nom"]
    assert not beyond["converged"] or np.any(np.abs(beyond["U"]) < 0.5 * U_nom)
