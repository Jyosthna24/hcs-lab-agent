"""Deterministic gates on the plate designer's output: a layout is rejected by
code, not by the model, if it breaks a design rule. See README.md in this folder."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from labagent import ToolError, check_design, design_plate  # noqa: E402
from labagent.tools import PlateDesign, spatial_problems  # noqa: E402


def test_controls_and_replicates_gate():
    d = design_plate([{"name": "POS", "replicates": 2}, {"name": "NEG", "replicates": 4},
                      {"name": "X", "replicates": 1}])
    problems = check_design(d, "POS", "NEG")
    assert any("'POS' has 2 wells" in p for p in problems)
    assert any("without replicates: X" in p for p in problems)
    with pytest.raises(ToolError):
        design_plate([{"name": "A", "replicates": 2}, {"name": "A", "replicates": 2}])


def test_layout_gate_catches_each_fault():
    ok = design_plate([{"name": n, "replicates": 6} for n in ("POS", "NEG", "DRUG")], seed=3)
    assert check_design(ok, "POS", "NEG") == [], check_design(ok, "POS", "NEG")
    blocked = design_plate([{"name": n, "replicates": 4} for n in ("POS", "NEG")], randomise=False)
    assert any("single row or column" in p for p in check_design(blocked, "POS", "NEG"))
    hand = PlateDesign(96, wells={"A01": "POS", "A12": "POS", "H01": "POS", "Z99": "NEG",
                                  "B02": "NEG", "C03": "NEG", "D05": "NEG"}, excluded=["A01"])
    problems = " | ".join(check_design(hand, "POS", "NEG"))
    for expected in ("not on a 96-well plate: Z99", "excluded wells were assigned", "only on edge wells"):
        assert expected in problems, (expected, problems)
    assert any("same condition" in p for p in check_design(ok, "POS", "POS"))


def test_randomised_designs_always_pass_the_spatial_gate():
    for seed in range(50):
        d = design_plate([{"name": n, "replicates": 3} for n in "ABCDEFGH"], seed=seed)
        assert spatial_problems(d) == [], (seed, spatial_problems(d))
