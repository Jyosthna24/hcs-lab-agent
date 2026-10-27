"""Deterministic tools the agents call. The LLM decides WHAT to do; this code does it.

Every tool takes plain JSON-able arguments and returns JSON-able results, so the
same functions back the live Claude agents, the fake model used in tests, and
any human calling them directly.

Data source: the SQLite run database written by hcs-lab-automation (`--db`).
"""
from __future__ import annotations

import csv
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

ROWS = "ABCDEFGHIJKLMNOP"
PLATES = {96: (8, 12), 384: (16, 24)}


class ToolError(ValueError):
    """Raised for bad tool input; reported back to the model as an error result."""


# ---------------------------------------------------------------- run database
@dataclass
class RunDB:
    path: Path

    def _q(self, sql: str, params=()) -> list[dict]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()

    def list_readouts(self) -> list[str]:
        return [r["readout"] for r in self._q("SELECT DISTINCT readout FROM plate_qc ORDER BY readout")]

    def qc_history(self, readout: str, last_n: int = 20) -> list[dict]:
        rows = self._q(
            """SELECT r.run_id, r.run_name, r.recorded_at, r.instrument, q.plate,
                      ROUND(q.zprime, 3) AS zprime, ROUND(q.ssmd, 2) AS ssmd, q.verdict,
                      q.median_cells_per_well
               FROM plate_qc q JOIN runs r USING (run_id)
               WHERE q.readout = ? ORDER BY r.run_id DESC LIMIT ?""", (readout, int(last_n)))
        if not rows:
            raise ToolError(f"no QC history for readout '{readout}'. Known: {self.list_readouts()}")
        return rows[::-1]

    def condition_results(self, readout: str) -> list[dict]:
        rows = self._q(
            """SELECT condition, COUNT(*) AS n_runs, ROUND(AVG(mean), 4) AS mean_of_runs,
                      ROUND(MIN(mean), 4) AS min_run_mean, ROUND(MAX(mean), 4) AS max_run_mean,
                      SUM(n_wells) AS total_wells
               FROM results WHERE readout = ? GROUP BY condition ORDER BY condition""", (readout,))
        if not rows:
            raise ToolError(f"no results for readout '{readout}'")
        return rows

    def failed_wells(self, last_n_runs: int = 5) -> list[dict]:
        return self._q(
            """SELECT w.well, w.status, COUNT(*) AS times
               FROM well_status w
               WHERE w.run_id IN (SELECT run_id FROM runs ORDER BY run_id DESC LIMIT ?)
                 AND w.status != 'analysed'
               GROUP BY w.well, w.status ORDER BY times DESC""", (int(last_n_runs),))


# ---------------------------------------------------------------- plate design
@dataclass
class PlateDesign:
    plate_format: int
    wells: dict[str, str] = field(default_factory=dict)        # well -> condition
    excluded: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.wells.values():
            out[c] = out.get(c, 0) + 1
        return out


def _well(r: int, c: int) -> str:
    return f"{ROWS[r]}{c + 1:02d}"


def design_plate(conditions: list[dict], plate_format: int = 96, exclude_edges: bool = True,
                 randomise: bool = True, seed: int = 0) -> PlateDesign:
    """Lay out conditions on a plate.

    conditions: [{"name": "WT_DMSO", "replicates": 4}, ...]
    exclude_edges: leave the outer ring empty (edge/evaporation effects)
    randomise: spread replicates across the plate rather than in blocks,
               so plate position cannot masquerade as a treatment effect
    """
    if plate_format not in PLATES:
        raise ToolError("plate_format must be 96 or 384")
    if not conditions:
        raise ToolError("at least one condition is required")
    names = [c.get("name", "").strip() for c in conditions]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ToolError("condition names must be non-empty and unique")
    reps = []
    for c in conditions:
        r = int(c.get("replicates", 0))
        if r < 1:
            raise ToolError(f"{c.get('name')}: replicates must be >= 1")
        reps.append(r)

    n_rows, n_cols = PLATES[plate_format]
    usable = [(r, c) for r in range(n_rows) for c in range(n_cols)
              if not exclude_edges or (0 < r < n_rows - 1 and 0 < c < n_cols - 1)]
    need = sum(reps)
    if need > len(usable):
        raise ToolError(f"{need} wells requested but only {len(usable)} usable "
                        f"({plate_format}-well, edges {'excluded' if exclude_edges else 'included'})")

    labels = [n for n, k in zip(names, reps) for _ in range(k)]
    if randomise:
        random.Random(seed).shuffle(labels)
    design = PlateDesign(plate_format)
    for (r, c), label in zip(usable, labels):
        design.wells[_well(r, c)] = label
    if exclude_edges:
        design.excluded = [_well(r, c) for r in range(n_rows) for c in range(n_cols)
                           if (r, c) not in set(usable)]
    return design


def write_plate_map(design: PlateDesign, path: Path) -> Path:
    """Grid CSV in the format hcs-lab-automation's `prepare` step reads."""
    n_rows, n_cols = PLATES[design.plate_format]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([""] + [str(c) for c in range(1, n_cols + 1)])
        for r in range(n_rows):
            w.writerow([ROWS[r]] + [design.wells.get(_well(r, c), "") for c in range(n_cols)])
    return path


def check_design(design: PlateDesign, positive_control: str, negative_control: str,
                 min_control_replicates: int = 3) -> list[str]:
    """Rules a reviewer would apply before a plate is run. Empty list = OK."""
    problems = []
    counts = design.counts()
    for ctrl in (positive_control, negative_control):
        if counts.get(ctrl, 0) < min_control_replicates:
            problems.append(f"control '{ctrl}' has {counts.get(ctrl, 0)} wells; "
                            f"need >= {min_control_replicates} for Z'/SSMD")
    singletons = [c for c, k in counts.items() if k < 2]
    if singletons:
        problems.append(f"conditions without replicates: {', '.join(sorted(singletons))}")
    return problems
