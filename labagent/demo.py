"""Synthetic run database (same schema as hcs-lab-automation's `--db`), for demos and tests.

Planted features the agents should find:
  * Z'-factor drifting down over the last three runs
  * well E05 failing acquisition repeatedly
  * F508del_DrugA tested in only two runs, with a wide run-to-run range
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE runs (run_id INTEGER PRIMARY KEY AUTOINCREMENT, run_name TEXT, plate TEXT, instrument TEXT,
  recorded_at TEXT, status TEXT, n_wells INTEGER, n_cells INTEGER, pixel_size_um REAL, settings TEXT, run_folder TEXT);
CREATE TABLE plate_qc (run_id INTEGER, plate TEXT, readout TEXT, zprime REAL, ssmd REAL, verdict TEXT,
  median_cells_per_well REAL);
CREATE TABLE well_status (run_id INTEGER, well TEXT, condition TEXT, status TEXT, reason TEXT);
CREATE TABLE results (run_id INTEGER, condition TEXT, readout TEXT, mean REAL, sem REAL, n_wells INTEGER);
"""


def make_demo_db(path: Path | str, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    zprimes = [0.62, 0.58, 0.64, 0.60, 0.57, 0.41, 0.28, 0.12]          # drift at the end
    base = {"WT_DMSO": 12.0, "F508del_DMSO": 3.0, "F508del_ETI": 8.5}
    for i, z in enumerate(zprimes, 1):
        verdict = "PASS" if z >= 0.3 else "CHECK" if z > 0 else "FAIL"
        con.execute("INSERT INTO runs (run_name, plate, instrument, recorded_at, status, n_wells, n_cells) "
                    "VALUES (?,?,?,?,?,?,?)", (f"run{i}", f"Plate_{i}", "imagexpress",
                                               f"2026-0{1 + i // 3}-{10 + i:02d}T10:00:00",
                                               "ok" if verdict == "PASS" else "flagged", 16, 1500))
        for readout, scale in (("AACn_43", 1.0), ("logMemProx", 0.1)):
            con.execute("INSERT INTO plate_qc VALUES (?,?,?,?,?,?,?)",
                        (i, f"Plate_{i}", readout, z, 2.5 + 4 * z, verdict, 90.0))
            for cond, mu in base.items():
                con.execute("INSERT INTO results VALUES (?,?,?,?,?,?)",
                            (i, cond, readout, round(scale * (mu + rng.normal(0, 0.4)), 4), 0.3 * scale, 4))
            if i in (3, 6):
                con.execute("INSERT INTO results VALUES (?,?,?,?,?,?)",
                            (i, "F508del_DrugA", readout, round(scale * (5.5 if i == 3 else 9.5), 4),
                             1.2 * scale, 2))
        for w in ("B02", "C02", "D03"):
            con.execute("INSERT INTO well_status VALUES (?,?,?,?,?)", (i, w, "WT_DMSO", "analysed", ""))
        if i >= 4:
            con.execute("INSERT INTO well_status VALUES (?,?,?,?,?)",
                        (i, "E05", "F508del_ETI", "acquisition_fault", "incomplete image set"))
    con.commit()
    con.close()
    return path
