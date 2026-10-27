"""Command line.

    python -m labagent demo-db runs.sqlite
    python -m labagent plan --db runs.sqlite --goal "..." -o proposal/        # live Claude agents
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agents import Orchestrator
from .demo import make_demo_db
from .tools import RunDB


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="labagent", description="Multi-agent experiment planning for HCS.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo-db", help="write a synthetic run database")
    d.add_argument("path", type=Path)
    p = sub.add_parser("plan", help="QC review -> plan -> plate design, with Claude agents")
    p.add_argument("--db", type=Path, required=True, help="run database from hcs-lab-automation --db")
    p.add_argument("--goal", required=True)
    p.add_argument("-o", "--outdir", type=Path, default=Path("proposal"))
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    a = ap.parse_args(argv)

    if a.cmd == "demo-db":
        print(f"wrote {make_demo_db(a.path)}")
        return 0

    from .llm import ClaudeLLM
    llm = ClaudeLLM(effort=a.effort)
    result = Orchestrator(RunDB(a.db), a.outdir, {"qc_reviewer": llm, "planner": llm, "designer": llm}).run(a.goal)
    print(f"QC: {result['qc_review']['status']}  |  plan: {len(result['plan']['conditions'])} conditions"
          f"  |  plate map: {result['design']['plate_map']}")
    print(f"report: {a.outdir / 'report.md'}   trace: {a.outdir / 'trace.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
