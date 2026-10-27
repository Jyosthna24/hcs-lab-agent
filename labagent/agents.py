"""The three specialist agents and the orchestrator that coordinates them.

    QC reviewer  -> is the assay healthy? (Z'/SSMD trends, failing wells)
    Planner      -> what should the next plate test, and why?
    Designer     -> lay it out on a real plate that passes design rules
    Orchestrator -> runs them in order, hands each one the previous result,
                    and writes the plan, plate map, report and full trace
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .agent import Agent, Tool
from .llm import LLM
from .tools import RunDB, ToolError, check_design, design_plate, write_plate_map


def _obj(props: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": props,
            "required": list(props) if required is None else required, "additionalProperties": False}


STR, INT, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}


def db_tools(db: RunDB) -> dict[str, Tool]:
    return {
        "list_readouts": Tool("list_readouts", "List the readouts recorded in the run database.",
                              _obj({}), lambda: db.list_readouts()),
        "get_qc_history": Tool(
            "get_qc_history",
            "Per-plate assay quality (Z'-factor, SSMD, PASS/CHECK/FAIL verdict, cells per well) for the "
            "most recent runs, oldest first. Z' >= 0.5 is excellent, > 0 acceptable.",
            _obj({"readout": STR, "last_n": INT}), lambda readout, last_n: db.qc_history(readout, last_n)),
        "get_condition_results": Tool(
            "get_condition_results",
            "Mean readout per condition across all recorded runs, with run-to-run range.",
            _obj({"readout": STR}), lambda readout: db.condition_results(readout)),
        "get_failed_wells": Tool(
            "get_failed_wells",
            "Wells that failed acquisition or were not acquired in recent runs, with counts.",
            _obj({"last_n_runs": INT}), lambda last_n_runs: db.failed_wells(last_n_runs)),
    }


# ---------------------------------------------------------------- agents
def qc_reviewer(db: RunDB, llm: LLM) -> Agent:
    t = db_tools(db)
    submit = Tool(
        "submit_qc_review", "Submit your QC assessment. Call this exactly once, at the end.",
        _obj({"status": {"type": "string", "enum": ["ok", "warning", "action_needed"]},
              "findings": {"type": "array", "items": STR},
              "recommendation": STR}),
        lambda status, findings, recommendation: {"status": status, "findings": findings,
                                                  "recommendation": recommendation})
    return Agent(
        name="qc_reviewer", llm=llm, submit=submit,
        tools=[t["list_readouts"], t["get_qc_history"], t["get_failed_wells"]],
        system=("You are an assay QC scientist reviewing a high-content screening campaign. "
                "Use the tools to inspect Z'-factor and SSMD trends and failing wells. Look for drift "
                "across runs, plates that failed, and wells that repeatedly fail acquisition. Base every "
                "finding on numbers from the tools and quote them. Then call submit_qc_review."))


def planner(db: RunDB, llm: LLM) -> Agent:
    t = db_tools(db)
    cond = _obj({"name": STR, "replicates": INT, "rationale": STR})
    submit = Tool(
        "submit_plan", "Submit the plan for the next plate. Call this exactly once, at the end.",
        _obj({"objective": STR, "conditions": {"type": "array", "items": cond},
              "positive_control": STR, "negative_control": STR, "rationale": STR}),
        lambda **plan: plan)
    return Agent(
        name="planner", llm=llm, submit=submit,
        tools=[t["list_readouts"], t["get_condition_results"], t["get_qc_history"]],
        system=("You are an experimental-design scientist. Given a goal and a QC review, decide what "
                "the next plate should test so that it is the most informative experiment available. "
                "Use the tools to see which conditions are well characterised and which are uncertain "
                "(few runs, wide run-to-run range). Always include positive and negative controls with "
                "at least 3 replicates each. If QC flagged problems, address them in the design. Give a "
                "short rationale per condition grounded in the data, then call submit_plan."))


def designer(llm: LLM, out_dir: Path) -> Agent:
    state: dict = {}

    def design_and_check(conditions, plate_format, exclude_edges, positive_control, negative_control):
        d = design_plate(conditions, plate_format, exclude_edges)
        problems = check_design(d, positive_control, negative_control)
        state.update(design=d, problems=problems)
        return {"wells_used": len(d.wells), "counts": d.counts(), "problems": problems,
                "excluded_edge_wells": len(d.excluded)}

    def submit_design(notes):
        if "design" not in state:
            raise ToolError("call design_and_check first")
        if state["problems"]:
            raise ToolError(f"design still has problems: {state['problems']}")
        path = write_plate_map(state["design"], Path(out_dir) / "plate_map.csv")
        return {"plate_map": str(path), "counts": state["design"].counts(),
                "plate_format": state["design"].plate_format, "notes": notes}

    cond = _obj({"name": STR, "replicates": INT})
    return Agent(
        name="designer", llm=llm,
        tools=[Tool("design_and_check",
                    "Lay out conditions on a 96- or 384-well plate (randomised positions, optional edge "
                    "exclusion) and check it against design rules. Returns counts and any problems.",
                    _obj({"conditions": {"type": "array", "items": cond}, "plate_format": INT,
                          "exclude_edges": BOOL, "positive_control": STR, "negative_control": STR}),
                    design_and_check)],
        submit=Tool("submit_design", "Write the final plate map. Only succeeds when the last design "
                    "has no problems. Call this exactly once, at the end.", _obj({"notes": STR}),
                    submit_design),
        system=("You are a lab automation scientist turning an experimental plan into a plate layout. "
                "Exclude edge wells unless the plan cannot fit. Fix any problems design_and_check "
                "reports (adjust replicates or plate format) and re-check before calling submit_design."))


# ---------------------------------------------------------------- orchestrator
@dataclass
class Orchestrator:
    db: RunDB
    out_dir: Path
    llm_for: dict                      # agent name -> LLM (lets each agent use its own model/effort)

    def run(self, goal: str) -> dict:
        out = Path(self.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        agents = [qc_reviewer(self.db, self.llm_for["qc_reviewer"]),
                  planner(self.db, self.llm_for["planner"]),
                  designer(self.llm_for["designer"], out)]
        qc_agent, plan_agent, design_agent = agents
        try:
            qc = qc_agent.run(f"Review assay quality before the next experiment. Goal: {goal}")
            plan = plan_agent.run(f"Goal: {goal}\n\nQC review:\n{json.dumps(qc, indent=2)}")
            design = design_agent.run(f"Lay out this plan on a plate:\n{json.dumps(plan, indent=2)}")
        finally:
            with open(out / "trace.jsonl", "w", encoding="utf-8") as fh:
                for a in agents:
                    for e in a.trace:
                        fh.write(json.dumps(e, default=str) + "\n")

        result = {"goal": goal, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "qc_review": qc, "plan": plan, "design": design}
        (out / "plan.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out / "report.md").write_text(render_report(result), encoding="utf-8")
        return result


def render_report(r: dict) -> str:
    qc, plan, design = r["qc_review"], r["plan"], r["design"]
    lines = [f"# Next-experiment proposal", "", f"**Goal:** {r['goal']}", "",
             f"## 1. QC review: {qc['status'].upper()}", *[f"- {f}" for f in qc["findings"]],
             f"", f"**Recommendation:** {qc['recommendation']}", "",
             f"## 2. Plan", f"**Objective:** {plan['objective']}", "",
             "| Condition | Replicates | Rationale |", "|---|---|---|",
             *[f"| {c['name']} | {c['replicates']} | {c['rationale']} |" for c in plan["conditions"]],
             "", f"Controls: positive **{plan['positive_control']}**, negative **{plan['negative_control']}**",
             "", f"{plan['rationale']}", "",
             f"## 3. Plate design ({design['plate_format']}-well)",
             f"Plate map: `{Path(design['plate_map']).name}` (ready for hcs-lab-automation `prepare`)", "",
             *[f"- {k}: {v} wells" for k, v in design["counts"].items()], "",
             f"{design['notes']}", "",
             "_Generated by hcs-lab-agent. Full decision trace in `trace.jsonl`; review before running._"]
    return "\n".join(lines) + "\n"
