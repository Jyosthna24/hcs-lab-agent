import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from labagent import (Agent, AgentError, Orchestrator, RunDB, Tool, ToolError,  # noqa: E402
                      check_design, design_plate, write_plate_map)
from labagent.agents import db_tools, designer, planner, qc_reviewer  # noqa: E402
from labagent.demo import make_demo_db  # noqa: E402
from labagent.llm import Reply, ScriptedLLM, call, say  # noqa: E402


@pytest.fixture
def db(tmp_path):
    return RunDB(make_demo_db(tmp_path / "runs.sqlite"))


# ---------------------------------------------------------------- tools
def test_plate_design_respects_edges_and_capacity():
    d = design_plate([{"name": "A", "replicates": 30}, {"name": "B", "replicates": 30}], 96, exclude_edges=True)
    assert len(d.wells) == 60 and not any(w[0] in "AH" or w[1:] in ("01", "12") for w in d.wells)
    assert len(d.excluded) == 36
    with pytest.raises(ToolError, match="only 60 usable"):
        design_plate([{"name": "A", "replicates": 61}], 96, exclude_edges=True)
    assert len(design_plate([{"name": "A", "replicates": 61}], 96, exclude_edges=False).wells) == 61


def test_plate_design_is_randomised_but_reproducible():
    conds = [{"name": n, "replicates": 4} for n in "ABCD"]
    a, b = design_plate(conds, seed=1), design_plate(conds, seed=1)
    blocked = design_plate(conds, randomise=False)
    assert a.wells == b.wells and a.wells != blocked.wells


def test_design_rules():
    d = design_plate([{"name": "POS", "replicates": 2}, {"name": "NEG", "replicates": 4},
                      {"name": "X", "replicates": 1}])
    problems = check_design(d, "POS", "NEG")
    assert any("'POS' has 2 wells" in p for p in problems)
    assert any("without replicates: X" in p for p in problems)
    with pytest.raises(ToolError):
        design_plate([{"name": "A", "replicates": 2}, {"name": "A", "replicates": 2}])


def test_design_rules_catch_layout_faults():
    from labagent.tools import PlateDesign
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


def test_randomised_designs_always_pass_spatial_rules():
    from labagent.tools import spatial_problems
    for seed in range(50):
        d = design_plate([{"name": n, "replicates": 3} for n in "ABCDEFGH"], seed=seed)
        assert spatial_problems(d) == [], (seed, spatial_problems(d))


def test_plate_map_csv_matches_automation_format(tmp_path):
    d = design_plate([{"name": "WT_DMSO", "replicates": 3}], 96)
    rows = list(csv.reader(open(write_plate_map(d, tmp_path / "pm.csv"))))
    assert rows[0][1:] == [str(i) for i in range(1, 13)] and [r[0] for r in rows[1:]] == list("ABCDEFGH")
    assert sum(cell == "WT_DMSO" for r in rows[1:] for cell in r[1:]) == 3


def test_run_db_queries_find_the_planted_signals(db):
    qc = db.qc_history("AACn_43", 20)
    assert qc[-1]["zprime"] == pytest.approx(0.12) and qc[0]["run_id"] < qc[-1]["run_id"]
    drug = {r["condition"]: r for r in db.condition_results("AACn_43")}["F508del_DrugA"]
    assert drug["n_runs"] == 2 and drug["max_run_mean"] - drug["min_run_mean"] > 3
    assert db.failed_wells(5)[0]["well"] == "E05" and db.failed_wells(5)[0]["times"] == 5
    with pytest.raises(ToolError, match="Known"):
        db.qc_history("nope", 5)


def _check_strict(schema):
    if schema.get("type") == "object":
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        for s in schema["properties"].values():
            _check_strict(s)
    if schema.get("type") == "array":
        _check_strict(schema["items"])


def test_every_tool_schema_is_strict_compatible(db, tmp_path):
    for a in (qc_reviewer(db, None), planner(db, None), designer(None, tmp_path)):
        for t in a.tools + [a.submit]:
            spec = t.spec()
            assert spec["strict"] is True
            _check_strict(spec["input_schema"])


# ---------------------------------------------------------------- agent loop
def _echo_agent(llm, max_steps=5):
    return Agent("t", "sys", [Tool("echo", "echo", {"type": "object", "properties": {"x": {"type": "integer"}},
                                                   "required": ["x"], "additionalProperties": False},
                                   lambda x: {"x2": x * 2})],
                 Tool("submit", "done", {"type": "object", "properties": {"answer": {"type": "integer"}},
                                         "required": ["answer"], "additionalProperties": False},
                      lambda answer: {"answer": answer}), llm, max_steps)


def test_agent_runs_tools_and_returns_submission():
    llm = ScriptedLLM([call("echo", {"x": 21}, id="t1"), call("submit", {"answer": 42})])
    agent = _echo_agent(llm)
    assert agent.run("double 21") == {"answer": 42}
    sent = llm.requests[1]["messages"][-1]["content"][0]
    assert sent["tool_use_id"] == "t1" and json.loads(sent["content"]) == {"x2": 42}
    assert [e["event"] for e in agent.trace] == ["task", "tool", "submit"]


def test_agent_recovers_from_bad_tool_calls_and_prose():
    llm = ScriptedLLM([call("nonexistent", {}, id="t1"), say("I think the answer is 4."),
                       call("echo", {"x": "not a number"}, id="t2"), call("submit", {"answer": 4})])
    agent = _echo_agent(llm)
    assert agent.run("go") == {"answer": 4}
    first_result = llm.requests[1]["messages"][-1]["content"][0]
    assert first_result["is_error"] and "unknown tool" in first_result["content"]
    assert "submit" in llm.requests[2]["messages"][-1]["content"]          # nudged to submit
    assert any(e.get("error") for e in agent.trace if e["event"] == "tool")


def test_agent_stops_on_refusal_and_step_limit():
    with pytest.raises(AgentError, match="declined"):
        _echo_agent(ScriptedLLM([Reply([], "refusal")])).run("x")
    with pytest.raises(AgentError, match="no result after 3 steps"):
        _echo_agent(ScriptedLLM([call("echo", {"x": i}, id=f"t{i}") for i in range(3)]), 3).run("x")


# ---------------------------------------------------------------- multi-agent end to end
def test_orchestrator_end_to_end(db, tmp_path):
    qc_llm = ScriptedLLM([
        call("get_qc_history", {"readout": "AACn_43", "last_n": 10}, text="Checking Z' trend first."),
        call("get_failed_wells", {"last_n_runs": 5}),
        call("submit_qc_review", {"status": "action_needed",
                                  "findings": ["Z' fell from 0.57 to 0.12 over the last 3 runs",
                                               "E05 failed acquisition in 5/5 recent runs"],
                                  "recommendation": "Add control replicates; avoid E05."}),
    ])
    plan = {"objective": "Resolve F508del_DrugA response while re-checking assay window",
            "conditions": [{"name": "WT_DMSO", "replicates": 6, "rationale": "positive control, extra for Z'"},
                           {"name": "F508del_DMSO", "replicates": 6, "rationale": "negative control"},
                           {"name": "F508del_DrugA", "replicates": 8, "rationale": "2 runs only, range 5.5-9.5"}],
            "positive_control": "WT_DMSO", "negative_control": "F508del_DMSO",
            "rationale": "DrugA is the most uncertain condition; more controls restore QC confidence."}
    plan_llm = ScriptedLLM([call("get_condition_results", {"readout": "AACn_43"}), call("submit_plan", plan)])
    bad = [{"name": "WT_DMSO", "replicates": 2}, {"name": "F508del_DMSO", "replicates": 6},
           {"name": "F508del_DrugA", "replicates": 8}]
    good = [{"name": "WT_DMSO", "replicates": 6}] + bad[1:]
    args = {"plate_format": 96, "exclude_edges": True, "positive_control": "WT_DMSO",
            "negative_control": "F508del_DMSO"}
    design_llm = ScriptedLLM([
        call("submit_design", {"notes": "premature"}, id="d0"),                  # rejected: no design yet
        call("design_and_check", {"conditions": bad, **args}, id="d1"),          # has a problem
        call("submit_design", {"notes": "still broken"}, id="d2"),               # rejected: problems
        call("design_and_check", {"conditions": good, **args}, id="d3"),
        call("submit_design", {"notes": "Edges excluded; 20 wells, randomised."}, id="d4"),
    ])
    out = tmp_path / "proposal"
    result = Orchestrator(db, out, {"qc_reviewer": qc_llm, "planner": plan_llm, "designer": design_llm}
                          ).run("Decide the next plate for the DrugA study")

    assert result["qc_review"]["status"] == "action_needed"
    assert result["design"]["counts"] == {"WT_DMSO": 6, "F508del_DMSO": 6, "F508del_DrugA": 8}
    assert "0.12" in plan_llm.requests[0]["messages"][0]["content"]            # QC handed to planner
    assert "F508del_DrugA" in design_llm.requests[0]["messages"][0]["content"]  # plan handed to designer
    rejected = [json.loads(l) for l in open(out / "trace.jsonl") if '"submit_rejected"' in l]
    assert len(rejected) == 2
    for f in ("plan.json", "plate_map.csv", "report.md", "trace.jsonl"):
        assert (out / f).exists()
    report = (out / "report.md").read_text()
    assert "ACTION_NEEDED" in report and "F508del_DrugA | 8" in report
