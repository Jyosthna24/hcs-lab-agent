# hcs-lab-agent

![tests](https://github.com/Jyosthna24/hcs-lab-agent/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Claude](https://img.shields.io/badge/LLM-Claude%20Opus%205.5-orange)
![License](https://img.shields.io/badge/license-MIT-green)

> **Status:** used in my PhD CFTR screening — the agents' plate proposals were run on real plates on two microscopes (ImageXpress and Opera Phenix), each reviewed before execution. The repo ships a synthetic-data demo and CI, so it runs without any lab data.

**A multi-agent AI system that plans the next high-content screening experiment from your lab's own run history.** Three LLM agents (QC reviewer, planner and plate designer) reason over real assay-quality and results data through tools, coordinated by an orchestrator. The output is a reviewed plan and a plate map that the lab-automation pipeline can run directly.

It builds on my [hcs-lab-automation](https://github.com/Jyosthna24/hcs-lab-automation) project, which records every screening run (Z′, SSMD, per-condition results, failed wells) in a SQLite database. This repo adds the **agentic layer** on top of that database: from "what happened" to "what should we run next, and why".

```
               run database (hcs-lab-automation --db)
                    │            │             │
        ┌───────────▼──┐  ┌──────▼──────┐  ┌───▼────────────┐
 goal ─►│ QC reviewer  │─►│  Planner    │─►│ Plate designer │─► plan.json · plate_map.csv · report.md
        │ Z′/SSMD trend│  │ most        │  │ randomised     │        trace.jsonl (every step)
        │ failing wells│  │ informative │  │ layout + rules │
        └──────────────┘  │ conditions  │  └───────┬────────┘
                          └─────────────┘          └─► plate map ─► hcs-lab-automation prepare
```

## How it works

| Agent | Tools it can call | Hands on |
|---|---|---|
| **QC reviewer** | `get_qc_history`, `get_failed_wells`, `list_readouts` | Status (ok / warning / action needed), findings quoting the numbers, a recommendation |
| **Planner** | `get_condition_results`, `get_qc_history`, `list_readouts` | Objective, conditions with replicates and a data-grounded rationale for each, controls |
| **Plate designer** | `design_and_check` (layout + design rules) | A plate map that passes deterministic rules: controls ≥ 3 replicates and distinct, no unreplicated conditions, every well real and used once, no condition confined to one row or column, controls not only on edge wells, edges excluded, randomised positions |
| **Orchestrator** | runs the three in order | Passes each agent's structured output to the next; writes the plan, plate map, report and full trace |

**Design choices**
- **The LLM decides, deterministic code acts.** Agents only call tools. Database queries, plate layout and rule checks are plain, tested Python, so numbers are never hallucinated and every action is reproducible.
- **Structured hand-offs.** Each agent ends by calling a `submit_*` tool with a strict JSON schema (`strict: true`), so the next agent always receives well-formed input.
- **Self-correction.** Tool errors and rejected submissions (for example, "control has 2 wells; need ≥ 3") go back to the agent as error results, so it fixes its design and re-checks rather than crashing.
- **Auditable.** Every reasoning step, tool call, argument and result is written to `trace.jsonl`, so a scientist can see exactly why a plate was proposed.
- **Safe defaults.** A step limit per agent, handling of refusals and truncation, read-only database access, and a human review of the proposal before anything is run.
- **Model:** Claude Opus 5.5 through the official Anthropic SDK, with adaptive thinking, an adjustable effort level and server-side refusal fallback. The model client sits behind a small interface, so each agent can use a different model or effort level.

**All deterministic gates in one place:** [`tests/deterministic_gates/`](tests/deterministic_gates/README.md)

## Tested with a scripted model
The test suite drives the real agent loop and orchestrator with a **scripted model** that replays tool calls, so CI checks the agentic behaviour itself on every push:
- tool results are routed back with the correct `tool_use_id`
- unknown tools, bad arguments and prose-instead-of-submit are recovered from
- refusals and the step limit stop the run cleanly
- in a full three-agent run, the QC findings reach the planner, the plan reaches the designer, a design that breaks the rules is rejected twice and then fixed, and all four outputs are written
- every tool schema satisfies strict-mode requirements

The plate-design and database tools have their own unit tests, run against a synthetic run database with planted signals: Z′ drift, a repeatedly failing well, and an under-sampled drug condition.

## Usage

```bash
pip install -r requirements.txt
python -m labagent demo-db runs.sqlite                     # synthetic history, or use hcs-lab-automation's --db
ant auth login                                             # or set ANTHROPIC_API_KEY
python -m labagent plan --db runs.sqlite -o proposal \
    --goal "Decide the next plate for the DrugA dose study"
```

Outputs in `proposal/`: `report.md` (QC review, plan table, plate summary), `plan.json`, `plate_map.csv` (feeds straight into `hcsauto prepare`) and `trace.jsonl`.

## Layout
```
labagent/
  agent.py      the agentic loop: tool calls, error recovery, structured submit, trace
  agents.py     QC reviewer, planner, designer, orchestrator, report
  tools.py      run-database queries, plate layout, design rules, plate-map writer
  llm.py        Claude client (Anthropic SDK) and a scripted model for tests
  demo.py       synthetic run database
tests/          pytest suite (runs in GitHub Actions)
```

## Skills demonstrated
Agentic AI · multi-agent orchestration · LLM tool use and structured outputs · Anthropic Claude API · experimental design · assay QC · lab automation integration · testing LLM systems with scripted models · auditability

---
*Part of my lab automation portfolio. See also [hcs-lab-automation](https://github.com/Jyosthna24/hcs-lab-automation) and my [GitHub profile](https://github.com/Jyosthna24).*
