# Deterministic gates

The agents (LLMs) decide what to do. Plain code decides whether their output is allowed. Every gate below is deterministic, with no LLM in the checking, and all of them run in CI on every push (`pytest -q`).

## 1. Plate design gates
Code: `check_design`, `spatial_problems` and `design_plate` in [`labagent/tools.py`](../../labagent/tools.py) · Tests: [`test_plate_gates.py`](test_plate_gates.py)

A layout from the plate designer is rejected if:

| Gate | Why it matters |
|---|---|
| A control has fewer than 3 wells | Z′ and SSMD need replicated controls |
| Positive and negative control are the same condition | No assay window to measure |
| A condition has no replicates | No estimate of variability |
| A well does not exist on the plate format, or is used twice | Physically impossible layout |
| An excluded (edge) well is given a condition | Breaks the edge-exclusion rule |
| A condition with 3 or more wells sits in a single row or column | Plate position would be confounded with treatment |
| A control sits only on edge wells | Evaporation bias on Z′ and SSMD |
| Duplicate or empty condition names, too many wells for the plate | Rejected before a layout is even made |

Randomised layouts are redrawn deterministically (seed, seed + 1, ...) until the spatial gate passes, so the same seed always gives the same plate.

## 2. Tool and agent-loop gates
Code: [`labagent/agent.py`](../../labagent/agent.py), [`labagent/tools.py`](../../labagent/tools.py) · Tests: [`../test_labagent.py`](../test_labagent.py)

| Gate | Blocks |
|---|---|
| Strict tool schemas | Any tool call whose arguments do not match the exact JSON schema (`strict: true`, no extra fields) |
| Tool input validation | Bad inputs (unknown readout, impossible plate request) are returned to the model as errors to correct, not executed |
| Numbers from code only | QC history, condition results and failed wells come from SQL queries, so the model never supplies a number itself |
| Step limit per agent | Runaway loops: the run stops cleanly at the limit |
| Structured hand-offs | Each agent must submit a schema-checked result before the next one starts |
| Full trace | Every tool call and decision is logged to `trace.jsonl` for audit |

## How these are tested without an API key
The agent loop is driven by a scripted model that replays fixed tool calls, so CI checks the gates and the agent plumbing on every push without calling a paid API. Model quality is a separate question from these gates.
