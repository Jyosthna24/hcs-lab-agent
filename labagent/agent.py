"""A tool-using agent: the manual agentic loop over the Messages API.

The agent keeps calling tools until it calls its `submit_*` tool (its structured
final answer) or runs out of steps. Every request, tool call and result is
written to a trace so a scientist can audit exactly how a decision was reached.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .llm import LLM


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[..., object]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": self.schema, "strict": True}


class AgentError(RuntimeError):
    pass


@dataclass
class Agent:
    name: str
    system: str
    tools: list[Tool]
    submit: Tool                       # calling this ends the run with a structured result
    llm: LLM
    max_steps: int = 12
    trace: list[dict] = field(default_factory=list)

    def _log(self, kind: str, **data):
        self.trace.append({"agent": self.name, "event": kind, **data})

    def run(self, task: str) -> dict:
        tools = {t.name: t for t in self.tools + [self.submit]}
        messages: list = [{"role": "user", "content": task}]
        self._log("task", text=task)

        for step in range(1, self.max_steps + 1):
            reply = self.llm.create(system=self.system, messages=messages,
                                    tools=[t.spec() for t in tools.values()])
            if reply.stop_reason == "refusal":
                self._log("refusal")
                raise AgentError(f"{self.name}: model declined the request")
            if reply.stop_reason == "max_tokens":
                raise AgentError(f"{self.name}: response truncated (max_tokens)")
            for b in reply.content:
                if b.type == "text" and b.text:
                    self._log("thought", step=step, text=b.text)

            calls = [b for b in reply.content if b.type == "tool_use"]
            if not calls:
                # The model answered in prose instead of submitting: nudge it once more.
                messages.append({"role": "assistant", "content": reply.content})
                messages.append({"role": "user", "content":
                                 f"Please finish by calling the `{self.submit.name}` tool."})
                continue

            messages.append({"role": "assistant", "content": reply.content})
            results = []
            for c in calls:
                args = c.input if isinstance(c.input, dict) else json.loads(c.input)
                if c.name == self.submit.name:
                    try:
                        out = self.submit.fn(**args)
                    except Exception as e:                # e.g. design still has problems: let it fix them
                        self._log("submit_rejected", step=step, args=args, error=str(e))
                        results.append({"type": "tool_result", "tool_use_id": c.id,
                                        "content": f"{type(e).__name__}: {e}", "is_error": True})
                        continue
                    self._log("submit", step=step, args=args)
                    return out if isinstance(out, dict) else {"result": out}
                tool = tools.get(c.name)
                try:
                    if tool is None:
                        raise ValueError(f"unknown tool '{c.name}'")
                    out = tool.fn(**args)
                    payload, err = json.dumps(out, default=str), False
                except Exception as e:                    # report, don't crash: the model can recover
                    payload, err = f"{type(e).__name__}: {e}", True
                self._log("tool", step=step, tool=c.name, args=args, error=err, result=payload[:2000])
                results.append({"type": "tool_result", "tool_use_id": c.id,
                                "content": payload, **({"is_error": True} if err else {})})
            # all results from one turn go back in ONE user message
            messages.append({"role": "user", "content": results})

        raise AgentError(f"{self.name}: no result after {self.max_steps} steps")
