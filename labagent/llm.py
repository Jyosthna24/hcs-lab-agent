"""Model clients. `ClaudeLLM` calls the Anthropic Messages API; `ScriptedLLM` replays
canned responses so the agent logic is testable with no API key and no cost.

Both return objects with `.content` (blocks with .type/.text/.id/.name/.input)
and `.stop_reason`, the shape of an Anthropic `Message`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

MODEL = "claude-opus-5-5"


class LLM(Protocol):
    def create(self, *, system: str, messages: list, tools: list) -> Any: ...


class ClaudeLLM:
    """Claude via the official Anthropic SDK.

    * adaptive thinking (always on for this model); depth set with `effort`
    * server-side refusal fallback, so a policy decline is retried on another model
    * credentials from the environment (ANTHROPIC_API_KEY or an `ant auth login`
      profile) - never hard-coded
    """

    def __init__(self, model: str = MODEL, effort: str = "medium", max_tokens: int = 16000):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def create(self, *, system: str, messages: list, tools: list):
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )


# ---------------------------------------------------------------- test double
@dataclass
class Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class Reply:
    content: list
    stop_reason: str


def say(text: str) -> Reply:
    return Reply([Block("text", text=text)], "end_turn")


def call(name: str, input: dict, id: str | None = None, text: str = "") -> Reply:
    blocks = [Block("text", text=text)] if text else []
    blocks.append(Block("tool_use", id=id or f"toolu_{name}_{abs(hash(str(input))) % 10**6}",
                        name=name, input=input))
    return Reply(blocks, "tool_use")


class ScriptedLLM:
    """Returns pre-written replies in order, and records every request it saw."""

    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.requests: list[dict] = []

    def create(self, *, system: str, messages: list, tools: list):
        self.requests.append({"system": system, "messages": list(messages), "tools": tools})
        if not self.replies:
            raise RuntimeError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)
