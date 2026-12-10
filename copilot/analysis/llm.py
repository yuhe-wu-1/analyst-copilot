"""Thin LLM wrapper: one forced tool call per request, disk-cached, token-counted.

Forcing a tool call (tool_choice = that tool) makes the model answer in the tool's JSON schema
instead of free text, so outputs can be validated rather than parsed out of prose.
Every response is cached by a hash of (model, system, message, tool): re-running costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Protocol

from copilot import config
from copilot.data.http import DiskCache

DEFAULT_MODEL = os.getenv("COPILOT_CHEAP_MODEL", "claude-haiku-4-5-20251001")
WRITER_MODEL = os.getenv("COPILOT_WRITER_MODEL", "claude-sonnet-5")


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __str__(self) -> str:
        return (f"{self.calls} API calls ({self.cached_calls} from cache), "
                f"{self.input_tokens:,} input + {self.output_tokens:,} output tokens")


class ToolLLM(Protocol):
    usage: Usage

    def call_tool(self, system: str, user: str, tool: dict) -> dict: ...

    def call_messages(self, system: str, messages: list[dict], tools: list[dict],
                      tool_choice: dict | None = None) -> dict:
        """One turn of a multi-turn tool conversation (the agent loop).

        Returns {"stop_reason": ..., "content": [block dicts]}. The content blocks are returned as
        plain dicts so they can be appended to `messages` unchanged: the API requires thinking
        blocks to be passed back exactly as received when the conversation continues. Cached like
        every other call, keyed on the whole conversation, so re-running a question is free.
        """
        import anthropic
        payload = {"messages": messages, "tools": tools, "tool_choice": tool_choice}
        key = self._key(system, json.dumps(payload, sort_keys=True, default=str), {"agent": True})
        cached = self.cache.get(key)
        if cached is not None:
            self.usage.cached_calls += 1
            return json.loads(cached)
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools)
        if tool_choice:
            kw["tool_choice"] = tool_choice
        try:
            resp = self._client.messages.create(**kw)
        except anthropic.AuthenticationError:
            raise SystemExit("\nThe API rejected the key. Got " + config.describe_key("ANTHROPIC_API_KEY") + ".") from None
        self.usage.calls += 1
        self.usage.input_tokens += resp.usage.input_tokens
        self.usage.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"The answer was cut off at the {self.max_tokens:,}-token limit.")
        out = {"stop_reason": resp.stop_reason,
               "content": [b.model_dump(exclude_none=True) for b in resp.content]}
        self.cache.put(key, json.dumps(out).encode())
        return out

    def call_text(self, system: str, user: str) -> str: ...


def _looks_real(key: str) -> bool:
    """Anthropic keys start with sk-ant- and are long. Anything else (empty, the .env.example
    placeholder) is treated as missing, so it can't silently override a key typed in."""
    return key.startswith("sk-ant-") and len(key) > 40


def save_key_to_env(key: str, path=None) -> None:
    """Write ANTHROPIC_API_KEY into .env, replacing any existing (or placeholder) line."""
    path = path or config.ENV_FILE
    lines = path.read_text().splitlines() if path.exists() else []
    lines = [ln for ln in lines if not ln.strip().lstrip("#").strip().startswith("ANTHROPIC_API_KEY")]
    lines.append(f"ANTHROPIC_API_KEY={key}")
    path.write_text("\n".join(lines) + "\n")
    try:
        path.chmod(0o600)                    # readable by you only
    except OSError:
        pass


def get_api_key(env_path=None) -> str:
    """The API key from the environment or .env; if missing and you're at a terminal, ask for it
    (hidden as you type) and offer to save it to .env. .env is in .gitignore, so it stays local."""
    import getpass
    import sys
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if _looks_real(key):
        return key
    if not sys.stdin.isatty():
        raise RuntimeError("No ANTHROPIC_API_KEY found. Put it in the .env file in the project folder.")
    print("\n  No API key found" + (" (the one in .env looks like a placeholder)" if key else "") + ".")
    for _ in range(3):
        key = getpass.getpass("  Paste your Anthropic API key (hidden, then press Enter): ").strip()
        if _looks_real(key):
            break
        print("  That doesn't look like an Anthropic key (it should start with sk-ant-). Try again.")
    else:
        raise RuntimeError("No valid API key entered.")
    os.environ["ANTHROPIC_API_KEY"] = key
    if input("  Save it to .env so you aren't asked again? [y/N] ").strip().lower() == "y":
        save_key_to_env(key, env_path)
        print("  Saved to .env (only readable by you, never uploaded: it's in .gitignore).")
    return key


@dataclass
class AnthropicLLM:
    model: str = DEFAULT_MODEL
    max_tokens: int = 4096
    # The API has no temperature or seed setting (anthropic SDK 1.x), so answers vary between runs
    # and can't be made repeatable. To MEASURE that variation, label the same changes again as an
    # independent sample: `sample` > 0 gives the call its own cache entry (it is not sent to the
    # API). Sample 0 uses the normal cache, so existing cached answers are reused.
    sample: int = 0
    cache: DiskCache = field(default_factory=lambda: DiskCache(config.STORE_DIR / "llm_cache"))
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self):
        import anthropic  # lazy: tests and non-LLM stages don't need the SDK or a key
        self._client = anthropic.Anthropic(api_key=get_api_key())

    def _key(self, system: str, user: str, tool: dict) -> str:
        parts = {"model": self.model, "system": system, "user": user, "tool": tool}
        if self.sample:                       # only when set, so sample 0 keeps the original cache keys
            parts["sample"] = self.sample
        blob = json.dumps(parts, sort_keys=True)
        return "llm:" + hashlib.sha256(blob.encode()).hexdigest()

    def call_tool(self, system: str, user: str, tool: dict) -> dict:
        key = self._key(system, user, tool)
        cached = self.cache.get(key)
        if cached is not None:
            self.usage.cached_calls += 1
            return json.loads(cached)
        import anthropic
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]},
            )
        except anthropic.AuthenticationError:
            raise SystemExit(
                "\nThe API rejected the key. Got " + config.describe_key("ANTHROPIC_API_KEY") + ".\n"
                "A full key is around 100 characters. Create a new key in the Console "
                "(Settings -> API keys), copy it with the copy button, paste it into .env, and save."
            ) from None
        self.usage.calls += 1
        self.usage.input_tokens += resp.usage.input_tokens
        self.usage.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"The answer was cut off at the {self.max_tokens:,}-token limit.")
        block = next(b for b in resp.content if b.type == "tool_use")
        self.cache.put(key, json.dumps(block.input).encode())
        return block.input

    def call_messages(self, system: str, messages: list[dict], tools: list[dict],
                      tool_choice: dict | None = None) -> dict:
        """One turn of a multi-turn tool conversation (the agent loop).

        Returns {"stop_reason": ..., "content": [block dicts]}. The content blocks are returned as
        plain dicts so they can be appended to `messages` unchanged: the API requires thinking
        blocks to be passed back exactly as received when the conversation continues. Cached like
        every other call, keyed on the whole conversation, so re-running a question is free.
        """
        import anthropic
        payload = {"messages": messages, "tools": tools, "tool_choice": tool_choice}
        key = self._key(system, json.dumps(payload, sort_keys=True, default=str), {"agent": True})
        cached = self.cache.get(key)
        if cached is not None:
            self.usage.cached_calls += 1
            return json.loads(cached)
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools)
        if tool_choice:
            kw["tool_choice"] = tool_choice
        try:
            resp = self._client.messages.create(**kw)
        except anthropic.AuthenticationError:
            raise SystemExit("\nThe API rejected the key. Got " + config.describe_key("ANTHROPIC_API_KEY") + ".") from None
        self.usage.calls += 1
        self.usage.input_tokens += resp.usage.input_tokens
        self.usage.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"The answer was cut off at the {self.max_tokens:,}-token limit.")
        out = {"stop_reason": resp.stop_reason,
               "content": [b.model_dump(exclude_none=True) for b in resp.content]}
        self.cache.put(key, json.dumps(out).encode())
        return out

    def call_text(self, system: str, user: str) -> str:
        """Free-text answer (used by the brief writer). Cached like tool calls."""
        import anthropic
        key = self._key(system, user, {"text": True})
        cached = self.cache.get(key)
        if cached is not None:
            self.usage.cached_calls += 1
            return cached.decode()
        try:
            resp = self._client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
            )
        except anthropic.AuthenticationError:
            raise SystemExit("\nThe API rejected the key. Got " + config.describe_key("ANTHROPIC_API_KEY") + ".") from None
        self.usage.calls += 1
        self.usage.input_tokens += resp.usage.input_tokens
        self.usage.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "max_tokens":
            # Not cached: a truncated answer would otherwise be served forever. Newer models can spend
            # part of the budget reasoning before they write, so long answers need headroom.
            raise RuntimeError(f"The answer was cut off at the {self.max_tokens:,}-token limit. "
                               f"Raise max_tokens (it is set where AnthropicLLM is created).")
        text = "".join(b.text for b in resp.content if b.type == "text")
        self.cache.put(key, text.encode())
        return text
