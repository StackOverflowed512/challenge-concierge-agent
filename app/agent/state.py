"""Agent state schema (Tech Spec section 4) plus a small PII vault."""
from __future__ import annotations

import re
from typing import Annotated, Any, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from ..privacy import mask_email


class AgentState(TypedDict, total=False):
    # --- fields required by the Tech Spec
    messages: Annotated[list[BaseMessage], add_messages]
    current_task: str
    plan: list[str]
    tool_results: list[dict]
    needs_human_input: bool
    final_output: str
    # --- supporting fields
    role: str                     # participant | jury
    intent: str                   # detected intent of the current request
    entities: dict                # extracted entities (persisted for multi-turn follow-ups)
    pending_intent: str           # intent waiting on missing information from the user
    pending_calls: list[dict]     # offline planner: queued tool calls
    context: dict                 # values produced by earlier steps (e.g. submission_id)
    step_count: int
    validation: dict
    approval: Optional[dict]      # last human-in-the-loop decision
    pii_vault: dict               # token -> real value; never sent to the LLM
    llm_mode: str
    llm_error: str                # why the LLM was skipped this turn (shown in the UI)


TOKEN_RE = re.compile(r"\[EMAIL_\d+\]")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def tokenize_pii(text: str, vault: dict) -> tuple[str, dict]:
    """Replace e-mail addresses with stable tokens like [EMAIL_1] so raw PII never reaches the LLM."""
    vault = dict(vault or {})
    reverse = {v.lower(): k for k, v in vault.items()}

    def repl(m: re.Match) -> str:
        email = m.group(0).lower()
        if email in reverse:
            return reverse[email]
        token = f"[EMAIL_{len(vault) + 1}]"
        vault[token] = email
        reverse[email] = token
        return token

    return EMAIL_RE.sub(repl, text), vault


def detokenize(value: Any, vault: dict) -> Any:
    """Restore real values inside tool arguments right before execution."""
    if isinstance(value, str):
        return TOKEN_RE.sub(lambda m: vault.get(m.group(0), m.group(0)), value)
    if isinstance(value, dict):
        return {k: detokenize(v, vault) for k, v in value.items()}
    if isinstance(value, list):
        return [detokenize(v, vault) for v in value]
    return value


def mask_tokens(text: str, vault: dict) -> str:
    """Turn tokens in user-facing text into masked e-mails (j***@example.com)."""
    return TOKEN_RE.sub(lambda m: mask_email(vault.get(m.group(0), "")) or m.group(0), text)
