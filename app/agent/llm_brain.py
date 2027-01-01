"""LLM-backed planning for the agent (LangChain chat models).

Providers (``config.llm_provider()``):
  * mistral   -> ``langchain_mistralai.ChatMistralAI``   (default: ministral-14b-latest)
  * anthropic -> ``langchain_anthropic.ChatAnthropic``

Two styles (``config.LLM_AGENT_STYLE``):
  * plan_execute: ``plan_calls`` - ONE request turns the user's goal into an ordered plan of tool calls with
    arguments; the graph executes and validates them step by step.
  * react: ``plan`` + ``select`` - the model is asked again before every tool call (bind_tools).

Rate limits (HTTP 429) are handled in ``_invoke``: switch to the fallback model, then wait for the window
to reset and retry once; if it still fails, the graph falls back to the offline planner.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from .. import config
from .tools import CRITICAL_TOOLS, JURY_ONLY_TOOLS, tools_for_role

log = logging.getLogger("agent")

INTENTS = ["register", "create_team", "add_member", "submit", "finalize", "withdraw", "check_submission",
           "update_submission", "list_submissions", "status", "eligibility", "info", "score", "leaderboard",
           "advance_stage", "unknown"]

SYSTEM_PROMPT = """You are the Challenge Concierge, an AI agent for the "Create AI Agents" challenge run by the
Dubai Chamber of Digital Economy. You help participants register (individually or as teams), prepare and
finalise submissions, and help the jury score entries and run selection.

Challenge rules:
- Registration is free. Every team member registers individually. Teams have at most {max_team} members.
- Categories: {categories}. The Youth category requires a team lead under 21.
- Project stages: {stages}. Entries must be original and not fully commercialised.
- A submission needs: AI Agent prototype link, pitch deck link, demo video link, problem statement, target
  users, a measurable impact metric and a business model. All materials must be in English.
- Selection: {semi} semi-finalists -> {final} finalists -> live Grand Final in Dubai.

E-mail addresses appear as tokens like [EMAIL_1]. Use the tokens unchanged as tool arguments; never invent
e-mail addresses or other details the user did not give.
The current user role is: {role}."""

PLAN_CALLS_PROMPT = """Turn the user's LATEST request into an ordered plan of tool calls.

Available tools (name(arguments) - description):
{tools}

Planning rules:
- Verify before changing data: check_eligibility before register_participant; check_english, then
  create_submission, then check_submission, then finalize_submission when the user wants to submit a project.
- When the user asks to submit a project, the plan MUST end with finalize_submission(submission_id=
  "{{{{submission_id}}}}"). It is safe: the graph stops if the submission is incomplete and a human must approve.
- To refer to the id of a submission created earlier in the same plan, use the exact string "{{{{submission_id}}}}".
- A registration that mentions a team: create_team with the person as lead, or add_team_member if they want to
  join an existing team.
- Only use arguments the user actually provided (or that follow from the rules). Normalise category and stage
  to the allowed values when the meaning is clear (e.g. "health" -> "Healthcare").
- Arguments marked (optional) may be left out: never ask the user for them (e.g. country is optional).
- Only if a REQUIRED argument is missing, return no calls and list the missing details in "missing".
- Never refuse or pre-judge eligibility yourself: always call check_eligibility and let the tool decide.
- For greetings, questions about rules or unclear requests, call get_challenge_info.
- Use details from earlier messages when the latest message is a follow-up answer.

Respond with ONLY one JSON object, no markdown:
{{"intent": one of {intents},
  "steps": [{{"step": "<short description>", "tool": "<tool name>", "args": {{...}}}}],
  "missing": ["<detail the user must still provide>"]}}"""

REACT_PLANNER_PROMPT = """Read the user's latest request and produce a plan. Respond with ONLY a JSON object:
{{"intent": "<short snake_case intent>", "plan": ["step 1", "step 2", ...],
  "missing": ["<detail the user must still provide>", ...]}}
Each plan step should name the tool it will use where relevant. Available tools: {tools}.
Keep the plan to at most 6 steps. Use "missing" only when required details are truly absent."""

REACT_BEHAVIOUR = """
Behaviour: work through the plan using the tools, one or a few calls at a time. Verify before changing data.
If required details are missing, ask instead of calling tools. Critical actions (finalize_submission,
withdraw_submission, advance_stage) are confirmed by a human automatically. Never repeat a tool call that
already succeeded. When the goal is achieved, stop calling tools and reply with a concise summary."""


class RateLimited(RuntimeError):
    """The provider kept returning HTTP 429 after fallback and waiting."""


def _system(role: str) -> str:
    return SYSTEM_PROMPT.format(
        max_team=config.MAX_TEAM_SIZE, categories=", ".join(config.CATEGORIES),
        stages=", ".join(config.PROJECT_STAGES), semi=config.SEMI_FINALIST_COUNT,
        final=config.FINALIST_COUNT, role=role,
    )


# --------------------------------------------------------------------------- model access
@lru_cache(maxsize=8)
def _build_llm(provider: str, model: str):
    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(model=model, temperature=config.LLM_TEMPERATURE, max_tokens=2048,
                             max_retries=0, timeout=120)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, max_tokens=16000, timeout=120, max_retries=2)
    raise RuntimeError(f"No LLM provider configured (provider={provider!r}).")


def _models() -> list[str]:
    provider = config.llm_provider()
    primary = config.llm_model_name() or ""
    models = [primary]
    if provider == "mistral" and config.MISTRAL_FALLBACK_MODEL and config.MISTRAL_FALLBACK_MODEL != primary:
        models.append(config.MISTRAL_FALLBACK_MODEL)
    return models


def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}"
    return "429" in text or "rate limit" in text.lower() or "rate_limited" in text


_WINDOW = 60.0
_calls: dict[str, deque] = {}
_calls_lock = threading.Lock()


def _reserve_model(models: list[str]) -> tuple[str | None, float]:
    """Pick a model with request budget left in the current minute. Returns (model, 0) or (None, wait_seconds)."""
    rpm = config.LLM_REQUESTS_PER_MINUTE
    now = time.monotonic()
    with _calls_lock:
        waits = []
        for model in models:
            q = _calls.setdefault(model, deque())
            while q and now - q[0] >= _WINDOW:
                q.popleft()
            if rpm <= 0 or len(q) < rpm:
                q.append(now)
                return model, 0.0
            waits.append(_WINDOW - (now - q[0]) + 0.5)
        return None, min(waits)


def _mark_exhausted(model: str) -> None:
    """After a 429, treat the model's budget as used up for the rest of the window."""
    rpm = max(config.LLM_REQUESTS_PER_MINUTE, 1)
    now = time.monotonic()
    with _calls_lock:
        q = _calls.setdefault(model, deque())
        while len(q) < rpm:
            q.append(now)


def _invoke(messages: list[BaseMessage], tools: list | None = None) -> AIMessage:
    """Call the model within the provider's requests-per-minute budget.

    Spreads requests over the primary and fallback models, waits (up to LLM_RATE_LIMIT_WAIT seconds) for the
    window to free up when both are used, and raises RateLimited if that is not enough.
    """
    provider = config.llm_provider()
    models = _models()
    deadline = time.monotonic() + config.LLM_RATE_LIMIT_WAIT
    last_exc: Exception | None = None
    while True:
        model, wait = _reserve_model(models)
        if model is None:
            if time.monotonic() + wait > deadline:
                raise RateLimited(f"rate limited (429) on {', '.join(models)}; next slot in {wait:.0f}s"
                                  + (f": {last_exc}" if last_exc else ""))
            log.info("request budget used up; waiting %.1fs", wait)
            time.sleep(wait)
            continue
        llm = _build_llm(provider, model)
        if tools:
            llm = llm.bind_tools(tools)
        try:
            return llm.invoke(messages)
        except Exception as exc:
            if not _is_rate_limit(exc):
                raise
            last_exc = exc
            log.info("429 from %s; marking its budget as used", model)
            _mark_exhausted(model)


def text_of(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content
                   if not isinstance(b, dict) or b.get("type") == "text")


# A valid JSON escape pair, or a lone backslash that starts an invalid escape (models sometimes write "\_" or "\'").
_ESCAPE_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')


def _parse_json(raw: str) -> dict:
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    start = raw.find("{")
    if start < 0:
        raise ValueError("planner returned no JSON")
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as exc:
        if "escape" not in str(exc):
            raise
        # Keep valid escapes, turn each invalid one into a literal backslash, and try again.
        fixed = _ESCAPE_RE.sub(lambda m: m.group(0) if m.group(1) else "\\\\", raw[start:])
        obj, _ = json.JSONDecoder().raw_decode(fixed)
    return obj


def _conversation(messages: list[BaseMessage]) -> str:
    """Recent conversation as plain text (user requests and the agent's replies)."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {text_of(m)}")
        elif isinstance(m, AIMessage) and not m.tool_calls and text_of(m):
            lines.append(f"Agent: {text_of(m)[:400]}")
    return "\n".join(lines[-7:-1])


# --------------------------------------------------------------------------- plan_execute style
def _tool_catalog(role: str) -> tuple[str, dict[str, set[str]]]:
    lines, params = [], {}
    for t in tools_for_role(role):
        props = t.args  # {name: json-schema}
        required = set(t.tool_call_schema.model_json_schema().get("required", []))
        params[t.name] = set(props)
        sig = ", ".join(f"{n}: {p.get('type', 'any')}" + ("" if n in required else " (optional)")
                        for n, p in props.items())
        desc = t.description.replace("\n", " ")
        lines.append(f"- {t.name}({sig}) - {desc}")
    return "\n".join(lines), params


def plan_calls(messages: list[BaseMessage], role: str) -> dict[str, Any]:
    """One request: goal -> ordered tool calls with arguments (validated against the real tool schemas)."""
    catalog, params = _tool_catalog(role)
    humans = [m for m in messages if isinstance(m, HumanMessage)]
    latest = text_of(humans[-1]) if humans else ""
    history = _conversation(messages)
    prompt = ((f"Earlier conversation:\n{history}\n\n" if history else "")
              + f"LATEST request: {latest}\n\n"
              + PLAN_CALLS_PROMPT.format(tools=catalog, intents=json.dumps(INTENTS)))
    resp = _invoke([SystemMessage(_system(role)), HumanMessage(prompt)])
    data = _parse_json(text_of(resp))

    calls, dropped, denied = [], [], False
    for raw in data.get("steps") or data.get("calls") or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("tool", "")).strip()
        if name in JURY_ONLY_TOOLS and role != "jury":
            denied = True
            continue
        if name not in params:
            dropped.append(name)
            continue
        args = {k: v for k, v in (raw.get("args") or {}).items() if k in params[name] and v not in (None, "")}
        calls.append({"tool": name, "args": args,
                      "step": str(raw.get("step") or name.replace("_", " ").capitalize())
                      + (" (needs your approval)" if name in CRITICAL_TOOLS else "")})
    intent = str(data.get("intent", "unknown"))
    # Safety net: a "submit" request always ends with finalisation (guarded by validation + human approval).
    tools_planned = [c["tool"] for c in calls]
    if "create_submission" in tools_planned and "finalize_submission" not in tools_planned:
        if "check_submission" not in tools_planned:
            calls.append({"tool": "check_submission", "args": {"submission_id": "{{submission_id}}"},
                          "step": "Check prototype, pitch deck and demo video are complete"})
        calls.append({"tool": "finalize_submission", "args": {"submission_id": "{{submission_id}}"},
                      "step": "Finalise the submission for judging (needs your approval)"})
    missing = [str(s) for s in data.get("missing", []) if str(s).strip()]
    if missing:
        calls = []
    if denied and not calls:
        missing = []
    return {"intent": intent if intent in INTENTS else "unknown", "calls": calls, "missing": missing,
            "denied": denied and not calls, "dropped": dropped,
            "plan": ([f"Ask for missing details: {', '.join(missing)}"] if missing
                     else [c["step"] for c in calls] + (["Summarise the outcome"] if calls else []))}


def summarize_results(request: str, results: list[dict], role: str, draft: str) -> str:
    """Optional (LLM_SUMMARY=true): rewrite the exact result text in friendlier language."""
    prompt = (f"User request:\n{request}\n\nExact outcome (authoritative, do not change facts):\n{draft}\n\n"
              "Rewrite the outcome as a short, friendly answer. Keep every fact, number, id and status exactly. "
              "Keep e-mail tokens and masked e-mails unchanged.")
    return text_of(_invoke([SystemMessage(_system(role)), HumanMessage(prompt)]))


# --------------------------------------------------------------------------- react style
def plan(messages: list[BaseMessage], role: str) -> dict:
    tools = ", ".join(t.name for t in tools_for_role(role))
    humans = [m for m in messages if isinstance(m, HumanMessage)]
    history = _conversation(messages)
    latest = text_of(humans[-1]) if humans else ""
    resp = _invoke([
        SystemMessage(_system(role)),
        HumanMessage((f"Earlier conversation:\n{history}\n\n" if history else "") + f"Latest request: {latest}\n\n"
                     + REACT_PLANNER_PROMPT.format(tools=tools)),
    ])
    data = _parse_json(text_of(resp))
    return {
        "intent": str(data.get("intent", "general")),
        "plan": [str(s) for s in data.get("plan", [])][:8],
        "missing": [str(s) for s in data.get("missing", []) if str(s).strip()],
    }


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Messages from the latest user request onwards; earlier turns folded into plain text so the sequence is
    valid for every provider (Mistral is strict about tool-call ordering and ids)."""
    last_h = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    turn = list(messages[last_h:])
    history = _conversation(messages[: last_h + 1])
    if history and turn:
        turn[0] = HumanMessage(f"Conversation so far:\n{history}\n\nCurrent request: {text_of(turn[0])}")
    return turn


def select(messages: list[BaseMessage], role: str, plan_steps: list[str]) -> AIMessage:
    plan_txt = "\n".join(f"{i}. {s}" for i, s in enumerate(plan_steps, 1)) or "(no plan)"
    sys = SystemMessage(_system(role) + REACT_BEHAVIOUR + f"\n\nCurrent plan:\n{plan_txt}")
    return _invoke([sys] + _current_turn(messages), tools=tools_for_role(role))


def summarize(messages: list[BaseMessage], role: str, note: str) -> str:
    turn = _current_turn(messages)
    request = text_of(turn[0]) if turn else ""
    results = [f"- {m.name}: {text_of(m)[:1500]}" for m in turn if isinstance(m, ToolMessage)]
    prompt = (f"User request:\n{request}\n\nTool results (JSON):\n" + ("\n".join(results) or "(none)")
              + (f"\n\nNote: {note}" if note else "")
              + "\n\nWrite the final answer to the user now: a concise summary of what was done, any problems, "
                "and next steps. Do not call tools. Keep e-mail tokens like [EMAIL_1] unchanged.")
    return text_of(_invoke([SystemMessage(_system(role)), HumanMessage(prompt)]))
