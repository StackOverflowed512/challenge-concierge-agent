"""LangGraph StateGraph implementing the agent workflow (Tech Spec sections 3-7).

    START -> input_processor -> planner --(cond)--> tool_selector --(cond)--> tool_executor -> validator
                                   |                    |      \\--> human_approval --(Command)--> tool_executor
                                   |                    |                                \\--> validator
                                   v                    v                                       |
                               responder <-------------------------------------------(cond)----/
                                   |
                                  END
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langchain_core.runnables import RunnableConfig

from .. import config as app_config
from .. import services
from ..privacy import redact
from . import offline_brain
from .state import AgentState, detokenize, mask_tokens, tokenize_pii
from .tools import ALL_TOOLS, CRITICAL_TOOLS, JURY_ONLY_TOOLS

log = logging.getLogger("agent")


def _audit(state: AgentState, event: str, detail: Any, thread_id: str = "") -> None:
    log.info("%s | %s", event, redact(json.dumps(detail, default=str)) if not isinstance(detail, str) else redact(detail))
    services.audit(event, detail, thread_id=thread_id)


def _thread(config_: dict | None) -> str:
    return ((config_ or {}).get("configurable") or {}).get("thread_id", "")


def _last_ai(state: AgentState) -> AIMessage | None:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage):
            return m
        if isinstance(m, HumanMessage):
            return None
    return None


# =========================================================================== nodes
def input_processor(state: AgentState, config: RunnableConfig) -> dict:  # noqa: A002 - LangGraph injects "config"
    """Parse the user message, protect PII, and extract intent/entities."""
    msgs = state.get("messages", [])
    human = next((m for m in reversed(msgs) if isinstance(m, HumanMessage)), None)
    raw = human.content if human and isinstance(human.content, str) else ""
    tokenized, vault = tokenize_pii(raw, state.get("pii_vault", {}))
    updates: dict[str, Any] = {}
    if human is not None and tokenized != raw:
        updates["messages"] = [HumanMessage(content=tokenized, id=human.id)]

    intent = offline_brain.detect_intent(tokenized)
    entities = offline_brain.extract_entities(tokenized, intent)
    pending = state.get("pending_intent") or ""
    meaningful_new = {k for k, v in entities.items() if k not in {"emails", "join_existing"} and v} or entities["emails"]
    if pending and intent in {"unknown", "info"} and meaningful_new:
        # multi-turn follow-up: the user is supplying details we asked for
        intent = pending
        entities = offline_brain.merge_entities(state.get("entities", {}), offline_brain.extract_entities(tokenized, intent))
    elif pending and intent == pending:
        entities = offline_brain.merge_entities(state.get("entities", {}), entities)

    updates.update({
        "current_task": tokenized,
        "intent": intent,
        "entities": entities,
        "pii_vault": vault,
        "plan": [],
        "tool_results": [],
        "pending_calls": [],
        "context": {},
        "step_count": 0,
        "validation": {},
        "approval": None,
        "needs_human_input": False,
        "final_output": "",
        "role": state.get("role") or "participant",
        "llm_mode": config_mode(),
        "llm_error": "",
    })
    _audit(state, "input_processed", {"intent": intent, "role": updates["role"], "text": tokenized}, _thread(config))
    return updates


def _llm_error(exc: Exception) -> str:
    """Short, user-facing reason for an LLM failure (shown in the UI trace)."""
    msg = str(exc)
    if "402" in msg or "billing" in msg.lower():
        return "LLM provider returned 402: no API plan/budget on the account (activate one in the provider console)."
    if "401" in msg or "Unauthorized" in msg or "AuthenticationError" in type(exc).__name__:
        return "LLM provider rejected the API key (401)."
    if "429" in msg or "rate limit" in msg.lower():
        return "LLM provider rate limit reached (429), even after waiting; try again in a minute."
    if "empty plan" in msg or "JSON" in msg or isinstance(exc, ValueError):
        return "The LLM's plan could not be used (empty or invalid JSON)."
    if "invalid_model" in msg or "model" in msg.lower() and "400" in msg:
        return "The configured model is not available to this API key."
    return f"LLM call failed ({type(exc).__name__})."


def config_mode() -> str:
    return app_config.llm_mode()


def _offline_plan(state: AgentState) -> dict:
    result = offline_brain.build_plan(state["intent"], state.get("entities", {}), state.get("role", "participant"))
    validation = {}
    if result.get("missing"):
        validation["missing"] = result["missing"]
    if result.get("denied"):
        validation["denied"] = True
    return {"plan": result["plan"], "pending_calls": result["calls"], "validation": validation}


def planner(state: AgentState, config: RunnableConfig) -> dict:  # noqa: A002
    """Generate a multi-step plan (LLM when available, deterministic planner otherwise)."""
    mode = state.get("llm_mode", "offline")
    llm_err = ""
    if mode == "llm-plan":
        from . import llm_brain

        try:
            out = llm_brain.plan_calls(state["messages"], state.get("role", "participant"))
            if not (out["calls"] or out["missing"] or out["denied"]):
                raise ValueError("LLM returned an empty plan")
            validation = {}
            if out["missing"]:
                validation["missing"] = out["missing"]
            if out["denied"]:
                validation["denied"] = True
            update = {"plan": out["plan"], "intent": out["intent"], "pending_calls": out["calls"],
                      "validation": validation}
            _audit(state, "plan_created", {"mode": mode, "intent": out["intent"], "plan": out["plan"],
                                           "calls": [{"tool": c["tool"], "args": c["args"]} for c in out["calls"]],
                                           "dropped_unknown_tools": out["dropped"], "validation": validation},
                   _thread(config))
            return update
        except Exception as exc:  # rate limit / network / auth / bad JSON -> fall back, keep working
            _audit(state, "llm_fallback", {"stage": "planner", "error": f"{type(exc).__name__}: {exc}"},
                   _thread(config))
            mode = "offline"
            llm_err = _llm_error(exc)
    if mode == "llm":
        from . import llm_brain

        try:
            out = llm_brain.plan(state["messages"], state.get("role", "participant"))
            update = {"plan": out["plan"], "intent": out["intent"],
                      "validation": {"missing": out["missing"]} if out["missing"] else {}}
            _audit(state, "plan_created", {"mode": mode, **update}, _thread(config))
            return update
        except Exception as exc:  # network / auth / parsing problems -> fall back, keep working
            _audit(state, "llm_fallback", {"stage": "planner", "error": f"{type(exc).__name__}: {exc}"}, _thread(config))
            mode = "offline"
            llm_err = _llm_error(exc)
    update = {**_offline_plan(state), "llm_mode": mode if mode == state.get("llm_mode") else "offline-fallback"}
    if update["llm_mode"] == "offline-fallback":
        update["llm_error"] = llm_err
    _audit(state, "plan_created", {"mode": update["llm_mode"], "plan": update["plan"],
                                   "validation": update["validation"]}, _thread(config))
    return update


def _resolve(args: dict, context: dict) -> tuple[dict, list[str]]:
    resolved, unresolved = {}, []
    for k, v in args.items():
        if isinstance(v, str) and v.startswith("{{") and v.endswith("}}"):
            key = v[2:-2]
            if key in context:
                resolved[k] = context[key]
            else:
                unresolved.append(key)
        else:
            resolved[k] = v
    return resolved, unresolved


def tool_selector(state: AgentState, config: RunnableConfig) -> dict:  # noqa: A002
    """Decide which tool (if any) to call next."""
    if state.get("step_count", 0) >= config_max_steps():
        return {"validation": {**state.get("validation", {}), "stopped_reason": "step limit reached"}}
    mode = state.get("llm_mode", "offline")
    if mode == "llm":
        from . import llm_brain

        try:
            ai = llm_brain.select(state["messages"], state.get("role", "participant"), state.get("plan", []))
            _audit(state, "tool_selected", {"mode": mode, "tool_calls": [
                {"name": tc["name"], "args": tc["args"]} for tc in ai.tool_calls]}, _thread(config))
            return {"messages": [ai]}
        except Exception as exc:
            _audit(state, "llm_fallback", {"stage": "tool_selector", "error": f"{type(exc).__name__}: {exc}"},
                   _thread(config))
            done = {r["tool"] for r in state.get("tool_results", [])}
            fallback = _offline_plan(state)
            pending = [c for c in fallback["pending_calls"] if c["tool"] not in done]
            state = {**state, "pending_calls": pending, "plan": fallback["plan"] or state.get("plan", []),
                     "validation": fallback["validation"]}
            if fallback["validation"]:
                return {"llm_mode": "offline-fallback", "plan": state["plan"], "validation": fallback["validation"],
                        "llm_error": _llm_error(exc)}
            return {**_offline_select(state, config), "llm_mode": "offline-fallback", "plan": state["plan"],
                    "llm_error": _llm_error(exc)}
    return _offline_select(state, config)


def config_max_steps() -> int:
    return app_config.MAX_TOOL_STEPS


def _offline_select(state: AgentState, config_: dict) -> dict:
    pending = list(state.get("pending_calls", []))
    if not pending:
        return {"pending_calls": []}
    call = pending.pop(0)
    args, unresolved = _resolve(call["args"], state.get("context", {}))
    if unresolved:
        return {"pending_calls": [], "validation": {**state.get("validation", {}),
                                                    "stopped_reason": f"missing result from an earlier step ({', '.join(unresolved)})"}}
    tc = {"name": call["tool"], "args": args, "id": uuid.uuid4().hex[:9]}
    _audit(state, "tool_selected", {"mode": "offline", "step": call["step"], "tool": tc["name"], "args": args},
           _thread(config_))
    return {"messages": [AIMessage(content="", tool_calls=[tc])], "pending_calls": pending}


def human_approval(state: AgentState, config: RunnableConfig) -> Command[Literal["tool_executor", "validator"]]:  # noqa: A002
    """Pause for a human decision before critical actions (TR-06)."""
    ai = _last_ai(state)
    vault = state.get("pii_vault", {})
    critical = [tc for tc in (ai.tool_calls if ai else []) if tc["name"] in CRITICAL_TOOLS]
    request = {
        "type": "approval_required",
        "question": "The agent wants to perform a critical action. Approve?",
        "actions": [{"tool": tc["name"], "args": json.loads(mask_tokens(json.dumps(tc["args"]), vault)),
                     "description": ALL_TOOLS[tc["name"]].description.split(".")[0]} for tc in critical],
    }
    decision = interrupt(request)
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    tool_names = ", ".join(tc["name"] for tc in critical)
    _audit(state, "human_decision", {"tools": tool_names, "approved": approved}, _thread(config))
    if approved:
        return Command(goto="tool_executor", update={"approval": {"decision": "approved", "tool": tool_names}})
    rejected_msgs = [ToolMessage(content=json.dumps({"ok": False, "error": "Rejected by the user; not executed."}),
                                 tool_call_id=tc["id"], name=tc["name"]) for tc in (ai.tool_calls if ai else [])]
    return Command(goto="validator", update={
        "messages": rejected_msgs,
        "pending_calls": [],
        "approval": {"decision": "rejected", "tool": tool_names},
    })


def tool_executor(state: AgentState, config: RunnableConfig) -> dict:  # noqa: A002
    """Execute the selected tools and append structured results to state."""
    ai = _last_ai(state)
    vault = state.get("pii_vault", {})
    role = state.get("role", "participant")
    context = dict(state.get("context", {}))
    results = list(state.get("tool_results", []))
    messages = []
    for tc in (ai.tool_calls if ai else []):
        name = tc["name"]
        tool = ALL_TOOLS.get(name)
        if tool is None:
            result = {"ok": False, "error": f"Unknown tool '{name}'."}
        elif name in JURY_ONLY_TOOLS and role != "jury":
            result = {"ok": False, "error": "Permission denied: jury-only action."}
        else:
            try:
                result = tool.invoke(detokenize(tc["args"], vault))
            except Exception as exc:  # bad arguments from the model, etc.
                result = {"ok": False, "error": f"Invalid tool call: {exc}"}
        safe = redact(result)
        if result.get("ok"):
            data = result.get("data") or {}
            if name == "create_submission":
                context["submission_id"] = data["id"]
            if name == "get_participant_status":
                context["lead_category"] = data["participant"]["category"]
        masked_args = json.loads(mask_tokens(json.dumps(tc["args"], default=str), vault))
        results.append({"tool": name, "args": masked_args, "result": safe})
        messages.append(ToolMessage(content=json.dumps(safe, default=str), tool_call_id=tc["id"], name=name))
        _audit(state, "tool_executed", {"tool": name, "args": masked_args, "ok": result.get("ok"),
                                        "error": result.get("error")}, _thread(config))
    return {"messages": messages, "tool_results": results, "context": context,
            "step_count": state.get("step_count", 0) + 1}


def validator(state: AgentState, config: RunnableConfig) -> dict:  # noqa: A002
    """Check whether the latest results meet the success criteria and whether to continue."""
    results = state.get("tool_results", [])
    validation = dict(state.get("validation", {}))
    pending = list(state.get("pending_calls", []))
    last = results[-1] if results else None
    errors = [r for r in results if not r["result"].get("ok")]
    stop_reason = ""
    if last is not None and state.get("llm_mode") != "llm":
        res = last["result"]
        if not res.get("ok"):
            stop_reason = f"{last['tool']} failed"
        elif last["tool"] == "check_eligibility" and not res["data"]["eligible"]:
            stop_reason = "eligibility rules not met"
        elif last["tool"] == "check_english" and not res["data"]["is_english"]:
            stop_reason = "materials must be in English"
        elif (last["tool"] == "check_submission" and pending and pending[0]["tool"] == "finalize_submission"
              and not res["data"]["completeness"]["complete"]):
            stop_reason = "submission is incomplete, so it was kept as a draft"
        elif (last["tool"] == "check_submission" and pending and pending[0]["tool"] == "finalize_submission"
              and res["data"]["status"] != "draft"):
            stop_reason = f"submission is already {res['data']['status']}"
    if (state.get("approval") or {}).get("decision") == "rejected":
        stop_reason = stop_reason or "critical action declined by the user"
    if stop_reason:
        pending = []
        validation["stopped_reason"] = stop_reason
    validation.update({
        "steps_executed": len(results),
        "errors": [f"{r['tool']}: {r['result'].get('error')}" for r in errors],
        "success_criteria_met": not errors and not stop_reason and not pending,
    })
    _audit(state, "validated", validation, _thread(config))
    return {"validation": validation, "pending_calls": pending}


def responder(state: AgentState, config: RunnableConfig) -> dict:  # noqa: A002
    """Produce the final answer, or ask the user for missing information."""
    vault = state.get("pii_vault", {})
    mode = state.get("llm_mode", "offline")
    validation = state.get("validation", {})
    new_messages = []
    needs_input = False
    text = ""
    if mode == "llm":
        last = state["messages"][-1] if state.get("messages") else None
        if validation.get("missing"):
            text, needs_input = f"To continue I need: **{', '.join(validation['missing'])}**.", True
            new_messages.append(AIMessage(content=text))
        elif isinstance(last, AIMessage) and not last.tool_calls:
            from .llm_brain import text_of

            text = text_of(last)
        else:
            from . import llm_brain

            note = "Stopped: " + validation.get("stopped_reason", "") if validation.get("stopped_reason") else ""
            try:
                text = llm_brain.summarize(state["messages"], state.get("role", "participant"), note)
            except Exception as exc:
                _audit(state, "llm_fallback", {"stage": "responder", "error": str(exc)}, _thread(config))
                text, needs_input = offline_brain.respond(state)
            new_messages.append(AIMessage(content=text))
    else:
        text, needs_input = offline_brain.respond(state)
        if (mode == "llm-plan" and app_config.LLM_SUMMARY and not needs_input
                and state.get("tool_results")):
            from . import llm_brain

            try:
                text = llm_brain.summarize_results(state.get("current_task", ""), state["tool_results"],
                                                   state.get("role", "participant"), text)
            except Exception as exc:  # keep the exact, template-based answer
                _audit(state, "llm_fallback", {"stage": "responder", "error": str(exc)}, _thread(config))
        new_messages.append(AIMessage(content=text))
    text = mask_tokens(text, vault)
    _audit(state, "responded", {"needs_human_input": needs_input, "chars": len(text)}, _thread(config))
    return {
        "messages": new_messages,
        "final_output": text,
        "needs_human_input": needs_input,
        "pending_intent": state.get("intent", "") if needs_input else "",
    }


# =========================================================================== routing (conditional edges)
def route_after_planner(state: AgentState) -> Literal["tool_selector", "responder"]:
    v = state.get("validation", {})
    return "responder" if v.get("missing") or v.get("denied") else "tool_selector"


def route_after_selector(state: AgentState) -> Literal["tool_executor", "human_approval", "responder"]:
    ai = state["messages"][-1] if state.get("messages") else None
    if not isinstance(ai, AIMessage) or not ai.tool_calls:
        return "responder"
    if (state.get("validation") or {}).get("stopped_reason"):
        return "responder"
    if any(tc["name"] in CRITICAL_TOOLS for tc in ai.tool_calls):
        return "human_approval"
    return "tool_executor"


def route_after_validator(state: AgentState) -> Literal["tool_selector", "responder"]:
    if state.get("step_count", 0) >= app_config.MAX_TOOL_STEPS:
        return "responder"
    if state.get("llm_mode") == "llm":
        if (state.get("approval") or {}).get("decision") == "rejected":
            return "responder"
        return "tool_selector"
    return "tool_selector" if state.get("pending_calls") else "responder"


# =========================================================================== build
def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("input_processor", input_processor)
    g.add_node("planner", planner)
    g.add_node("tool_selector", tool_selector)
    g.add_node("human_approval", human_approval)
    g.add_node("tool_executor", tool_executor)
    g.add_node("validator", validator)
    g.add_node("responder", responder)

    g.add_edge(START, "input_processor")
    g.add_edge("input_processor", "planner")
    g.add_conditional_edges("planner", route_after_planner)
    g.add_conditional_edges("tool_selector", route_after_selector)
    g.add_edge("tool_executor", "validator")
    g.add_conditional_edges("validator", route_after_validator)
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer)
