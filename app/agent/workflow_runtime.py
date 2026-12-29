"""Compiles a validated workflow spec (see ``workflow_builder``) into its own LangGraph agent and runs it.

    START -> s1 -> s2 -> ... -> sN -> finish -> END
              \\_____\\________\\______/   (conditional: any step that fails a check jumps to finish)

Each step node resolves its ``{{inputs.x}}`` / ``{{steps.id.field}}`` references, pauses with ``interrupt()`` for
human approval if the tool is critical (TR-06), runs the LangChain tool, and applies the same business checks as
the main agent's validator (tool errors, eligibility, English, completeness before finalisation). No LLM is
called at run time: the run is deterministic and auditable. State is checkpointed in SQLite so approvals resume.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from .. import config, services
from ..privacy import redact
from .tools import ALL_TOOLS, JURY_ONLY_TOOLS
from .workflow_builder import REF_RE


class WorkflowState(TypedDict, total=False):
    workflow_id: int
    role: str
    inputs: dict                 # run inputs (kept in the local checkpoint DB only)
    outputs: dict                # step id -> result data, for {{steps.id.field}} references
    trace: list[dict]            # PII-redacted record of every step
    status: str                  # running | completed | stopped
    stopped_reason: str
    final_output: str
    approval: Optional[dict]


class _Unresolved(Exception):
    pass


def _lookup(state: WorkflowState, kind: str, name: str, path: str) -> Any:
    if kind == "inputs":
        value = (state.get("inputs") or {}).get(name)
        if value in (None, ""):
            raise _Unresolved(f"input '{name}'")
    else:
        if name not in (state.get("outputs") or {}):
            raise _Unresolved(f"result of step '{name}'")
        value = state["outputs"][name]
    for part in [p for p in path.split(".") if p]:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise _Unresolved(f"'{kind}.{name}{path}'")
    return value


def resolve_args(args: dict, state: WorkflowState) -> dict:
    """Replace references with real values; a whole-value reference keeps the value's type.

    An optional input left empty drops the argument (the tool's default applies); required inputs are checked
    before the run starts, and a missing earlier-step result stops the run.
    """
    out = {}
    for k, v in args.items():
        if isinstance(v, str):
            whole = REF_RE.fullmatch(v.strip())
            if whole:
                kind, name, _path = whole.groups()
                if kind == "inputs" and (state.get("inputs") or {}).get(name) in (None, ""):
                    continue
                out[k] = _lookup(state, *whole.groups())
                continue

            def sub(m: re.Match) -> str:
                if m.group(1) == "inputs" and (state.get("inputs") or {}).get(m.group(2)) in (None, ""):
                    return ""
                return str(_lookup(state, *m.groups()))

            v = REF_RE.sub(sub, v)
        out[k] = v
    return out


def _audit(event: str, detail: Any, config_: RunnableConfig | None) -> None:
    services.audit(event, detail, thread_id=((config_ or {}).get("configurable") or {}).get("thread_id", ""))


def _check(tool: str, result: dict, later_tools: list[str]) -> str:
    """Business checks (same rules as the main agent's validator). Returns a stop reason or ''."""
    if not result.get("ok"):
        return f"{tool} failed: {result.get('error')}"
    data = result.get("data") or {}
    if tool == "check_eligibility" and not data.get("eligible"):
        return "eligibility rules not met: " + "; ".join(data.get("issues", []))
    if tool == "check_english" and not data.get("is_english"):
        return "materials must be in English"
    if tool == "check_submission" and "finalize_submission" in later_tools:
        if not (data.get("completeness") or {}).get("complete"):
            c = data.get("completeness") or {}
            missing = (c.get("missing") or []) + (c.get("invalid_urls") or []) + (c.get("non_english_fields") or [])
            return "submission is incomplete, so it was kept as a draft" + (f" (missing: {', '.join(missing)})"
                                                                           if missing else "")
        if data.get("status") != "draft":
            return f"submission is already {data.get('status')}"
    return ""


def _make_step(spec: dict, idx: int):
    step = spec["steps"][idx]
    later_tools = [s["tool"] for s in spec["steps"][idx + 1:]]
    tool_name = step["tool"]

    def node(state: WorkflowState, config: RunnableConfig) -> dict:  # noqa: A002 - LangGraph injects "config"
        trace = list(state.get("trace", []))
        entry = {"step": step["id"], "tool": tool_name, "description": step["description"]}
        try:
            args = resolve_args(step["args"], state)
        except _Unresolved as exc:
            reason = f"step {step['id']} is missing {exc}"
            trace.append({**entry, "args": {}, "ok": False, "error": reason})
            return {"trace": trace, "status": "stopped", "stopped_reason": reason}
        safe_args = redact(args)
        if step.get("critical"):
            decision = interrupt({
                "type": "approval_required",
                "question": f"Step {step['id']} of workflow \"{redact(spec['name'])}\" is a critical action. Approve?",
                "actions": [{"tool": tool_name, "args": safe_args, "description": step["description"]}],
            })
            approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
            _audit("workflow_decision", {"step": step["id"], "tool": tool_name, "approved": approved}, config)
            if not approved:
                trace.append({**entry, "args": safe_args, "ok": False, "error": "Rejected by the user; not executed."})
                return {"trace": trace, "status": "stopped", "approval": {"decision": "rejected", "tool": tool_name},
                        "stopped_reason": "critical action declined by the user"}
        if tool_name in JURY_ONLY_TOOLS and state.get("role") != "jury":
            result = {"ok": False, "error": "Permission denied: jury-only action."}
        else:
            try:
                result = ALL_TOOLS[tool_name].invoke(args)
            except Exception as exc:  # bad argument types from the run inputs, etc.
                result = {"ok": False, "error": f"Invalid tool call: {exc}"}
        outputs = dict(state.get("outputs", {}))
        if result.get("ok"):
            outputs[step["id"]] = result.get("data")
        reason = _check(tool_name, result, later_tools)
        trace.append({**entry, "args": safe_args, "ok": bool(result.get("ok")), "error": result.get("error"),
                      "result": redact(result.get("data")) if result.get("ok") else None, "check": reason})
        _audit("workflow_step", {"workflow": spec["name"], "step": step["id"], "tool": tool_name, "args": safe_args,
                                 "ok": result.get("ok"), "error": result.get("error"), "stop": reason}, config)
        update: dict[str, Any] = {"trace": trace, "outputs": outputs}
        if reason:
            update.update(status="stopped", stopped_reason=reason)
        return update

    return node


def _finish(spec: dict):
    def node(state: WorkflowState, config: RunnableConfig) -> dict:  # noqa: A002
        trace = state.get("trace", [])
        stopped = state.get("status") == "stopped"
        done = sum(1 for t in trace if t.get("ok"))
        lines = [f"**{redact(spec['name'])}**: " + (f"stopped after {done} of {len(spec['steps'])} steps."
                                            if stopped else f"completed all {len(spec['steps'])} steps.")]
        for t in trace:
            lines.append(f"- {t['step']} `{t['tool']}`: " + ("ok" if t.get("ok") else f"failed: {t.get('error')}")
                         + (f" (stopped: {t['check']})" if t.get("check") and t.get("ok") else ""))
        if stopped:
            lines.append(f"Stopped because {state.get('stopped_reason')}.")
        text = "\n".join(lines)
        _audit("workflow_finished", {"workflow": spec["name"], "status": "stopped" if stopped else "completed",
                                     "reason": state.get("stopped_reason", "")}, config)
        return {"status": "stopped" if stopped else "completed", "final_output": text}

    return node


def build_workflow_graph(spec: dict, checkpointer=None):
    """One node per step, a conditional edge after each (continue, or jump to finish when stopped)."""
    g = StateGraph(WorkflowState)
    ids = [s["id"] for s in spec["steps"]]
    for i, sid in enumerate(ids):
        g.add_node(sid, _make_step(spec, i))
    g.add_node("finish", _finish(spec))
    g.add_edge(START, ids[0])
    for i, sid in enumerate(ids):
        nxt = ids[i + 1] if i + 1 < len(ids) else "finish"
        g.add_conditional_edges(sid, lambda s, _n=nxt: "finish" if s.get("status") == "stopped" else _n,
                                [nxt] if nxt == "finish" else [nxt, "finish"])
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer)


def mermaid(spec: dict) -> str:
    try:
        return build_workflow_graph(spec).get_graph().draw_mermaid()
    except Exception:  # diagram is a nicety; never fail a request because of it
        return ""


class WorkflowRunner:
    def __init__(self, checkpoint_path: Path | str | None = None):
        path = Path(checkpoint_path or Path(config.CHECKPOINT_DB_PATH).with_name("workflow_checkpoints.db"))
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self._graphs: dict[tuple[int, str], Any] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    def _graph(self, wf: dict):
        key = (wf["id"], hashlib.sha1(json.dumps(wf["spec"], sort_keys=True).encode()).hexdigest())
        if key not in self._graphs:
            self._graphs[key] = build_workflow_graph(wf["spec"], self.checkpointer)
        return self._graphs[key]

    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

    @staticmethod
    def workflow_id_of(thread_id: str) -> int:
        try:
            return int(thread_id.split("-", 1)[0].removeprefix("wf"))
        except (ValueError, AttributeError):
            raise ValueError("Unknown workflow run.") from None

    def run(self, wf: dict, inputs: dict, role: str) -> dict:
        spec = wf["spec"]
        clean = {}
        for item in spec["inputs"]:
            v = inputs.get(item["name"])
            v = v.strip() if isinstance(v, str) else v
            if v in (None, ""):
                if item.get("required", True):
                    raise ValueError(f"Missing input: {item['name']} ({item['description']}).")
                continue
            if item.get("type") == "integer":
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    raise ValueError(f"Input {item['name']} must be a whole number.") from None
            clean[item["name"]] = v
        thread_id = f"wf{wf['id']}-{uuid.uuid4().hex[:12]}"
        services.audit("workflow_run", {"workflow": spec["name"], "workflow_id": wf["id"], "role": role,
                                        "inputs": sorted(clean)}, thread_id=thread_id)
        with self._lock:
            self._graph(wf).invoke({"workflow_id": wf["id"], "role": role, "inputs": clean, "outputs": {},
                                    "trace": [], "status": "running"}, self._cfg(thread_id))
            return self.snapshot(wf, thread_id)

    def resume(self, wf: dict, thread_id: str, approved: bool) -> dict:
        with self._lock:
            graph = self._graph(wf)
            if not self._pending(graph, thread_id):
                raise ValueError("Nothing is waiting for approval in this workflow run.")
            graph.invoke(Command(resume={"approved": approved}), self._cfg(thread_id))
            return self.snapshot(wf, thread_id)

    def _pending(self, graph, thread_id: str) -> dict | None:
        for task in graph.get_state(self._cfg(thread_id)).tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    def snapshot(self, wf: dict, thread_id: str) -> dict:
        graph = self._graph(wf)
        v = graph.get_state(self._cfg(thread_id)).values or {}
        if not v:
            raise ValueError("Unknown workflow run.")
        approval = self._pending(graph, thread_id)
        return {
            "thread_id": thread_id,
            "workflow_id": wf["id"],
            "workflow": redact(wf["spec"]["name"]),
            "role": v.get("role", ""),
            "status": "awaiting_approval" if approval else v.get("status", ""),
            "trace": v.get("trace", []),
            "stopped_reason": v.get("stopped_reason", ""),
            "awaiting_approval": approval,
            "final_output": "" if approval else v.get("final_output", ""),
        }


_runner: WorkflowRunner | None = None


def get_workflow_runner() -> WorkflowRunner:
    global _runner
    if _runner is None:
        _runner = WorkflowRunner()
    return _runner


def set_workflow_runner(runner: WorkflowRunner | None) -> None:
    global _runner
    _runner = runner
