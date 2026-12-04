"""Runs the compiled graph with a SQLite checkpointer and shapes responses for the API/UI."""
from __future__ import annotations

import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .. import config
from .graph import build_graph
from .state import mask_tokens


class AgentRunner:
    def __init__(self, checkpoint_path: Path | str | None = None):
        path = Path(checkpoint_path or config.CHECKPOINT_DB_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = build_graph(self.checkpointer)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

    def chat(self, message: str, thread_id: str | None = None, role: str = "participant") -> dict:
        thread_id = thread_id or uuid.uuid4().hex
        with self._lock:
            self.graph.invoke({"messages": [HumanMessage(content=message)], "role": role}, self._cfg(thread_id))
            return self.snapshot(thread_id)

    def resume(self, thread_id: str, approved: bool) -> dict:
        with self._lock:
            if not self.pending_approval(thread_id):
                raise ValueError("Nothing is waiting for approval in this conversation.")
            self.graph.invoke(Command(resume={"approved": approved}), self._cfg(thread_id))
            return self.snapshot(thread_id)

    def pending_approval(self, thread_id: str) -> dict | None:
        snap = self.graph.get_state(self._cfg(thread_id))
        for task in snap.tasks:
            for intr in task.interrupts:
                return intr.value
        return None

    def snapshot(self, thread_id: str) -> dict[str, Any]:
        snap = self.graph.get_state(self._cfg(thread_id))
        v = snap.values or {}
        approval = self.pending_approval(thread_id)
        return {
            "thread_id": thread_id,
            "llm_mode": v.get("llm_mode", ""),
            "llm_error": v.get("llm_error", ""),
            "role": v.get("role", ""),
            "intent": v.get("intent", ""),
            "current_task": mask_tokens(v.get("current_task", ""), v.get("pii_vault", {})),
            "plan": [mask_tokens(step, v.get("pii_vault", {})) for step in v.get("plan", [])],
            "tool_results": v.get("tool_results", []),
            "validation": v.get("validation", {}),
            "needs_human_input": bool(v.get("needs_human_input")),
            "awaiting_approval": approval,
            "final_output": "" if approval else v.get("final_output", ""),
        }

    def history(self, thread_id: str) -> list[dict]:
        snap = self.graph.get_state(self._cfg(thread_id))
        vault = (snap.values or {}).get("pii_vault", {})
        out = []
        for m in (snap.values or {}).get("messages", []):
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": mask_tokens(str(m.content), vault)})
            elif isinstance(m, AIMessage):
                text = m.content if isinstance(m.content, str) else "".join(
                    b.get("text", "") for b in m.content if isinstance(b, dict))
                if m.tool_calls:
                    out.append({"role": "tool_call", "content": ", ".join(tc["name"] for tc in m.tool_calls)})
                if text:
                    out.append({"role": "assistant", "content": mask_tokens(text, vault)})
            elif isinstance(m, ToolMessage):
                out.append({"role": "tool_result", "name": m.name, "content": str(m.content)[:500]})
        return out


_runner: AgentRunner | None = None


def get_runner() -> AgentRunner:
    global _runner
    if _runner is None:
        _runner = AgentRunner()
    return _runner


def set_runner(runner: AgentRunner | None) -> None:
    global _runner
    _runner = runner
