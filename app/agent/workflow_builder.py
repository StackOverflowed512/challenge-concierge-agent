"""Workflow Builder: turn a plain-English requirement into a reusable workflow agent.

The LLM *designs* the workflow; it never runs it. ``generate_workflow`` asks the model for a JSON workflow
definition (named inputs + ordered tool steps), and ``normalize_spec`` checks every part of it against the real
tool schemas before anything is saved or compiled:

    {"name": "...", "description": "...",
     "inputs": [{"name": "email", "description": "...", "required": true, "type": "string"}],
     "steps":  [{"id": "s1", "description": "...", "tool": "check_eligibility",
                 "args": {"age": "{{inputs.age}}", "category": "Youth"}, "critical": false}]}

Argument values are literals or references:
  * ``{{inputs.<name>}}``            a value supplied when the workflow is run
  * ``{{steps.<step id>.<field>}}``  a field of an earlier step's result (e.g. ``{{steps.s3.id}}``)

``app.agent.workflow_runtime`` compiles a validated spec into a LangGraph StateGraph (one node per step).
With no LLM configured (or when the call fails) a deterministic keyword-based designer is used instead.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from .. import config
from ..privacy import PHONE_RE, _mask_phone
from .state import detokenize, tokenize_pii
from .tools import ALL_TOOLS, CRITICAL_TOOLS, JURY_ONLY_TOOLS, tools_for_role

log = logging.getLogger("agent")

MAX_WORKFLOW_STEPS = 12
REF_RE = re.compile(r"\{\{\s*(inputs|steps)\.([A-Za-z_][A-Za-z0-9_]*)((?:\.[A-Za-z0-9_]+)*)\s*\}\}")
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
# Graph node names may not clash with the runtime's state keys or its final node.
RESERVED_IDS = {"finish", "workflow_id", "role", "inputs", "outputs", "trace", "status", "stopped_reason",
                "final_output", "approval", "start", "end"}

# Values produced by a step that later steps commonly need: (producing tool, result field) per argument name.
PRODUCERS = {"submission_id": ("create_submission", "id"), "team_name": ("create_team", "name")}
# When a required argument is wired to a run input automatically, use one shared input name for these.
INPUT_ALIASES = {"lead_email": "email", "name": "team_name", "text": "problem_statement"}

WORKFLOW_PROMPT = """You design reusable WORKFLOW AGENTS for the challenge portal. Turn the REQUIREMENT below into a
workflow definition: named inputs, then an ordered list of tool steps. The workflow will be run many times with
different inputs, so do not fill in example values the requirement does not fix.

Available tools (name(arguments) - description):
<<TOOLS>>

Rules:
- Every value that changes per run (e-mail, full name, age, title, links, team name...) is an INPUT. Reference it
  in step arguments as "{{inputs.<input name>}}".
- To use a field of an earlier step's result, write "{{steps.<step id>.<field>}}". The id of a submission created in
  step s3 is "{{steps.s3.id}}"; the name of a team created in step s2 is "{{steps.s2.name}}".
- Constants fixed by the requirement (e.g. category "Healthcare") may be written literally.
- Verify before changing data: check_eligibility before register_participant; check_english and check_submission
  before finalize_submission. Critical tools (finalize_submission, withdraw_submission, advance_stage) always
  pause for human approval when the workflow runs.
- Use ONLY the tools and argument names listed. If part of the requirement cannot be done with these tools, put a
  short note about it in "unsupported" instead of inventing a tool.
- Step ids are "s1", "s2", ... in order. At most 10 steps. Input names are snake_case.

Respond with ONLY one JSON object, no markdown:
{"name": "<short title>", "description": "<one sentence>",
 "inputs": [{"name": "<snake_case>", "description": "<what to enter>", "required": true}],
 "steps": [{"id": "s1", "description": "<what this step does>", "tool": "<tool name>", "args": {...}}],
 "unsupported": ["<requirement part no tool covers>"]}

REQUIREMENT:
<<REQUIREMENT>>"""


class WorkflowError(ValueError):
    """The requirement or workflow definition cannot be turned into a runnable workflow."""


# =========================================================================== generation
def generate_workflow(requirement: str, role: str = "participant") -> dict[str, Any]:
    """Requirement text -> validated workflow spec.

    Returns ``{"spec", "warnings", "mode", "llm_error"}`` where mode is ``llm`` (designed by the model),
    ``offline`` (no model configured) or ``offline-fallback`` (the model call failed).
    """
    requirement = (requirement or "").strip()
    if not requirement:
        raise WorkflowError("Describe the workflow you want in a sentence or two.")
    role = role if role in {"participant", "jury"} else "participant"
    mode, llm_err, raw = "offline", "", None
    if config.llm_provider() != "offline":
        try:
            raw = _llm_design(requirement, role)
            mode = "llm"
        except Exception as exc:  # rate limit / network / auth / bad JSON -> keep working offline
            log.info("workflow design fell back to offline: %s: %s", type(exc).__name__, exc)
            from .graph import _llm_error

            mode, llm_err = "offline-fallback", _llm_error(exc)
    if raw is not None:
        try:
            spec, warnings = normalize_spec(raw, role)
            return {"spec": spec, "warnings": warnings, "mode": mode, "llm_error": llm_err}
        except WorkflowError as exc:  # the model answered, but nothing it designed is runnable
            log.info("LLM workflow design unusable, using offline designer: %s", exc)
            mode, llm_err = "offline-fallback", f"The LLM's design had no usable step ({exc})"
    spec, warnings = normalize_spec(offline_design(requirement, role), role)
    return {"spec": spec, "warnings": warnings, "mode": mode, "llm_error": llm_err}


def _llm_design(requirement: str, role: str) -> dict:
    from . import llm_brain

    catalog, _ = llm_brain._tool_catalog(role)
    tokenized, vault = tokenize_pii(requirement, {})  # raw e-mails never reach the model
    tokenized = PHONE_RE.sub(_mask_phone, tokenized)  # nor phone numbers (no tool takes one)
    prompt = WORKFLOW_PROMPT.replace("<<TOOLS>>", catalog).replace("<<REQUIREMENT>>", tokenized)
    resp = llm_brain._invoke([SystemMessage(llm_brain._system(role)), HumanMessage(prompt)])
    data = llm_brain._parse_json(llm_brain.text_of(resp))
    if not isinstance(data, dict) or not data.get("steps"):
        raise ValueError("LLM returned an empty workflow (no JSON steps)")
    return detokenize(data, vault)


# Keyword -> tool, for the offline designer. Order of appearance in the requirement decides step order.
_KEYWORDS: list[tuple[str, str]] = [
    (r"\b(rules?|challenge info|information)\b", "get_challenge_info"),
    (r"\beligib", "check_eligibility"),
    (r"\bregist(er|ration)\b", "register_participant"),
    (r"\b(create|form|make|set up|start)s?\b[^.;,]{0,20}\bteam\b", "create_team"),
    (r"\b(join|add)\b[^.;,]{0,25}\b(team|member)", "add_team_member"),
    (r"\b(show|get|view)\b[^.;,]{0,15}\bteam\b", "get_team"),
    (r"\b(english|language)\b", "check_english"),
    (r"\b(draft|create (a |the )?submission|new submission|submit)", "create_submission"),
    (r"\bupdate\b[^.;,]{0,20}\bsubmission", "update_submission"),
    (r"\b(complete(ness)?|check (the )?submission|missing materials)\b", "check_submission"),
    (r"\b(finali[sz]e|submit|lock)", "finalize_submission"),
    (r"\bwithdraw", "withdraw_submission"),
    (r"\b(status|look ?up)\b", "get_participant_status"),
    (r"\blist\b[^.;,]{0,20}\bsubmissions\b", "list_submissions"),
    (r"\b(leaderboard|ranking|rank)\b", "get_leaderboard"),
    (r"\bscor(e|ing)\b", "score_submission"),
    (r"\bpreview\b", "preview_advancement"),
    (r"\b(advance|promote|selection|semi-?final)", "advance_stage"),
]


def offline_design(requirement: str, role: str = "participant") -> dict:
    """Deterministic designer used without an LLM: keyword spotting + automatic argument wiring."""
    text = requirement.lower()
    found: list[tuple[int, str]] = []
    for pattern, tool in _KEYWORDS:
        m = re.search(pattern, text)
        if m and tool not in [t for _, t in found]:
            found.append((m.start(), tool))
    tools = [t for _, t in sorted(found, key=lambda x: (x[0], _order(x[1])))]
    # "submit" means draft -> check -> finalise; keep those in their natural order.
    if "finalize_submission" in tools and "create_submission" in tools:
        tools = [t for t in tools if t not in {"check_submission", "finalize_submission"}]
        i = tools.index("create_submission") + 1
        tools[i:i] = ["check_submission", "finalize_submission"]
    # Verify before changing data.
    for check, change in (("check_eligibility", "register_participant"), ("check_english", "create_submission")):
        if change in tools and (check not in tools or tools.index(check) > tools.index(change)):
            if check in tools:
                tools.remove(check)
            tools.insert(tools.index(change), check)
    if not tools:
        tools = ["get_challenge_info"]
    # Wire every argument: results of earlier steps where possible, otherwise a shared run input.
    steps: list[dict] = []
    inputs: dict[str, dict] = {}
    for i, t in enumerate(tools, 1):
        params, required = _param_info(t)
        args = {}
        for p in params:
            producer = PRODUCERS.get(p)
            source = next((s for s in reversed(steps) if producer and s["tool"] == producer[0]), None)
            if source:
                args[p] = "{{steps.%s.%s}}" % (source["id"], producer[1])
                continue
            name = INPUT_ALIASES.get(p, p)
            item = inputs.setdefault(name, {"name": name, "description": "", "required": False})
            item["required"] = item["required"] or p in required
            args[p] = "{{inputs.%s}}" % name
        steps.append({"id": f"s{i}", "tool": t, "args": args, "description": _first_sentence(ALL_TOOLS[t].description)})
    first_line = requirement.strip().split("\n")[0].rstrip(".")
    name = first_line if len(first_line) <= 60 else first_line[:60].rsplit(" ", 1)[0] + "…"
    return {"name": name or "Custom workflow", "description": requirement.strip()[:200],
            "inputs": list(inputs.values()), "steps": steps}


def _order(tool: str) -> int:
    return [t for _, t in _KEYWORDS].index(tool)


def _first_sentence(text: str) -> str:
    text = re.sub(r"^(CRITICAL|JURY ONLY)[^:]*:\s*", "", text.replace("\n", " ").strip())
    return text.split(". ")[0].rstrip(".")


# =========================================================================== validation
def _param_info(tool_name: str) -> tuple[dict[str, dict], set[str]]:
    tool = ALL_TOOLS[tool_name]
    required = set(tool.tool_call_schema.model_json_schema().get("required", []))
    return dict(tool.args), required


def _snake(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_").lower()
    return s if s and not s[0].isdigit() else f"input_{s}" if s else ""


def normalize_spec(raw: Any, role: str = "participant") -> tuple[dict, list[str]]:
    """Validate a workflow definition (from the LLM, the offline designer or a user's edit).

    Unknown tools/arguments are dropped, jury-only tools are refused for participants, references are checked,
    missing required arguments are wired to earlier results or new inputs, and submissions are always checked
    before finalisation. Raises WorkflowError if no runnable step is left.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise WorkflowError(f"The workflow definition is not valid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise WorkflowError("The workflow definition must be a JSON object.")
    role = role if role in {"participant", "jury"} else "participant"
    allowed = {t.name for t in tools_for_role(role)}
    warnings: list[str] = [f"Not supported by the portal's tools: {u}" for u in raw.get("unsupported") or []
                           if str(u).strip()]

    inputs: dict[str, dict] = {}
    for item in raw.get("inputs") or []:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = _snake(item.get("name", ""))
        if name and name not in inputs:
            inputs[name] = {"name": name, "description": str(item.get("description") or "").strip(),
                            "required": bool(item.get("required", True))}

    steps: list[dict] = []
    seen_ids: set[str] = set()
    renames: dict[str, str] = {}  # id the definition used -> id actually given, so references follow
    for i, rs in enumerate(raw.get("steps") or [], 1):
        if not isinstance(rs, dict):
            continue
        tool = str(rs.get("tool", "")).strip()
        if tool in JURY_ONLY_TOOLS and role != "jury":
            warnings.append(f"Step '{tool}' needs the jury role; removed.")
            continue
        if tool not in allowed:
            warnings.append(f"Unknown tool '{tool}' removed." if tool else "A step without a tool was removed.")
            continue
        raw_id = str(rs.get("id") or "").strip()
        sid = raw_id.lower()
        if not ID_RE.match(sid) or sid in seen_ids or sid in RESERVED_IDS:
            sid = _free_id(f"s{i}", seen_ids)
        if raw_id and raw_id != sid and raw_id not in renames and raw_id not in seen_ids:
            renames[raw_id] = sid
        params, _ = _param_info(tool)
        raw_args = rs.get("args") or {}
        if not isinstance(raw_args, dict):
            warnings.append(f"{sid}: arguments must be a JSON object; ignored.")
            raw_args = {}
        args = {}
        for k, v in raw_args.items():
            if k not in params:
                warnings.append(f"{sid}: unknown argument '{k}' for {tool} removed.")
            elif v not in (None, ""):
                args[k] = v
        steps.append({"id": sid, "tool": tool, "args": args,
                      "description": str(rs.get("description") or "").strip()
                      or _first_sentence(ALL_TOOLS[tool].description)})
        seen_ids.add(sid)
        if len(steps) >= MAX_WORKFLOW_STEPS:
            warnings.append(f"Only the first {MAX_WORKFLOW_STEPS} steps are kept.")
            break
    if not steps:
        raise WorkflowError("No usable step: the requirement did not map to any portal tool"
                            + (" available to this role." if role != "jury" else "."))

    _ensure_check_before_finalize(steps, warnings)
    if len(steps) > MAX_WORKFLOW_STEPS:  # counted after the inserted checks; a check always precedes its finalise
        if not any(w.startswith("Only the first") for w in warnings):
            warnings.append(f"Only the first {MAX_WORKFLOW_STEPS} steps are kept.")
        del steps[MAX_WORKFLOW_STEPS:]

    # References and required arguments.
    for idx, step in enumerate(steps):
        earlier = {s["id"]: s for s in steps[:idx]}
        params, required = _param_info(step["tool"])
        for k, v in list(step["args"].items()):
            ok = True
            for kind, ref, _path in REF_RE.findall(v) if isinstance(v, str) else []:
                if kind == "inputs":
                    name = _snake(ref)
                    if name not in inputs:
                        inputs[name] = {"name": name, "description": "", "required": True}
                        warnings.append(f"Input '{name}' was used but not declared; added.")
                elif renames.get(ref, ref) not in earlier:
                    warnings.append(f"{step['id']}: '{v}' refers to a step that does not run before it; removed.")
                    ok = False
            if isinstance(v, str) and "{{" in v and not REF_RE.search(v):
                warnings.append(f"{step['id']}: unrecognised reference '{v}' in '{k}'; removed.")
                ok = False
            if not ok:
                del step["args"][k]
            elif isinstance(v, str):
                step["args"][k] = REF_RE.sub(lambda m: "{{" + m.group(1) + "."
                                             + (_snake(m.group(2)) if m.group(1) == "inputs"
                                                else renames.get(m.group(2), m.group(2)))
                                             + m.group(3) + "}}", v)
        for p in sorted(required - set(step["args"])):
            producer = PRODUCERS.get(p)
            source = next((s for s in reversed(steps[:idx]) if producer and s["tool"] == producer[0]), None)
            if source:
                step["args"][p] = "{{steps.%s.%s}}" % (source["id"], producer[1])
            else:
                name = INPUT_ALIASES.get(p, p)
                inputs.setdefault(name, {"name": name, "description": "", "required": True})
                step["args"][p] = "{{inputs.%s}}" % name
                warnings.append(f"{step['id']}: '{p}' was not provided; it is now taken from input '{name}'.")
        step["critical"] = step["tool"] in CRITICAL_TOOLS

    # Keep only inputs that are used; derive a type for the run form.
    used: dict[str, str] = {}
    needed: set[str] = set()  # inputs that are the whole value of a required tool argument
    for step in steps:
        params, required = _param_info(step["tool"])
        for k, v in step["args"].items():
            for kind, ref, _p in REF_RE.findall(v) if isinstance(v, str) else []:
                if kind == "inputs":
                    whole = REF_RE.fullmatch(v.strip()) is not None
                    used.setdefault(ref, params[k].get("type", "string") if whole else "string")
                    if whole and k in required:
                        needed.add(ref)
    for name, item in inputs.items():
        if not item["description"]:
            item["description"] = name.replace("_", " ").capitalize()
        item["type"] = "integer" if used.get(name) == "integer" else "string"
        if name in needed and not item["required"]:
            item["required"] = True
            warnings.append(f"Input '{name}' feeds a required argument, so it is now required.")

    spec = {
        "name": str(raw.get("name") or "").strip()[:80] or "Custom workflow",
        "description": str(raw.get("description") or "").strip()[:400],
        "inputs": [inputs[n] for n in inputs if n in used],
        "steps": steps,
    }
    return spec, warnings


def _ensure_check_before_finalize(steps: list[dict], warnings: list[str]) -> None:
    """A submission is always checked for completeness right before it is finalised."""
    i = 0
    while i < len(steps):
        s = steps[i]
        if s["tool"] == "finalize_submission" and (i == 0 or steps[i - 1]["tool"] != "check_submission"):
            sid = _free_id(s["id"] + "_check", {x["id"] for x in steps})
            steps.insert(i, {"id": sid, "tool": "check_submission",
                             "args": {k: v for k, v in s["args"].items() if k == "submission_id"},
                             "description": "Check prototype, pitch deck and demo video are complete"})
            warnings.append("Added a completeness check before finalising the submission.")
            i += 1
        i += 1


def _free_id(base: str, taken: set[str]) -> str:
    sid = base
    while sid in taken or sid in RESERVED_IDS:
        sid += "_"
    return sid


def input_names(spec: dict) -> list[str]:
    return [i["name"] for i in spec.get("inputs", [])]
