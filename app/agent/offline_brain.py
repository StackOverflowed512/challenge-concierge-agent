"""Deterministic, offline planner/responder.

Used when no LLM API key is configured (or if the LLM call fails), so the agent
always works for demos and tests. It mirrors what the LLM does: understand the
goal, extract the details, produce a multi-step plan of tool calls, and write a
final answer from the structured tool results.
"""
from __future__ import annotations

import re
from typing import Any

from .. import config
from .state import TOKEN_RE

# --------------------------------------------------------------------------- intent detection
JURY_INTENTS = {"advance_stage", "score"}


def detect_intent(text: str) -> str:
    t = text.lower()
    has_sub_id = bool(re.search(r"(?:submission|entry|\bid)\s*#?\s*\d+|#\d+", t))
    if re.search(r"\b(advance|shortlist|promote)\b|run (the )?(semi|final|selection)|select (the )?(semi|final|top)", t):
        return "advance_stage"
    if re.search(r"\b(score|rate|grade)\b", t) and re.search(r"\d", t):
        return "score"
    if re.search(r"leaderboard|ranking|top submissions|standings", t):
        return "leaderboard"
    if "withdraw" in t:
        return "withdraw"
    if has_sub_id and re.search(r"finali[sz]e|make (it|.*) final|\block\b|submit (submission|entry|it)", t):
        return "finalize"
    if has_sub_id and re.search(r"\b(update|edit|change|set)\b", t):
        return "update_submission"
    if has_sub_id and re.search(r"\b(check|review|status|ready|complete|show|details?)\b", t):
        return "check_submission"
    if re.search(r"\b(submit|submission|entry)\b", t) and (re.search(r"https?://", t) or "title" in t
                                                           or re.search(r"project\s+[\"“']", t)):
        return "submit"
    if re.search(r"\b(list|show|all)\b", t) and "submission" in t:
        return "list_submissions"
    if re.search(r"\b(add|join|invite)\b", t) and "team" in t and not re.search(r"\bregister|sign ?up\b", t):
        return "add_member"
    if re.search(r"\b(create|form|start|new|make)\b.*\bteam\b", t) and not re.search(r"\bregister|sign ?up\b", t):
        return "create_team"
    if re.search(r"\b(register|sign ?up|enrol|enroll|participate)\b", t):
        return "register"
    if re.search(r"eligib|can i (join|participate|enter|apply)", t):
        return "eligibility"
    if re.search(r"\b(status|progress|my registration|my submissions?)\b", t) and TOKEN_RE.search(text):
        return "status"
    if re.search(r"rule|categor|help|what can you|how does|info|stages?|fee|cost|team size|requirement|hello|hi\b", t):
        return "info"
    return "unknown"


# --------------------------------------------------------------------------- entity extraction
CATEGORY_SYNONYMS = {
    "Healthcare": ["healthcare", "health", "medical", "medtech"],
    "Education": ["education", "edtech", "learning"],
    "Sustainability": ["sustainability", "climate", "environment", "green"],
    "Finance": ["finance", "fintech", "banking"],
    "Public Services": ["public services", "public service", "government", "govtech"],
    "Youth": ["youth"],
}
STAGE_SYNONYMS = [
    ("Fully Commercialized", ["fully commercialized", "fully commercialised", "commercialized", "commercialised"]),
    ("Scale-up", ["scale-up", "scaleup", "scale up"]),
    ("Early Revenue", ["early revenue", "early-revenue"]),
    ("MVP", ["mvp"]),
    ("Prototype", ["prototype"]),
    ("Idea", ["idea"]),
]
FIELD_KEYS = {
    "problem": "problem_statement", "problem statement": "problem_statement",
    "target users": "target_users", "users": "target_users", "customers": "target_users",
    "impact": "impact_metric", "impact metric": "impact_metric",
    "business": "business_model", "business model": "business_model",
}
TEAM_STOP = {"lead", "leader", "member", "members", "of", "with", "for", "named", "called", "and", "the", "a", "an"}


def _match_category(text: str, explicit_only: bool) -> str:
    m = re.search(r"category\s*(?:is|:|=)?\s*([A-Za-z][A-Za-z ]+?)(?:[,;.\n]|$| and | stage| with)", text, re.I)
    if m:
        cand = m.group(1).strip().lower()
        for cat, syns in CATEGORY_SYNONYMS.items():
            if cand in syns or cand == cat.lower():
                return cat
    if explicit_only:
        return ""
    low = text.lower()
    for cat, syns in CATEGORY_SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(s)}\b", low) for s in syns):
            return cat
    return ""


def _match_stage(text: str, explicit_only: bool) -> str:
    m = re.search(r"stage\s*(?:is|:|=)?\s*([A-Za-z][A-Za-z -]+?)(?:[,;.\n]|$| and | with)", text, re.I)
    scope = m.group(1).lower() if m else ("" if explicit_only else text.lower())
    for stage, syns in STAGE_SYNONYMS:
        if any(re.search(rf"\b{re.escape(s)}\b", scope) for s in syns):
            return stage
    return ""


def _match_team(text: str) -> str:
    m = re.search(r"team\s+(?:named\s+|called\s+)?[\"“']([^\"”']+)[\"”']", text, re.I)
    if m:
        return m.group(1).strip()
    for m in re.finditer(r"team\s+(?:named\s+|called\s+)?([A-Za-z0-9][\w-]*)", text, re.I):
        cand = m.group(1)
        if cand.lower() not in TEAM_STOP:
            return cand
    return ""


def _classify_url(url: str) -> str:
    u = url.lower()
    if any(k in u for k in ("youtube", "youtu.be", "vimeo", "loom", ".mp4", "video")):
        return "demo_video_url"
    if any(k in u for k in (".pdf", ".ppt", "slides", "deck", "docsend", "pitch")):
        return "pitch_deck_url"
    return "prototype_url"


def extract_entities(text: str, intent: str) -> dict:
    ent: dict[str, Any] = {}
    ent["emails"] = TOKEN_RE.findall(text)

    m = (re.search(r"(?i:my name is|\bname\s*(?:is|:|=)|\bi am|\bi'm)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)", text)
         or re.search(r"(?i:register|sign ?up|enrol|enroll)\s+(?i:me\s+)?(?i:as\s+)?"
                      r"([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)+)", text))
    if m:
        ent["full_name"] = m.group(1).strip()

    m = re.search(r"\bage[d]?\s*(?:is|:|=|of)?\s*(\d{1,3})\b", text, re.I) or \
        re.search(r"\b(\d{1,3})\s*(?:years?|yrs?)(?:\s*old)?\b", text, re.I)
    if m:
        ent["age"] = int(m.group(1))

    m = re.search(r"\bcountry\s*(?:is|:|=)?\s*([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)", text) or \
        re.search(r"\bfrom\s+(?:the\s+)?([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)", text)
    if m:
        ent["country"] = m.group(1).strip()

    loose = intent in {"register", "eligibility", "create_team"}
    if cat := _match_category(text, explicit_only=not loose):
        ent["category"] = cat
    if stage := _match_stage(text, explicit_only=not loose):
        ent["project_stage"] = stage
    if team := _match_team(text):
        ent["team_name"] = team

    m = re.search(r"(?:submission|entry|\bid)\s*#?\s*(\d+)", text, re.I) or re.search(r"#(\d+)", text)
    if m:
        ent["submission_id"] = int(m.group(1))

    m = re.search(r"\btitle\s*[:=]\s*([^;\n]+)", text, re.I) or \
        re.search(r"(?:project|titled|title)\s+[\"“']([^\"”']+)[\"”']", text, re.I)
    if m:
        ent["title"] = m.group(1).strip().strip("\"'“”")

    label = (r"problem statement|problem|target users|users|customers|impact metric|impact|business model|"
             r"business")
    stop = (r"(?=[;\n]|[.,]?\s+(?:" + label + r")\s*[:=]|[.,]?\s+(?:prototype|pitch\s*deck|deck|demo\s*video|"
            r"video|demo)\b[^.;]*?https?://|$)")
    for m in re.finditer(r"\b(" + label + r")\s*[:=]\s*(.+?)" + stop, text, re.I | re.S):
        ent[FIELD_KEYS[m.group(1).lower()]] = m.group(2).strip().rstrip(".,")

    labelled: set[str] = set()
    for m in re.finditer(r"(prototype|pitch\s*deck|deck|pitch|demo\s*video|video|demo)\s*(?:url|link)?\s*[:=]?\s*"
                         r"(https?://[^\s;,]+)", text, re.I):
        label = m.group(1).lower()
        key = ("prototype_url" if label == "prototype" else
               "pitch_deck_url" if "deck" in label or label == "pitch" else "demo_video_url")
        ent[key] = m.group(2).rstrip(".)")
        labelled.add(m.group(2))
    for url in re.findall(r"https?://[^\s;,]+", text):
        if url not in labelled:
            ent.setdefault(_classify_url(url), url.rstrip(".)"))

    if intent == "score":
        for k in ("impact", "technical", "business"):
            m = re.search(rf"\b{k}\w*\s*[:=]?\s*(\d{{1,2}})\b", text, re.I)
            if m:
                ent[f"score_{k}"] = int(m.group(1))
        m = re.search(r"\b(?:juror|as)\s+([A-Z][\w-]*(?:\s+[A-Z][\w-]*)?)", text)
        ent["juror"] = m.group(1) if m else "Jury Panel"
        m = re.search(r"\bcomment\s*[:=]\s*([^;\n]+)", text, re.I)
        if m:
            ent["comment"] = m.group(1).strip()

    t = text.lower()
    if intent in {"advance_stage", "leaderboard"}:
        if "winner" in t or "grand final" in t:
            ent["from_stage"] = "finalist"
        elif "semi" in t:
            ent["from_stage"] = "submitted"
        elif "final" in t:
            ent["from_stage"] = "semi_finalist"
        elif intent == "advance_stage":
            ent["from_stage"] = "submitted"
    if intent == "list_submissions":
        for s in ("draft", "final", "withdrawn"):
            if re.search(rf"\b{s}\b", t):
                ent["status"] = s
    ent["join_existing"] = bool(re.search(r"\bjoin\b", t))
    return {k: v for k, v in ent.items() if v not in (None, "", [])} | {"emails": ent["emails"]}


def merge_entities(old: dict, new: dict) -> dict:
    merged = dict(old or {})
    for k, v in new.items():
        if k == "emails":
            merged["emails"] = list(dict.fromkeys((old or {}).get("emails", []) + v))
        elif v not in (None, "", []):
            merged[k] = v
    return merged


# --------------------------------------------------------------------------- planning
def _call(tool: str, step: str, **args: Any) -> dict:
    return {"tool": tool, "args": args, "step": step}


def build_plan(intent: str, ent: dict, role: str) -> dict:
    """Return {plan: [str], calls: [dict], missing: [str]}."""
    emails = ent.get("emails", [])
    email = emails[0] if emails else ""
    calls: list[dict] = []
    missing: list[str] = []

    if intent in JURY_INTENTS and role != "jury":
        return {"plan": ["Verify permissions"], "calls": [], "missing": [], "denied": True}

    if intent == "register":
        for key, label in (("full_name", "full name"), ("age", "age"), ("category", "category"),
                           ("project_stage", "project stage")):
            if key not in ent:
                missing.append(label)
        if not email:
            missing.append("e-mail")
        if not missing:
            calls.append(_call("check_eligibility", "Check eligibility rules (age, category, originality)",
                               age=ent["age"], category=ent["category"], project_stage=ent["project_stage"]))
            calls.append(_call("register_participant", "Register the participant (free of charge)",
                               full_name=ent["full_name"], email=email, age=ent["age"], category=ent["category"],
                               project_stage=ent["project_stage"], country=ent.get("country", "")))
            if team := ent.get("team_name"):
                if ent.get("join_existing"):
                    calls.append(_call("add_team_member", f"Join team '{team}'", team_name=team, email=email))
                else:
                    calls.append(_call("create_team", f"Create team '{team}' with the participant as lead",
                                       name=team, lead_email=email, category=ent["category"]))

    elif intent == "create_team":
        if "team_name" not in ent:
            missing.append("team name")
        if not email:
            missing.append("team lead e-mail")
        if not missing:
            if "category" not in ent:
                calls.append(_call("get_participant_status", "Look up the lead's category",
                                   email=email))
            calls.append(_call("create_team", f"Create team '{ent['team_name']}'", name=ent["team_name"],
                               lead_email=email, category=ent.get("category", "{{lead_category}}")))
            for other in emails[1:]:
                calls.append(_call("add_team_member", f"Add member {other}", team_name=ent["team_name"], email=other))

    elif intent == "add_member":
        if "team_name" not in ent:
            missing.append("team name")
        if not emails:
            missing.append("member e-mail(s)")
        if not missing:
            for e in emails:
                calls.append(_call("add_team_member", f"Add {e} to team '{ent['team_name']}'",
                                   team_name=ent["team_name"], email=e))
            calls.append(_call("get_team", "Show the updated team", team_name=ent["team_name"]))

    elif intent == "submit":
        if not email:
            missing.append("submitter e-mail")
        if "title" not in ent:
            missing.append("project title")
        if not missing:
            text_blob = " ".join(str(ent.get(k, "")) for k in
                                 ("title", "problem_statement", "target_users", "impact_metric", "business_model"))
            calls.append(_call("check_english", "Verify all materials are in English", text=text_blob.strip()))
            fields = {k: ent[k] for k in ("problem_statement", "target_users", "impact_metric", "business_model",
                                          "prototype_url", "pitch_deck_url", "demo_video_url") if k in ent}
            calls.append(_call("create_submission", "Create the draft submission", email=email, title=ent["title"],
                               team_name=ent.get("team_name", ""), category=ent.get("category", ""), **fields))
            calls.append(_call("check_submission", "Check prototype, pitch deck and demo video are complete",
                               submission_id="{{submission_id}}"))
            calls.append(_call("finalize_submission", "Finalise the submission for judging (needs your approval)",
                               submission_id="{{submission_id}}"))

    elif intent in {"finalize", "withdraw", "check_submission", "update_submission"}:
        if "submission_id" not in ent:
            missing.append("submission number")
        else:
            sid = ent["submission_id"]
            if intent == "update_submission":
                fields = {k: ent[k] for k in ("title", "problem_statement", "target_users", "impact_metric",
                                              "business_model", "prototype_url", "pitch_deck_url",
                                              "demo_video_url") if k in ent}
                if not fields:
                    missing.append("the fields to update (e.g. 'demo video: https://...')")
                else:
                    calls.append(_call("update_submission", f"Update submission #{sid}", submission_id=sid, **fields))
            calls.append(_call("check_submission", f"Review submission #{sid}", submission_id=sid))
            if intent == "finalize":
                calls.append(_call("finalize_submission", f"Finalise submission #{sid} (needs your approval)",
                                   submission_id=sid))
            if intent == "withdraw":
                calls.append(_call("withdraw_submission", f"Withdraw submission #{sid} (needs your approval)",
                                   submission_id=sid))

    elif intent == "list_submissions":
        calls.append(_call("list_submissions", "List submissions", status=ent.get("status", "")))

    elif intent == "status":
        calls.append(_call("get_participant_status", "Look up registration, team and submissions", email=email))

    elif intent == "eligibility":
        for key, label in (("age", "age"), ("category", "category"), ("project_stage", "project stage")):
            if key not in ent:
                missing.append(label)
        if not missing:
            calls.append(_call("check_eligibility", "Check eligibility rules", age=ent["age"],
                               category=ent["category"], project_stage=ent["project_stage"]))

    elif intent == "score":
        for key, label in (("submission_id", "submission number"), ("score_impact", "impact score"),
                           ("score_technical", "technical score"), ("score_business", "business score")):
            if key not in ent:
                missing.append(label)
        if not missing:
            sid = ent["submission_id"]
            calls.append(_call("check_submission", f"Confirm submission #{sid} is final", submission_id=sid))
            calls.append(_call("score_submission", f"Record jury score for #{sid}", submission_id=sid,
                               juror=ent.get("juror", "Jury Panel"), impact=ent["score_impact"],
                               technical=ent["score_technical"], business=ent["score_business"],
                               comment=ent.get("comment", "")))
            calls.append(_call("get_leaderboard", "Refresh the leaderboard"))

    elif intent == "leaderboard":
        calls.append(_call("get_leaderboard", "Rank final submissions by jury score",
                           stage=ent.get("from_stage", "")))

    elif intent == "advance_stage":
        frm = ent.get("from_stage", "submitted")
        calls.append(_call("get_leaderboard", f"Rank submissions in stage '{frm}'", stage=frm))
        calls.append(_call("preview_advancement", "Preview who advances", from_stage=frm))
        calls.append(_call("advance_stage", "Promote the top submissions (needs your approval)", from_stage=frm))

    else:  # info / unknown
        calls.append(_call("get_challenge_info", "Fetch challenge rules and live statistics"))

    plan = [c["step"] for c in calls] + (["Summarise the outcome"] if calls else [])
    if missing:
        plan = [f"Ask for missing details: {', '.join(missing)}"]
    return {"plan": plan, "calls": calls, "missing": missing}


# --------------------------------------------------------------------------- responding
def _fmt_list(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def _describe(tool: str, res: dict) -> str:
    if not res.get("ok"):
        return f"**{tool.replace('_', ' ').capitalize()} failed:** {res.get('error')}"
    d = res.get("data")
    if tool == "check_eligibility":
        return ("**Eligible** — all challenge rules are met (registration is free)." if d["eligible"]
                else "**Not eligible:**\n" + _fmt_list(d["issues"]))
    if tool == "register_participant":
        return (f"**Registered** {d['full_name']} ({d['email']}) as participant #{d['id']} — category "
                f"*{d['category']}*, stage *{d['project_stage']}*. Registration fee: 0.")
    if tool in {"create_team", "add_team_member", "get_team"}:
        members = ", ".join(f"{m['full_name']} ({m['role']})" for m in d["members"])
        verb = {"create_team": "Created team", "add_team_member": "Updated team", "get_team": "Team"}[tool]
        return (f"**{verb} '{d['name']}'** ({d['category']}) — {len(d['members'])}/{config.MAX_TEAM_SIZE} "
                f"members: {members}.")
    if tool == "get_participant_status":
        p = d["participant"]
        lines = [f"**{p['full_name']}** ({p['email']}) — {p['category']}, {p['project_stage']}."]
        lines.append(f"Team: {d['team']['name']} ({d['team']['role']})" if d["team"] else "Team: none (individual)")
        if d["submissions"]:
            lines.append("Submissions:")
            lines += [f"- #{s['id']} *{s['title']}* — {s['status']}, stage: {s['stage']}" for s in d["submissions"]]
        else:
            lines.append("No submissions yet.")
        return "\n".join(lines)
    if tool == "check_english":
        return ("Language check: materials are in **English**." if d["is_english"]
                else f"Language check: **not English** ({d['reason']}). All materials must be in English.")
    if tool in {"create_submission", "check_submission", "update_submission", "finalize_submission",
                "withdraw_submission"}:
        c = d["completeness"]
        head = {
            "create_submission": f"**Draft submission #{d['id']} created** — *{d['title']}* ({d['category']}).",
            "check_submission": f"**Submission #{d['id']}** *{d['title']}* — status **{d['status']}**, "
                                f"stage {d['stage']}.",
            "update_submission": f"**Submission #{d['id']} updated.**",
            "finalize_submission": f"**Submission #{d['id']} is now FINAL** and entered for judging "
                                   f"(stage: {d['stage']}).",
            "withdraw_submission": f"**Submission #{d['id']} withdrawn.**",
        }[tool]
        if tool in {"finalize_submission", "withdraw_submission", "create_submission"}:
            return head
        if c["complete"]:
            return head + " All required materials are present."
        issues = []
        if c["missing"]:
            issues.append("Missing: " + ", ".join(c["missing"]))
        if c["invalid_urls"]:
            issues.append("Invalid links: " + ", ".join(c["invalid_urls"]))
        if c["non_english_fields"]:
            issues.append("Not in English: " + ", ".join(c["non_english_fields"]))
        return head + "\n" + _fmt_list(issues)
    if tool == "list_submissions":
        if not d:
            return "No submissions found."
        return "**Submissions:**\n" + _fmt_list(
            [f"#{s['id']} *{s['title']}* ({s['category']}) — {s['status']}, {s['stage']}" for s in d])
    if tool == "score_submission":
        return (f"**Score recorded** for #{d['submission_id']} by {d['juror']}: impact {d['impact']}, "
                f"technical {d['technical']}, business {d['business']} (total {d['total']}/30).")
    if tool == "get_leaderboard":
        if not d:
            return "Leaderboard is empty — no final submissions yet."
        rows = [f"{i}. #{r['id']} *{r['title']}* — avg {r['avg_total'] if r['avg_total'] is not None else 'unscored'}"
                f" ({r['num_scores']} score(s), {r['stage']})" for i, r in enumerate(d[:10], 1)]
        return "**Leaderboard:**\n" + "\n".join(rows)
    if tool == "preview_advancement":
        return (f"Advancement preview {d['from_stage']} → {d['to_stage']}: {len(d['selected'])} of "
                f"{d['slots']} slots filled; {len(d['unscored'])} unscored submission(s).")
    if tool == "advance_stage":
        adv = ", ".join(f"#{a['id']}" for a in d["advanced"]) or "none"
        return (f"**Advanced {len(d['advanced'])} submission(s) to {d['to_stage']}:** {adv}. "
                f"{len(d['not_selected'])} not selected.")
    if tool == "get_challenge_info":
        s = d["stats"]
        return (
            "I'm the **Challenge Concierge** for *Create AI Agents*. I can register you, form teams, prepare and "
            "check submissions, and (for jury) score and run selection.\n\n"
            f"**Categories:** {', '.join(d['categories'])}\n"
            f"**Project stages:** {', '.join(d['project_stages'])} (fully commercialised entries are not allowed)\n"
            f"**Teams:** up to {d['max_team_size']} members; every member registers individually. {d['youth_rule']}\n"
            f"**Required materials:** {', '.join(d['required_materials'])} — {d['language']}\n"
            f"**Selection:** {d['selection']}\n"
            f"**Registration fee:** 0\n\n"
            f"Live stats: {s['participants']} participants, {s['teams']} teams, {s['submissions_final']} final "
            f"submissions.\n\n"
            "Try: *Register Jane Doe, email jane@example.com, age 19, category Youth, stage Prototype, team \"Falcons\"*"
        )
    return str(d)


EXAMPLES = {
    "register": "Register Jane Doe, email jane@example.com, age 24, category Healthcare, stage Prototype",
    "create_team": "Create team \"Falcons\" led by jane@example.com",
    "add_member": "Add bob@example.com to team \"Falcons\"",
    "submit": ("Submit project \"MediQueue\" for jane@example.com; problem: ...; target users: ...; impact: ...; "
               "business model: ...; prototype: https://...; deck: https://...; video: https://..."),
    "score": "Score submission 3: impact 8, technical 7, business 9",
}


def respond(state: dict) -> tuple[str, bool]:
    """Return (final_text, needs_human_input)."""
    intent = state.get("intent", "unknown")
    validation = state.get("validation") or {}
    if validation.get("denied"):
        return ("That action is reserved for the jury / organisers. Switch to the jury role (with a valid jury "
                "token) to score submissions or run selection."), False
    missing = validation.get("missing") or []
    if missing:
        ex = EXAMPLES.get(intent)
        msg = f"To continue I need: **{', '.join(missing)}**."
        if ex:
            msg += f"\n\nExample: *{ex}*"
        return msg, True

    parts = [_describe(r["tool"], r["result"]) for r in state.get("tool_results", [])]
    approval = state.get("approval") or {}
    if approval.get("decision") == "rejected":
        parts.append(f"**Cancelled:** you declined `{approval.get('tool')}`, so no change was made.")
    if validation.get("stopped_reason"):
        parts.append(f"*Stopped early: {validation['stopped_reason']}.*")
    if intent == "unknown":
        parts.insert(0, "I wasn't sure what you wanted, so here is what I can help with.")
    text = "\n\n".join(p for p in parts if p)
    if intent == "submit" and not any(r["tool"] == "finalize_submission" and r["result"].get("ok")
                                      for r in state.get("tool_results", [])):
        ctx = state.get("context") or {}
        if ctx.get("submission_id"):
            sid = ctx["submission_id"]
            checks = [r["result"] for r in state.get("tool_results", [])
                      if r["tool"] == "check_submission" and r["result"].get("ok")]
            complete = bool(checks) and checks[-1]["data"]["completeness"]["complete"]
            if complete:
                text += (f"\n\nDraft #{sid} has everything it needs. Say *Finalize submission {sid}* when you "
                         f"are ready to lock it for judging.")
            else:
                text += (f"\n\nYour draft is saved as #{sid}. Add what's missing with e.g. *Update submission "
                         f"{sid} demo video: https://...* then *Finalize submission {sid}*.")
    return text or "Done.", False
