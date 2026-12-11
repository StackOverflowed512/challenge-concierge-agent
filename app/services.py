"""Business logic for the challenge: registration, teams, submissions, judging, selection.

All rules from the BRD / FRD are enforced here so that both the REST API and the
AI agent's tools share exactly the same validation.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from . import config
from .db import get_conn, row_to_dict
from .privacy import mask_email, redact


class ServiceError(ValueError):
    """Raised when a request violates a challenge rule or references missing data."""


EMAIL_VALID_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
URL_RE = re.compile(r"^https?://[^\s/$.?#][^\s]*$", re.IGNORECASE)


# --------------------------------------------------------------------------- helpers
def _norm_choice(value: str, choices: list[str], label: str) -> str:
    value = (value or "").strip()
    for c in choices:
        if c.lower() == value.lower():
            return c
    raise ServiceError(f"Unknown {label} '{value}'. Allowed: {', '.join(choices)}.")


def _validate_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not EMAIL_VALID_RE.match(email):
        raise ServiceError("A valid e-mail address is required.")
    return email


def _public_participant(p: dict) -> dict:
    """Participant view with PII masked."""
    return {
        "id": p["id"],
        "full_name": p["full_name"],
        "email": mask_email(p["email"]),
        "age": p["age"],
        "country": p["country"],
        "category": p["category"],
        "project_stage": p["project_stage"],
        "created_at": p["created_at"],
    }


# --------------------------------------------------------------------------- eligibility
def check_eligibility(age: int, category: str, project_stage: str) -> dict:
    issues: list[str] = []
    try:
        age = int(age)
    except (TypeError, ValueError):
        issues.append("Age must be a whole number.")
        age = -1
    if age != -1 and (age <= 0 or age >= 120):
        issues.append("Age must be between 1 and 119.")

    cat_ok = any(c.lower() == (category or "").strip().lower() for c in config.CATEGORIES)
    if not cat_ok:
        issues.append(f"Category must be one of: {', '.join(config.CATEGORIES)}.")
    elif category.strip().lower() == "youth" and age > config.YOUTH_MAX_AGE:
        issues.append("Youth category is only open to participants under 21.")

    stage = (project_stage or "").strip()
    if any(stage.lower() == d.lower() for d in config.DISALLOWED_STAGES):
        issues.append("Entries must be original and not fully commercialised (BR-04).")
    elif not any(stage.lower() == s.lower() for s in config.PROJECT_STAGES):
        issues.append(f"Project stage must be one of: {', '.join(config.PROJECT_STAGES)}.")

    return {"eligible": not issues, "issues": issues, "registration_fee": 0}


# --------------------------------------------------------------------------- participants
def register_participant(
    full_name: str,
    email: str,
    age: int,
    category: str,
    project_stage: str,
    country: str = "",
    consent_privacy: bool = True,
) -> dict:
    full_name = (full_name or "").strip()
    if len(full_name) < 2:
        raise ServiceError("Full name is required.")
    email = _validate_email(email)
    if not consent_privacy:
        raise ServiceError("Consent to the privacy policy is required to register.")
    elig = check_eligibility(age, category, project_stage)
    if not elig["eligible"]:
        raise ServiceError(" ".join(elig["issues"]))
    category = _norm_choice(category, config.CATEGORIES, "category")
    project_stage = _norm_choice(project_stage, config.PROJECT_STAGES, "project stage")

    with get_conn() as conn:
        if conn.execute("SELECT 1 FROM participants WHERE email = ?", (email,)).fetchone():
            raise ServiceError("This e-mail is already registered.")
        cur = conn.execute(
            "INSERT INTO participants (full_name, email, age, country, category, project_stage, consent_privacy)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (full_name, email, int(age), (country or "").strip(), category, project_stage, 1),
        )
        row = conn.execute("SELECT * FROM participants WHERE id = ?", (cur.lastrowid,)).fetchone()
    return {**_public_participant(dict(row)), "registration_fee": 0}


def _get_participant_row(conn, email: str) -> dict:
    row = conn.execute("SELECT * FROM participants WHERE email = ?", (email.strip().lower(),)).fetchone()
    if row is None:
        raise ServiceError(f"No participant registered with e-mail {mask_email(email)}.")
    return dict(row)


def list_participants() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM participants ORDER BY id").fetchall()
    return [_public_participant(dict(r)) for r in rows]


def participant_status(email: str) -> dict:
    email = _validate_email(email)
    with get_conn() as conn:
        p = _get_participant_row(conn, email)
        team = conn.execute(
            "SELECT t.id, t.name, t.category, tm.role FROM team_members tm JOIN teams t ON t.id = tm.team_id"
            " WHERE tm.participant_id = ?",
            (p["id"],),
        ).fetchone()
        subs = conn.execute(
            "SELECT id, title, category, status, stage, created_at, finalized_at FROM submissions"
            " WHERE participant_id = ? OR team_id IN (SELECT team_id FROM team_members WHERE participant_id = ?)"
            " ORDER BY id",
            (p["id"], p["id"]),
        ).fetchall()
    return {
        "participant": _public_participant(p),
        "team": row_to_dict(team),
        "submissions": [dict(s) for s in subs],
    }


# --------------------------------------------------------------------------- teams
def _team_members(conn, team_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT p.*, tm.role FROM team_members tm JOIN participants p ON p.id = tm.participant_id"
        " WHERE tm.team_id = ? ORDER BY tm.role DESC, p.id",
        (team_id,),
    ).fetchall()
    return [{**_public_participant(dict(r)), "role": r["role"]} for r in rows]


def create_team(name: str, lead_email: str, category: str) -> dict:
    name = (name or "").strip()
    if len(name) < 2:
        raise ServiceError("Team name is required.")
    category = _norm_choice(category, config.CATEGORIES, "category")
    lead_email = _validate_email(lead_email)
    with get_conn() as conn:
        lead = _get_participant_row(conn, lead_email)
        if category == "Youth" and lead["age"] > config.YOUTH_MAX_AGE:
            raise ServiceError("A Youth team must be led by a participant under 21.")
        if conn.execute("SELECT 1 FROM teams WHERE name = ?", (name,)).fetchone():
            raise ServiceError(f"Team name '{name}' is already taken.")
        if conn.execute("SELECT 1 FROM team_members WHERE participant_id = ?", (lead["id"],)).fetchone():
            raise ServiceError("The team lead already belongs to a team.")
        cur = conn.execute(
            "INSERT INTO teams (name, category, lead_id) VALUES (?, ?, ?)", (name, category, lead["id"])
        )
        conn.execute(
            "INSERT INTO team_members (team_id, participant_id, role) VALUES (?, ?, 'lead')",
            (cur.lastrowid, lead["id"]),
        )
        return {"id": cur.lastrowid, "name": name, "category": category, "members": _team_members(conn, cur.lastrowid)}


def add_team_member(team_name: str, email: str) -> dict:
    email = _validate_email(email)
    with get_conn() as conn:
        team = conn.execute("SELECT * FROM teams WHERE name = ?", ((team_name or "").strip(),)).fetchone()
        if team is None:
            raise ServiceError(f"Team '{team_name}' does not exist.")
        # FR-02: every team member must register individually first
        p = _get_participant_row(conn, email)
        if conn.execute("SELECT 1 FROM team_members WHERE participant_id = ?", (p["id"],)).fetchone():
            raise ServiceError("This participant already belongs to a team.")
        count = conn.execute("SELECT COUNT(*) FROM team_members WHERE team_id = ?", (team["id"],)).fetchone()[0]
        if count >= config.MAX_TEAM_SIZE:
            raise ServiceError(f"Team '{team['name']}' already has the maximum of {config.MAX_TEAM_SIZE} members.")
        conn.execute(
            "INSERT INTO team_members (team_id, participant_id, role) VALUES (?, ?, 'member')", (team["id"], p["id"])
        )
        return {"id": team["id"], "name": team["name"], "category": team["category"],
                "members": _team_members(conn, team["id"])}


def get_team(name: str) -> dict:
    with get_conn() as conn:
        team = conn.execute("SELECT * FROM teams WHERE name = ?", ((name or "").strip(),)).fetchone()
        if team is None:
            raise ServiceError(f"Team '{name}' does not exist.")
        return {"id": team["id"], "name": team["name"], "category": team["category"],
                "members": _team_members(conn, team["id"])}


def list_teams() -> list[dict]:
    with get_conn() as conn:
        teams = conn.execute("SELECT * FROM teams ORDER BY id").fetchall()
        return [
            {"id": t["id"], "name": t["name"], "category": t["category"], "members": _team_members(conn, t["id"])}
            for t in teams
        ]


# --------------------------------------------------------------------------- language & completeness
# Latin-script letters are accepted; other scripts are flagged as non-English (FR-13).
COMMON_EN = {
    "the", "and", "to", "of", "for", "a", "in", "is", "that", "with", "on", "our", "we", "agent", "ai",
    "users", "by", "it", "this", "are", "an", "helps", "help", "using", "data", "time", "reduce", "from",
}


def check_english(text: str) -> dict:
    text = (text or "").strip()
    if not text:
        return {"is_english": True, "confidence": 0.0, "reason": "empty text"}
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return {"is_english": True, "confidence": 0.5, "reason": "no letters"}
    non_latin = [ch for ch in letters if "LATIN" not in unicodedata.name(ch, "")]
    latin_ratio = 1 - len(non_latin) / len(letters)
    words = re.findall(r"[a-zA-Z']+", text.lower())
    common = sum(1 for w in words if w in COMMON_EN)
    word_ratio = common / len(words) if words else 0
    is_en = latin_ratio >= 0.9 and (len(words) < 6 or word_ratio >= 0.05)
    reason = "ok" if is_en else (
        "contains non-Latin script" if latin_ratio < 0.9 else "few common English words detected"
    )
    return {"is_english": is_en, "confidence": round(0.5 * latin_ratio + 0.5 * min(word_ratio * 4, 1), 2),
            "reason": reason}


REQUIRED_FOR_FINAL = {
    "title": "project title",
    "problem_statement": "problem statement (BR-01)",
    "target_users": "target users / customer need (BR-02)",
    "impact_metric": "measurable impact metric (FR-22)",
    "business_model": "business / scalability model (BR-03)",
    "prototype_url": "AI Agent prototype link (FR-10)",
    "pitch_deck_url": "pitch deck link (FR-11)",
    "demo_video_url": "demo video link (FR-12)",
}
URL_FIELDS = ("prototype_url", "pitch_deck_url", "demo_video_url")
TEXT_FIELDS = ("title", "problem_statement", "target_users", "impact_metric", "business_model")


def check_submission_completeness(fields: dict) -> dict:
    missing = [label for key, label in REQUIRED_FOR_FINAL.items() if not str(fields.get(key) or "").strip()]
    invalid_urls = [k for k in URL_FIELDS if fields.get(k) and not URL_RE.match(str(fields[k]).strip())]
    non_english = []
    for k in TEXT_FIELDS:
        if fields.get(k) and not check_english(str(fields[k]))["is_english"]:
            non_english.append(k)
    return {
        "complete": not missing and not invalid_urls and not non_english,
        "missing": missing,
        "invalid_urls": invalid_urls,
        "non_english_fields": non_english,
    }


# --------------------------------------------------------------------------- submissions
SUBMISSION_FIELDS = (
    "title", "problem_statement", "target_users", "impact_metric", "business_model",
    "prototype_url", "pitch_deck_url", "demo_video_url",
)


def create_submission(email: str, title: str, category: str = "", team_name: str = "", **fields: Any) -> dict:
    """Create a draft submission. FR-14: a participant may create several submissions."""
    email = _validate_email(email)
    title = (title or "").strip()
    if not title:
        raise ServiceError("A project title is required.")
    for k in URL_FIELDS:
        v = (fields.get(k) or "").strip()
        if v and not URL_RE.match(v):
            raise ServiceError(f"{k.replace('_', ' ')} must be an http(s) link.")
    with get_conn() as conn:
        p = _get_participant_row(conn, email)
        team_id = None
        if team_name:
            team = conn.execute("SELECT * FROM teams WHERE name = ?", (team_name.strip(),)).fetchone()
            if team is None:
                raise ServiceError(f"Team '{team_name}' does not exist.")
            if not conn.execute(
                "SELECT 1 FROM team_members WHERE team_id = ? AND participant_id = ?", (team["id"], p["id"])
            ).fetchone():
                raise ServiceError("Only members of the team can submit on its behalf.")
            team_id = team["id"]
            category = team["category"]  # a team's entry always competes in the team's category
        category = _norm_choice(category or p["category"], config.CATEGORIES, "category")
        values = {k: (fields.get(k) or "").strip() for k in SUBMISSION_FIELDS if k != "title"}
        cur = conn.execute(
            "INSERT INTO submissions (participant_id, team_id, title, category, problem_statement, target_users,"
            " impact_metric, business_model, prototype_url, pitch_deck_url, demo_video_url)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (p["id"], team_id, title, category, values["problem_statement"], values["target_users"],
             values["impact_metric"], values["business_model"], values["prototype_url"],
             values["pitch_deck_url"], values["demo_video_url"]),
        )
        sub = dict(conn.execute("SELECT * FROM submissions WHERE id = ?", (cur.lastrowid,)).fetchone())
    sub["completeness"] = check_submission_completeness(sub)
    return sub


def get_submission(submission_id: int) -> dict:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT s.*, t.name AS team_name, p.full_name AS submitter FROM submissions s"
            " JOIN participants p ON p.id = s.participant_id LEFT JOIN teams t ON t.id = s.team_id WHERE s.id = ?",
            (int(submission_id),),
        ).fetchone()
        if row is None:
            raise ServiceError(f"Submission #{submission_id} does not exist.")
        sub = dict(row)
        sub["scores"] = [dict(r) for r in conn.execute(
            "SELECT juror, round, impact, technical, business, comment FROM scores WHERE submission_id = ?",
            (sub["id"],)).fetchall()]
    sub["completeness"] = check_submission_completeness(sub)
    return sub


def update_submission(submission_id: int, **fields: Any) -> dict:
    sub = get_submission(submission_id)
    if sub["status"] != "draft":
        raise ServiceError("Only draft submissions can be edited.")
    updates = {k: str(v).strip() for k, v in fields.items() if k in SUBMISSION_FIELDS and v not in (None, "")}
    for k in URL_FIELDS:
        if k in updates and not URL_RE.match(updates[k]):
            raise ServiceError(f"{k.replace('_', ' ')} must be an http(s) link.")
    if updates:
        sets = ", ".join(f"{k} = ?" for k in updates)
        with get_conn() as conn:
            conn.execute(f"UPDATE submissions SET {sets} WHERE id = ?", (*updates.values(), sub["id"]))
    return get_submission(submission_id)


def finalize_submission(submission_id: int) -> dict:
    sub = get_submission(submission_id)
    if sub["status"] == "final":
        raise ServiceError("Submission is already final.")
    if sub["status"] == "withdrawn":
        raise ServiceError("A withdrawn submission cannot be finalised.")
    comp = sub["completeness"]
    if not comp["complete"]:
        problems = []
        if comp["missing"]:
            problems.append("missing: " + ", ".join(comp["missing"]))
        if comp["invalid_urls"]:
            problems.append("invalid links: " + ", ".join(comp["invalid_urls"]))
        if comp["non_english_fields"]:
            problems.append("not in English: " + ", ".join(comp["non_english_fields"]))
        raise ServiceError("Submission is not ready — " + "; ".join(problems))
    with get_conn() as conn:
        conn.execute(
            "UPDATE submissions SET status = 'final', finalized_at = datetime('now') WHERE id = ?", (sub["id"],)
        )
    return get_submission(submission_id)


def withdraw_submission(submission_id: int) -> dict:
    sub = get_submission(submission_id)
    if sub["status"] == "withdrawn":
        raise ServiceError("Submission is already withdrawn.")
    with get_conn() as conn:
        conn.execute("UPDATE submissions SET status = 'withdrawn' WHERE id = ?", (sub["id"],))
    return get_submission(submission_id)


def list_submissions(status: str = "", stage: str = "", category: str = "") -> list[dict]:
    q = ("SELECT s.id, s.title, s.category, s.status, s.stage, s.created_at, s.finalized_at, t.name AS team_name,"
         " p.full_name AS submitter FROM submissions s JOIN participants p ON p.id = s.participant_id"
         " LEFT JOIN teams t ON t.id = s.team_id WHERE 1=1")
    params: list[Any] = []
    if status:
        q += " AND s.status = ?"
        params.append(status)
    if stage:
        q += " AND s.stage = ?"
        params.append(stage)
    if category:
        q += " AND s.category = ? COLLATE NOCASE"
        params.append(category)
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY s.id", params).fetchall()]


# --------------------------------------------------------------------------- judging & selection
def score_submission(submission_id: int, juror: str, impact: int, technical: int, business: int,
                     comment: str = "", round: str = "initial") -> dict:
    sub = get_submission(submission_id)
    if sub["status"] != "final":
        raise ServiceError("Only final submissions can be scored.")
    juror = (juror or "").strip()
    if not juror:
        raise ServiceError("Juror name is required.")
    vals = {}
    for name, v in (("impact", impact), ("technical", technical), ("business", business)):
        try:
            iv = int(v)
        except (TypeError, ValueError):
            raise ServiceError(f"{name} score must be a number 0-10.")
        if not 0 <= iv <= 10:
            raise ServiceError(f"{name} score must be between 0 and 10.")
        vals[name] = iv
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO scores (submission_id, juror, round, impact, technical, business, comment)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT(submission_id, juror, round) DO UPDATE SET impact = excluded.impact,"
            " technical = excluded.technical, business = excluded.business, comment = excluded.comment",
            (sub["id"], juror, round, vals["impact"], vals["technical"], vals["business"], comment or ""),
        )
    total = vals["impact"] + vals["technical"] + vals["business"]
    return {"submission_id": sub["id"], "juror": juror, "round": round, **vals, "total": total}


def leaderboard(stage: str = "", limit: int = 100) -> list[dict]:
    q = ("SELECT s.id, s.title, s.category, s.stage, t.name AS team_name, COUNT(sc.id) AS num_scores,"
         " ROUND(AVG(sc.impact), 2) AS avg_impact, ROUND(AVG(sc.technical), 2) AS avg_technical,"
         " ROUND(AVG(sc.business), 2) AS avg_business,"
         " ROUND(AVG(sc.impact + sc.technical + sc.business), 2) AS avg_total"
         " FROM submissions s LEFT JOIN scores sc ON sc.submission_id = s.id LEFT JOIN teams t ON t.id = s.team_id"
         " WHERE s.status = 'final'")
    params: list[Any] = []
    if stage:
        q += " AND s.stage = ?"
        params.append(stage)
    q += " GROUP BY s.id ORDER BY avg_total IS NULL, avg_total DESC, avg_impact DESC, s.id LIMIT ?"
    params.append(int(limit))
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q, params).fetchall()]


STAGE_FLOW = {"submitted": "semi_finalist", "semi_finalist": "finalist", "finalist": "winner"}
STAGE_DEFAULT_COUNT = {"semi_finalist": config.SEMI_FINALIST_COUNT, "finalist": config.FINALIST_COUNT, "winner": 1}


def preview_advancement(from_stage: str) -> dict:
    if from_stage not in STAGE_FLOW:
        raise ServiceError(f"Cannot advance from stage '{from_stage}'. Use one of: {', '.join(STAGE_FLOW)}.")
    to_stage = STAGE_FLOW[from_stage]
    count = STAGE_DEFAULT_COUNT[to_stage]
    board = [r for r in leaderboard(stage=from_stage, limit=1000) if r["num_scores"] > 0]
    unscored = [r for r in leaderboard(stage=from_stage, limit=1000) if r["num_scores"] == 0]
    return {
        "from_stage": from_stage,
        "to_stage": to_stage,
        "slots": count,
        "selected": board[:count],
        "not_selected": board[count:],
        "unscored": [{"id": r["id"], "title": r["title"]} for r in unscored],
    }


def advance_stage(from_stage: str) -> dict:
    """Promote the top-scoring final submissions to the next selection stage."""
    preview = preview_advancement(from_stage)
    if not preview["selected"]:
        raise ServiceError(f"No scored final submissions in stage '{from_stage}' to advance.")
    with get_conn() as conn:
        for r in preview["selected"]:
            conn.execute("UPDATE submissions SET stage = ? WHERE id = ?", (preview["to_stage"], r["id"]))
        for r in preview["not_selected"]:
            conn.execute("UPDATE submissions SET stage = 'not_selected' WHERE id = ?", (r["id"],))
    return {
        "from_stage": from_stage,
        "to_stage": preview["to_stage"],
        "advanced": [{"id": r["id"], "title": r["title"], "avg_total": r["avg_total"]} for r in preview["selected"]],
        "not_selected": [{"id": r["id"], "title": r["title"]} for r in preview["not_selected"]],
        "unscored_left_in_stage": preview["unscored"],
    }


# --------------------------------------------------------------------------- stats & audit
def stats() -> dict:
    with get_conn() as conn:
        one = lambda q: conn.execute(q).fetchone()[0]  # noqa: E731
        by_cat = conn.execute(
            "SELECT category, COUNT(*) AS n FROM submissions WHERE status = 'final' GROUP BY category"
        ).fetchall()
        by_stage = conn.execute(
            "SELECT stage, COUNT(*) AS n FROM submissions WHERE status = 'final' GROUP BY stage"
        ).fetchall()
        return {
            "participants": one("SELECT COUNT(*) FROM participants"),
            "teams": one("SELECT COUNT(*) FROM teams"),
            "submissions_total": one("SELECT COUNT(*) FROM submissions"),
            "submissions_final": one("SELECT COUNT(*) FROM submissions WHERE status = 'final'"),
            "submissions_draft": one("SELECT COUNT(*) FROM submissions WHERE status = 'draft'"),
            "scores": one("SELECT COUNT(*) FROM scores"),
            "final_by_category": {r["category"]: r["n"] for r in by_cat},
            "final_by_stage": {r["stage"]: r["n"] for r in by_stage},
            "registration_fee": 0,
        }


# --------------------------------------------------------------------------- workflow agents
def _workflow_row(row) -> dict:
    d = dict(row)
    d["spec"] = json.loads(d["spec"])
    return d


def save_workflow(spec: dict, requirement: str = "", role: str = "participant") -> dict:
    """Store a validated workflow spec (see app.agent.workflow_builder.normalize_spec)."""
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO workflows (name, description, requirement, role, spec) VALUES (?, ?, ?, ?, ?)",
            (spec["name"], spec.get("description", ""), redact((requirement or "").strip())[:4000], role,
             json.dumps(spec, ensure_ascii=False)),
        )
        return _workflow_row(conn.execute("SELECT * FROM workflows WHERE id = ?", (cur.lastrowid,)).fetchone())


def get_workflow(workflow_id: int) -> dict:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM workflows WHERE id = ?", (int(workflow_id),)).fetchone()
    if row is None:
        raise ServiceError(f"Workflow #{workflow_id} does not exist.")
    return _workflow_row(row)


def list_workflows() -> list[dict]:
    with get_conn() as conn:
        return [_workflow_row(r) for r in conn.execute("SELECT * FROM workflows ORDER BY id DESC").fetchall()]


def delete_workflow(workflow_id: int) -> None:
    with get_conn() as conn:
        if conn.execute("DELETE FROM workflows WHERE id = ?", (int(workflow_id),)).rowcount == 0:
            raise ServiceError(f"Workflow #{workflow_id} does not exist.")


def audit(event: str, detail: Any = "", thread_id: str = "") -> None:
    """Write a PII-redacted audit entry (TR-08)."""
    if not isinstance(detail, str):
        detail = json.dumps(redact(detail), default=str, ensure_ascii=False)
    else:
        detail = redact(detail)
    with get_conn() as conn:
        conn.execute("INSERT INTO audit_log (thread_id, event, detail) VALUES (?, ?, ?)",
                     (thread_id or "", event, detail[:4000]))


def list_audit(thread_id: str = "", limit: int = 200) -> list[dict]:
    q = "SELECT * FROM audit_log"
    params: list[Any] = []
    if thread_id:
        q += " WHERE thread_id = ?"
        params.append(thread_id)
    q += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(q, params).fetchall()]
