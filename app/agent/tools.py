"""LangChain tools the agent can call (TR-03).

Every tool wraps a function in ``app.services`` and returns a structured dict
``{"ok": bool, "data": ..., "error": ...}`` so the validator node can assess
results reliably (Implementation note 5).
"""
from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import BaseTool, tool

from .. import config, services


def _wrap(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> dict:
    try:
        return {"ok": True, "data": fn(*args, **kwargs)}
    except services.ServiceError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # unexpected failure: report, never crash the graph
        return {"ok": False, "error": f"Internal error: {exc.__class__.__name__}: {exc}"}


# ----------------------------------------------------------------- information
@tool
def get_challenge_info() -> dict:
    """Return the challenge rules: categories, project stages, team size limit, selection stages and live stats."""
    return _wrap(lambda: {
        "categories": config.CATEGORIES,
        "project_stages": config.PROJECT_STAGES,
        "max_team_size": config.MAX_TEAM_SIZE,
        "youth_rule": "Youth category teams must be led by someone under 21.",
        "selection": f"{config.SEMI_FINALIST_COUNT} semi-finalists, then {config.FINALIST_COUNT} finalists, "
                     "then a live Grand Final demo in Dubai.",
        "required_materials": ["AI Agent prototype", "pitch deck", "demo video"],
        "language": "All materials must be in English.",
        "registration_fee": 0,
        "stats": services.stats(),
    })


@tool
def check_eligibility(age: int, category: str, project_stage: str) -> dict:
    """Check whether a person/project is eligible: age vs Youth category, valid category, and that the project
    is original and not fully commercialised."""
    return _wrap(services.check_eligibility, age, category, project_stage)


# ----------------------------------------------------------------- registration
@tool
def register_participant(full_name: str, email: str, age: int, category: str, project_stage: str,
                         country: str = "") -> dict:
    """Register an individual participant (free of charge). Every team member must register individually.
    category: one of the challenge categories. project_stage: Idea, Prototype, MVP or Early Revenue."""
    return _wrap(services.register_participant, full_name=full_name, email=email, age=age, category=category,
                 project_stage=project_stage, country=country)


@tool
def get_participant_status(email: str) -> dict:
    """Look up a participant's registration, team and submissions (with selection stage) by e-mail."""
    return _wrap(services.participant_status, email)


@tool
def create_team(name: str, lead_email: str, category: str) -> dict:
    """Create a team led by an already-registered participant. Teams have at most 6 members."""
    return _wrap(services.create_team, name, lead_email, category)


@tool
def add_team_member(team_name: str, email: str) -> dict:
    """Add an already-registered participant to an existing team (max 6 members)."""
    return _wrap(services.add_team_member, team_name, email)


@tool
def get_team(team_name: str) -> dict:
    """Get a team and its members."""
    return _wrap(services.get_team, team_name)


# ----------------------------------------------------------------- submissions
@tool
def check_english(text: str) -> dict:
    """Check whether a piece of text is written in English (all materials must be in English)."""
    return _wrap(services.check_english, text)


@tool
def create_submission(email: str, title: str, category: str = "", team_name: str = "",
                      problem_statement: str = "", target_users: str = "", impact_metric: str = "",
                      business_model: str = "", prototype_url: str = "", pitch_deck_url: str = "",
                      demo_video_url: str = "") -> dict:
    """Create a DRAFT submission for a registered participant (optionally on behalf of their team).
    Participants may create multiple submissions. Use finalize_submission afterwards to make it final."""
    return _wrap(services.create_submission, email=email, title=title, category=category, team_name=team_name,
                 problem_statement=problem_statement, target_users=target_users, impact_metric=impact_metric,
                 business_model=business_model, prototype_url=prototype_url, pitch_deck_url=pitch_deck_url,
                 demo_video_url=demo_video_url)


@tool
def update_submission(submission_id: int, title: str = "", problem_statement: str = "", target_users: str = "",
                      impact_metric: str = "", business_model: str = "", prototype_url: str = "",
                      pitch_deck_url: str = "", demo_video_url: str = "") -> dict:
    """Update fields of a DRAFT submission. Empty fields are left unchanged."""
    return _wrap(services.update_submission, submission_id, title=title, problem_statement=problem_statement,
                 target_users=target_users, impact_metric=impact_metric, business_model=business_model,
                 prototype_url=prototype_url, pitch_deck_url=pitch_deck_url, demo_video_url=demo_video_url)


@tool
def check_submission(submission_id: int) -> dict:
    """Get a submission and its completeness report (missing materials, invalid links, non-English fields)."""
    return _wrap(services.get_submission, submission_id)


@tool
def finalize_submission(submission_id: int) -> dict:
    """CRITICAL: lock a draft submission as FINAL for judging. Requires human approval."""
    return _wrap(services.finalize_submission, submission_id)


@tool
def withdraw_submission(submission_id: int) -> dict:
    """CRITICAL: withdraw a submission from the challenge. Requires human approval."""
    return _wrap(services.withdraw_submission, submission_id)


@tool
def list_submissions(status: str = "", stage: str = "", category: str = "") -> dict:
    """List submissions, optionally filtered by status (draft/final/withdrawn), stage or category."""
    return _wrap(services.list_submissions, status=status, stage=stage, category=category)


# ----------------------------------------------------------------- jury / organizers
@tool
def score_submission(submission_id: int, juror: str, impact: int, technical: int, business: int,
                     comment: str = "") -> dict:
    """JURY ONLY: score a final submission 0-10 on impact, technical quality and business potential."""
    return _wrap(services.score_submission, submission_id, juror, impact, technical, business, comment)


@tool
def get_leaderboard(stage: str = "") -> dict:
    """Ranked list of final submissions by average jury score, optionally for one selection stage."""
    return _wrap(services.leaderboard, stage=stage)


@tool
def preview_advancement(from_stage: str = "submitted") -> dict:
    """JURY ONLY: preview which submissions would advance from a stage (submitted -> 24 semi-finalists,
    semi_finalist -> 12 finalists, finalist -> winner)."""
    return _wrap(services.preview_advancement, from_stage)


@tool
def advance_stage(from_stage: str = "submitted") -> dict:
    """CRITICAL, JURY ONLY: promote top-scored submissions to the next selection stage. Requires human approval."""
    return _wrap(services.advance_stage, from_stage)


PARTICIPANT_TOOLS: list[BaseTool] = [
    get_challenge_info, check_eligibility, register_participant, get_participant_status, create_team,
    add_team_member, get_team, check_english, create_submission, update_submission, check_submission,
    finalize_submission, withdraw_submission, list_submissions, get_leaderboard,
]
JURY_TOOLS: list[BaseTool] = PARTICIPANT_TOOLS + [score_submission, preview_advancement, advance_stage]

ALL_TOOLS: dict[str, BaseTool] = {t.name: t for t in JURY_TOOLS}

# TR-06: tool calls that need a human decision before they run
CRITICAL_TOOLS = {"finalize_submission", "withdraw_submission", "advance_stage"}
JURY_ONLY_TOOLS = {"score_submission", "preview_advancement", "advance_stage"}


def tools_for_role(role: str) -> list[BaseTool]:
    return JURY_TOOLS if role == "jury" else PARTICIPANT_TOOLS
