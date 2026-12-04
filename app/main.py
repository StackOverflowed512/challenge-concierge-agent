"""FastAPI application: REST API for the challenge portal + the AI agent endpoints + web UI."""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db, services
from .agent.runner import get_runner
from .privacy import redact_text

STATIC_DIR = Path(__file__).parent / "static"


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact_text(super().format(record))


def _setup_logging() -> None:
    handler = logging.FileHandler(config.DATA_DIR / "agent.log", encoding="utf-8")
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger = logging.getLogger("agent")
    if not logger.handlers:
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    _setup_logging()
    get_runner()
    yield


app = FastAPI(title="Create AI Agents — Challenge Concierge", version="1.0.0", lifespan=lifespan)


@app.exception_handler(services.ServiceError)
async def service_error_handler(_: Request, exc: services.ServiceError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def require_jury(x_jury_token: str = Header(default="")) -> None:
    if not secrets.compare_digest(x_jury_token or "", config.JURY_TOKEN):
        raise HTTPException(status_code=401, detail="Valid X-Jury-Token header required.")


# ----------------------------------------------------------------------------- schemas
class RegistrationIn(BaseModel):
    full_name: str
    email: str
    age: int
    category: str
    project_stage: str
    country: str = ""
    consent_privacy: bool = True


class TeamIn(BaseModel):
    name: str
    lead_email: str
    category: str


class MemberIn(BaseModel):
    email: str


class SubmissionIn(BaseModel):
    email: str
    title: str
    category: str = ""
    team_name: str = ""
    problem_statement: str = ""
    target_users: str = ""
    impact_metric: str = ""
    business_model: str = ""
    prototype_url: str = ""
    pitch_deck_url: str = ""
    demo_video_url: str = ""


class SubmissionUpdate(BaseModel):
    title: str = ""
    problem_statement: str = ""
    target_users: str = ""
    impact_metric: str = ""
    business_model: str = ""
    prototype_url: str = ""
    pitch_deck_url: str = ""
    demo_video_url: str = ""


class ScoreIn(BaseModel):
    submission_id: int
    juror: str
    impact: int = Field(ge=0, le=10)
    technical: int = Field(ge=0, le=10)
    business: int = Field(ge=0, le=10)
    comment: str = ""


class AdvanceIn(BaseModel):
    from_stage: str = "submitted"


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None
    role: str = "participant"


class ApprovalIn(BaseModel):
    thread_id: str
    approved: bool


# ----------------------------------------------------------------------------- general
@app.get("/api/health")
def health():
    return {"status": "ok", "llm_mode": config.llm_mode(), "provider": config.llm_provider(),
            "model": config.llm_model_name()}


@app.get("/api/info")
def info():
    return {
        "categories": config.CATEGORIES,
        "project_stages": config.PROJECT_STAGES,
        "max_team_size": config.MAX_TEAM_SIZE,
        "semi_finalists": config.SEMI_FINALIST_COUNT,
        "finalists": config.FINALIST_COUNT,
        "registration_fee": 0,
    }


@app.get("/api/stats")
def stats():
    return services.stats()


# ----------------------------------------------------------------------------- registration
@app.post("/api/participants", status_code=201)
def register(body: RegistrationIn):
    return services.register_participant(**body.model_dump())


@app.get("/api/participants", dependencies=[Depends(require_jury)])
def participants():
    return services.list_participants()


@app.get("/api/participants/status")
def participant_status(email: str):
    return services.participant_status(email)


@app.post("/api/eligibility")
def eligibility(age: int, category: str, project_stage: str):
    return services.check_eligibility(age, category, project_stage)


@app.post("/api/teams", status_code=201)
def create_team(body: TeamIn):
    return services.create_team(body.name, body.lead_email, body.category)


@app.get("/api/teams")
def teams():
    return services.list_teams()


@app.get("/api/teams/{name}")
def team(name: str):
    return services.get_team(name)


@app.post("/api/teams/{name}/members")
def add_member(name: str, body: MemberIn):
    return services.add_team_member(name, body.email)


# ----------------------------------------------------------------------------- submissions
@app.post("/api/submissions", status_code=201)
def create_submission(body: SubmissionIn):
    return services.create_submission(**body.model_dump())


@app.get("/api/submissions")
def submissions(status: str = "", stage: str = "", category: str = ""):
    return services.list_submissions(status=status, stage=stage, category=category)


@app.get("/api/submissions/{submission_id}")
def submission(submission_id: int):
    return services.get_submission(submission_id)


@app.patch("/api/submissions/{submission_id}")
def update_submission(submission_id: int, body: SubmissionUpdate):
    return services.update_submission(submission_id, **body.model_dump())


@app.post("/api/submissions/{submission_id}/finalize")
def finalize(submission_id: int):
    return services.finalize_submission(submission_id)


@app.post("/api/submissions/{submission_id}/withdraw")
def withdraw(submission_id: int):
    return services.withdraw_submission(submission_id)


# ----------------------------------------------------------------------------- jury
@app.post("/api/jury/scores", dependencies=[Depends(require_jury)])
def score(body: ScoreIn):
    return services.score_submission(**body.model_dump())


@app.get("/api/leaderboard")
def leaderboard(stage: str = ""):
    return services.leaderboard(stage=stage)


@app.get("/api/jury/advance/preview", dependencies=[Depends(require_jury)])
def advance_preview(from_stage: str = "submitted"):
    return services.preview_advancement(from_stage)


@app.post("/api/jury/advance", dependencies=[Depends(require_jury)])
def advance(body: AdvanceIn):
    return services.advance_stage(body.from_stage)


@app.get("/api/audit", dependencies=[Depends(require_jury)])
def audit(thread_id: str = "", limit: int = 200):
    return services.list_audit(thread_id=thread_id, limit=limit)


# ----------------------------------------------------------------------------- agent
@app.post("/api/agent/chat")
def agent_chat(body: ChatIn, x_jury_token: str = Header(default="")):
    role = body.role if body.role in {"participant", "jury"} else "participant"
    if role == "jury" and not secrets.compare_digest(x_jury_token or "", config.JURY_TOKEN):
        raise HTTPException(status_code=401, detail="Jury role requires a valid X-Jury-Token header.")
    return get_runner().chat(body.message, thread_id=body.thread_id, role=role)


@app.post("/api/agent/approve")
def agent_approve(body: ApprovalIn):
    try:
        return get_runner().resume(body.thread_id, body.approved)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/agent/history/{thread_id}")
def agent_history(thread_id: str):
    return get_runner().history(thread_id)


# ----------------------------------------------------------------------------- UI
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
