"""Central configuration, read from environment variables (never hard-code secrets)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines). Real environment variables take precedence."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if key.strip() and value:
            os.environ.setdefault(key.strip(), value)


_load_dotenv(BASE_DIR / ".env")
DATA_DIR = Path(os.getenv("AGENT_DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Application database (participants, teams, submissions, scores, audit log)
APP_DB_PATH = Path(os.getenv("APP_DB_PATH", DATA_DIR / "challenge.db"))
# LangGraph checkpointer database (agent conversation state)
CHECKPOINT_DB_PATH = Path(os.getenv("CHECKPOINT_DB_PATH", DATA_DIR / "checkpoints.db"))

# LLM settings. If no API key is present the agent uses the offline rule-based planner.
#   LLM_PROVIDER: auto | mistral | anthropic | offline
#   auto -> Mistral if MISTRAL_API_KEY is set, else Anthropic if ANTHROPIC_API_KEY is set, else offline.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", os.getenv("LLM_MODE", "auto")).lower()
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "ministral-14b-latest")
# Used when the main model is rate limited (429); has its own rate-limit bucket. Empty = none.
MISTRAL_FALLBACK_MODEL = os.getenv("MISTRAL_FALLBACK_MODEL", "ministral-8b-latest")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", os.getenv("LLM_MODEL", "claude-opus-5-5"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))  # used for Mistral only
# How the LLM drives the graph:
#   plan_execute (default): ONE LLM call per request plans every step with its tool arguments; the graph then
#                           selects, executes, validates and asks for approval step by step. Best for
#                           rate-limited plans (e.g. 2 requests/minute).
#   react:                  the LLM is called again before every tool call (more adaptive, 4-8 calls/request).
LLM_AGENT_STYLE = os.getenv("LLM_AGENT_STYLE", "plan_execute").lower()
# Optional extra LLM call that rewrites the final answer in natural language (default off: the answer is built
# directly from the structured tool results, which is exact and costs no extra request).
LLM_SUMMARY = os.getenv("LLM_SUMMARY", "false").lower() in {"1", "true", "yes"}
# Longest time to wait for a rate-limit window to reset before falling back to the offline planner.
LLM_RATE_LIMIT_WAIT = float(os.getenv("LLM_RATE_LIMIT_WAIT", "65"))
# Requests per minute allowed per model by your plan (Mistral free tier: 2). 0 = no client-side limit.
LLM_REQUESTS_PER_MINUTE = int(os.getenv("LLM_REQUESTS_PER_MINUTE", "2"))

# Simple shared secret protecting jury / organizer endpoints.
JURY_TOKEN = os.getenv("JURY_TOKEN", "jury-dev-token")

# Challenge rules (from the BRD / FRD)
MAX_TEAM_SIZE = 6
YOUTH_MAX_AGE = 20  # "under 21"
SEMI_FINALIST_COUNT = 24
FINALIST_COUNT = 12

CATEGORIES = [
    "Healthcare",
    "Education",
    "Sustainability",
    "Finance",
    "Public Services",
    "Youth",
]
PROJECT_STAGES = ["Idea", "Prototype", "MVP", "Early Revenue"]
# BR-04: entries must not be fully commercialised
DISALLOWED_STAGES = ["Commercialized", "Fully Commercialized", "Scale-up"]

SELECTION_STAGES = ["submitted", "semi_finalist", "finalist", "winner", "not_selected"]

MAX_TOOL_STEPS = 12  # safety cap on agent tool iterations per request


def llm_provider() -> str:
    """Resolve which LLM backend to use: 'mistral', 'anthropic' or 'offline'."""
    provider = LLM_PROVIDER
    if provider in {"mistral", "anthropic", "offline"}:
        if provider == "mistral" and not os.getenv("MISTRAL_API_KEY"):
            return "offline"
        if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
            return "offline"
        return provider
    if provider == "claude":  # backwards compatibility
        return "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "offline"
    if os.getenv("MISTRAL_API_KEY"):
        return "mistral"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "offline"


def llm_mode() -> str:
    """'llm-plan' (plan_execute) or 'llm' (react) when a hosted model drives the agent, otherwise 'offline'."""
    if llm_provider() == "offline":
        return "offline"
    return "llm" if LLM_AGENT_STYLE == "react" else "llm-plan"


def llm_model_name() -> str | None:
    return {"mistral": MISTRAL_MODEL, "anthropic": ANTHROPIC_MODEL}.get(llm_provider())
