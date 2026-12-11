# Create AI Agents — Challenge Concierge

A **LangGraph-based AI agent**, plus a FastAPI + SQLite portal, built from the three requirement documents
in this folder (BRD, FRD, Technical Specification).

**What it solves:** running an AI challenge means registering people, forming teams, checking eligibility,
chasing missing submission materials, and handing work to the jury for scoring and selection. Most of this is
done by hand and is error-prone. The **Challenge Concierge** agent takes a goal written in plain English (for
example "register me and create my team" or "submit my project"), plans the steps, calls the portal's tools,
checks the results against the challenge rules, and asks a human before any irreversible action.

## Quick start (Windows / PowerShell)

```powershell
.\run.ps1
```

Then open **http://127.0.0.1:8000**. The first run creates `.venv` and installs `requirements.txt`.

Manual alternative:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Check the LLM connection, and see **[TESTING.md](TESTING.md)** for the full manual test walkthrough:

```powershell
.\.venv\Scripts\python scripts\check_llm.py
```

Run the tests (33 tests: services, agent graph, LLM layer, API, workflow builder):

```powershell
.\.venv\Scripts\python -m pytest
```

### LLM configuration (Mistral)

The agent uses **Mistral** through `langchain-mistralai`. Settings live in `.env` (loaded automatically,
git-ignored):

```
LLM_PROVIDER=mistral
MISTRAL_API_KEY=your-key-here
MISTRAL_MODEL=ministral-14b-latest
MISTRAL_FALLBACK_MODEL=ministral-8b-latest
LLM_AGENT_STYLE=plan_execute
LLM_REQUESTS_PER_MINUTE=2
```

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `mistral`, `anthropic`, `offline`, or `auto` (Mistral if `MISTRAL_API_KEY` is set, then Anthropic, then offline) |
| `MISTRAL_MODEL` | `ministral-14b-latest` | Main model. Must support function calling **and** be enabled on your plan; `scripts/check_llm.py` lists the ones your key can use |
| `MISTRAL_FALLBACK_MODEL` | `ministral-8b-latest` | Used when the main model's per-minute budget is used up (separate rate-limit bucket). Empty = none |
| `LLM_AGENT_STYLE` | `plan_execute` | `plan_execute`: **one** LLM call per request plans every step with its arguments; the graph then executes, validates and asks for approval step by step. `react`: the LLM is asked before every tool call (4–8 calls per request; needs a higher-tier plan) |
| `LLM_REQUESTS_PER_MINUTE` | `2` | Requests/minute per model allowed by your plan (Mistral free tier: 2). The client spreads calls across models and waits for a free slot. `0` = no limit |
| `LLM_RATE_LIMIT_WAIT` | `65` | Longest wait for a free slot before falling back to the offline planner |
| `LLM_SUMMARY` | `false` | `true` = one extra call to reword the final answer (facts come from the tool results either way) |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature |
| `JURY_TOKEN` | `jury-dev-token` | Shared secret for jury/organizer actions (`.env` sets it to `change-me`; set your own) |

**How the LLM is used safely:** Mistral turns the user's goal into a plan of tool calls. Every planned call
is checked against the real tool schemas (unknown tools and arguments are dropped, and jury-only tools are
refused for participants). It then runs through the same validator and human-approval gates as before.
Business rules (eligibility, team size, completeness, team category) are enforced in code, not by the model.

With no key, the agent runs a **deterministic offline planner** with the same graph, tools, validation and
approvals. If an LLM call fails (rate limit, network, auth, bad JSON), the trace shows a red ⚠ reason, an
`llm_fallback` audit event is logged, and the request finishes offline.

## Architecture (Tech Spec §3–§5)

```
START → input_processor → planner ─(cond)→ tool_selector ─(cond)→ tool_executor → validator ─(cond)→ tool_selector …
                              │                  │  └────(critical)→ human_approval ─(Command)→ tool_executor | validator
                              └──────(missing info / denied)──────────────→ responder → END
```

| Node | Responsibility |
|---|---|
| `input_processor` | Parses the message, swaps e-mails for tokens (`[EMAIL_1]`) so raw PII never reaches the LLM, finds the intent and details, and merges follow-up answers |
| `planner` | Writes the multi-step plan with tool arguments (Mistral, or the offline planner) |
| `tool_selector` | Picks the next planned tool call (or, in `react` style, asks Mistral with function calling) |
| `human_approval` | `interrupt()`s before `finalize_submission`, `withdraw_submission`, `advance_stage` (TR-06) |
| `tool_executor` | Runs the LangChain tools, restores tokens to real values only at execution, and stores structured results |
| `validator` | Checks the success criteria (eligibility, completeness, English, errors) and decides whether to continue or stop |
| `responder` | Writes the final answer, or asks for the missing details (`needs_human_input`) |

The state follows Tech Spec §4: `messages`, `current_task`, `plan`, `tool_results`, `needs_human_input`,
`final_output`, plus supporting fields. State is saved with **LangGraph `SqliteSaver`** (`data/checkpoints.db`),
which gives multi-turn memory and lets approvals resume.

### Tools (LangChain `@tool`)
`get_challenge_info`, `check_eligibility`, `register_participant`, `get_participant_status`, `create_team`,
`add_team_member`, `get_team`, `check_english`, `create_submission`, `update_submission`, `check_submission`,
`finalize_submission`*, `withdraw_submission`*, `list_submissions`, `get_leaderboard`, and jury-only:
`score_submission`, `preview_advancement`, `advance_stage`* (* = needs human approval).

## Workflow Builder: create a workflow agent from a text requirement

The **Workflow Builder** tab lets anyone describe a workflow in plain English and turn it into a reusable,
runnable agent, e.g. *"When a new participant signs up, check their eligibility, register them and create a team
they lead."*

1. **Design (LLM).** One Mistral call turns the requirement into a JSON workflow definition: named **inputs** and
   ordered **tool steps**. Arguments are literals, `{{inputs.<name>}}` (asked for on each run) or
   `{{steps.<id>.<field>}}` (a field of an earlier step's result, e.g. the new submission's `id`). Parts of the
   requirement no tool can do are reported, not invented. E-mails in the requirement are tokenised first.
2. **Validate (code).** `normalize_spec` checks the design against the real tool schemas: unknown tools and
   arguments are dropped, jury-only tools are refused for participants, broken references are removed, missing
   required arguments are wired to earlier results or new inputs, and a completeness check is always inserted
   before `finalize_submission`. Every change is listed as a warning. The JSON can be edited before saving and is
   validated again on save.
3. **Compile & run (LangGraph).** A saved workflow becomes its own `StateGraph`: one node per step, a conditional
   edge after each (continue, or jump to `finish`), `interrupt()` before critical tools, and a `SqliteSaver`
   checkpointer (`data/workflow_checkpoints.db`) so approvals resume. No LLM is called at run time: runs are
   deterministic, apply the same business checks as the main agent (tool errors, eligibility, English,
   completeness), and are written to the audit log with PII redacted.

Without an LLM (or if the call fails) a keyword-based designer produces the workflow instead, and the UI says so.

| Route | Purpose |
|---|---|
| `POST /api/workflows/generate` | `{requirement, role}` → validated draft `{spec, warnings, mode, mermaid}` (not saved) |
| `POST /api/workflows` | Save a (possibly edited) spec; re-validated |
| `GET /api/workflows`, `GET /api/workflows/{id}` | List / read saved workflow agents |
| `DELETE /api/workflows/{id}` | Delete (jury token) |
| `POST /api/workflows/{id}/run` | `{inputs}` → run snapshot (trace, status, approval request) |
| `POST /api/workflows/runs/{thread_id}/approve` | `{approved}` → resume a paused run |

Jury workflows (using `score_submission`, `preview_advancement`, `advance_stage`) need the jury role and token to
generate, save and run. Code: `app/agent/workflow_builder.py` (design + validation),
`app/agent/workflow_runtime.py` (graph compiler + runner).

## Requirement traceability

| Requirement | Where it is implemented |
|---|---|
| FR-01/02 individual + team registration; each member registers individually | `services.register_participant`, `create_team`, `add_team_member` (members must already be registered) |
| FR-03 category & project stage | `participants.category / project_stage`, validated lists in `config.py` |
| FR-04 / NFR free participation | No payment fields; `registration_fee: 0` returned |
| Max 6 per team, Youth lead under 21 | `config.MAX_TEAM_SIZE`, `YOUTH_MAX_AGE`, enforced in services |
| BR-04 original and not fully commercialised | `DISALLOWED_STAGES` rejected by `check_eligibility` |
| FR-10/11/12 prototype, pitch deck, demo video | Submission fields; `check_submission_completeness` blocks finalisation |
| FR-13 English only | `check_english` (script + vocabulary check) on all text fields |
| FR-14 multiple submissions | No per-participant limit |
| BR-01/02/03, FR-22 problem, need, business, measurable impact | Required submission fields before finalisation |
| Selection: 24 semi-finalists → 12 finalists → final | `score_submission`, `leaderboard`, `advance_stage` |
| TR-01..04 StateGraph, multi-step, LangChain tools, conditional edges | `app/agent/graph.py`, `app/agent/tools.py` |
| TR-05 checkpointer | `SqliteSaver` in `app/agent/runner.py` |
| TR-06 human-in-the-loop | `human_approval` node with `interrupt()` / `Command(resume=…)` |
| TR-07 / BR-06 data protection | PII tokenised before the LLM, e-mails masked in all output, redacted logs and audit trail, jury token on protected endpoints |
| TR-08 logging of decisions & tool calls | `audit_log` table (Audit tab, `/api/audit`) + `data/agent.log` |

## Demo script (Tech Spec §8)

1. **AI Agent** tab → *Register + team*: the agent checks eligibility → registers → creates the team.
2. *Full submission*: language check → draft → completeness check → **pauses for approval** → Approve → final.
3. Switch the role to **Jury** and enter the `JURY_TOKEN` from `.env` (`change-me` there; `jury-dev-token` if unset) → *Score (jury)* → *Selection (jury)* → approve.
4. The **Agent trace** panel shows the goal, plan, every tool call and the validation result; the **Audit Log** tab shows the redacted history.

## REST API
Interactive docs at **/docs**. Main routes: `POST /api/participants`, `GET /api/participants/status`,
`POST /api/teams`, `POST /api/teams/{name}/members`, `POST/GET /api/submissions`,
`PATCH /api/submissions/{id}`, `POST /api/submissions/{id}/finalize|withdraw`, `GET /api/leaderboard`,
jury (`X-Jury-Token`): `POST /api/jury/scores`, `GET /api/jury/advance/preview`, `POST /api/jury/advance`,
`GET /api/audit`; agent: `POST /api/agent/chat`, `POST /api/agent/approve`, `GET /api/agent/history/{thread}`.

## Project layout
```
app/
  config.py        settings and challenge rules
  db.py            SQLite schema and connections
  services.py      business rules (shared by the REST API and the agent tools)
  privacy.py       PII masking and redaction
  main.py          FastAPI app
  agent/           state.py, tools.py, graph.py, offline_brain.py, llm_brain.py, runner.py,
                   workflow_builder.py (text requirement -> workflow spec), workflow_runtime.py
  static/          web UI (index.html, app.js, style.css)
tests/             pytest suite
data/              SQLite databases and logs (created at runtime)
```
