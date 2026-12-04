# How to test the Challenge Concierge (with Mistral)

All commands run in **PowerShell** from the project folder:

```powershell
cd C:\Users\91798\Desktop\AI_AGENT
```

---

## Step 0 — Mistral settings (already done)

`.env` is set up for your key (checked on 2026-12-04):

| Finding | Setting |
|---|---|
| `mistral-small` / `mistral-medium` are **not enabled** on this plan (limit 0) | `MISTRAL_MODEL=ministral-14b-latest` (best tool-calling model available) |
| Plan allows **2 requests/minute per model** | `MISTRAL_FALLBACK_MODEL=ministral-8b-latest`, `LLM_REQUESTS_PER_MINUTE=2`, `LLM_AGENT_STYLE=plan_execute` (1 call per request) |

Because of the 2/minute limit, sending several messages quickly makes the agent **wait up to about a minute**
for a free slot (the chat says so while it waits). That is expected. A paid tier removes the wait; then
set `LLM_REQUESTS_PER_MINUTE` to your new limit.

## Step 1 — Check the LLM connection

```powershell
.\.venv\Scripts\python scripts\check_llm.py
```

Expected when everything is fixed:

```
Provider: mistral   Model: ministral-14b-latest
[ OK ] API key accepted (51 models visible)
[ OK ] Model 'ministral-14b-latest' is available
[ OK ] Chat completion works
[ OK ] Agent planner works -> intent=register, tools: check_eligibility -> register_participant
[INFO] Client-side limit: 2 requests/minute per model (fallback model: ministral-8b-latest)
```

If a line says `[FAIL]`, it tells you exactly what to change. Repeat until all lines are `[ OK ]`.

## Step 2 — Run the automated tests

```powershell
.\.venv\Scripts\python -m pytest
```

Expected: `26 passed`. (These tests use the offline planner on purpose, so they don't need the API or cost money.)

## Step 3 — Start the app

```powershell
.\run.ps1
```

Leave this window open, then open **http://127.0.0.1:8000** in your browser.

Check the badge at the top right of the page. It should read **`LLM: mistral · ministral-14b-latest`**.
If it says `Planner: offline (rule-based)`, the key or provider in `.env` isn't being picked up: stop the server
(`Ctrl+C`), fix `.env`, and start it again. The server only reads `.env` when it starts.

## Step 4 — Test the agent (AI Agent tab)

For each message, look at the **Agent trace** panel on the right:
- **Planner** should say `llm-plan`. If it says `offline-fallback`, a red ⚠ line under it explains why (402, 401, 429...).
- **Plan** lists the steps the model planned; **Tool calls** shows each tool with ✓ ok or ✗ error.

Type these messages one at a time (or click the example chips under the chat box):

| # | Type this | What should happen |
|---|---|---|
| 1 | `What are the rules?` | Calls `get_challenge_info` and summarises categories, team size, materials, selection |
| 2 | `Register Jane Doe, email jane@example.com, age 19, from UAE, category Youth, stage Prototype, and create team "Falcons"` | `check_eligibility` → `register_participant` → `create_team`. The reply shows the e-mail masked as `j***@example.com` |
| 3 | `Register Omar Ali, email omar@example.com, age 40, category Youth, stage MVP` | Eligibility fails (Youth is under 21 only), so **nothing is registered** |
| 4 | `I want to register, my name is Sara Khan` | Agent asks for the missing details (age, category, stage, e-mail) |
| 5 | Then reply: `sara@example.com, age 22, category Healthcare, stage Idea` | Agent remembers the earlier message and completes the registration |
| 6 | `Add sara@example.com to team "Falcons"` | Team now shows 2/6 members |
| 7 | Click the **Full submission** chip, then Send | English check → draft created → completeness check → **yellow "Approval needed" box** for `finalize_submission` |
| 8 | Click **Approve** | Submission #1 becomes **FINAL** |
| 9 | `Submit project "Half" for sara@example.com; prototype: https://github.com/x/half` | Draft created but **not finalised** (no approval is asked); the reply lists the missing pitch deck, demo video, etc. |
| 10 | `Withdraw submission 2` → click **Reject** | Nothing changes; the reply says you declined |

### Jury flow
1. At the top right, change **Role** to **Jury / Organizer** and enter the `JURY_TOKEN` value from `.env` (currently `change-me`).
2. `Score submission 1: impact 8, technical 7, business 9 as juror Amina` → the score is recorded and the leaderboard is shown.
3. `Run semi-final selection` → approval box for `advance_stage` → **Approve** → submission #1 moves to `semi_finalist`.
4. Switch back to **Participant** and send `Score submission 1: impact 1, technical 1, business 1`. It must be **refused**, because jury-only actions are blocked for participants.

## Step 5 — Check the other tabs

| Tab | What to check |
|---|---|
| **Register** | Register someone with the form, then use *Check my status* with their e-mail |
| **Teams** | The team from Step 4 is listed with its members (★ = lead). Adding a 7th member must fail (max 6) |
| **Submissions** | Drafts show a **Finalise** button. Finalising an incomplete draft must show an error |
| **Jury & Leaderboard** | Stats and ranking; *Preview* / *Advance* selection (jury token needed) |
| **Audit Log** | (jury role) Every plan, tool call, approval and `llm_fallback` is listed. **No full e-mail address should appear anywhere** |

## Step 6 — Check the API directly (optional)

Open **http://127.0.0.1:8000/docs** to try every endpoint in the browser, or from a second PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Expected: `llm_mode: llm-plan`, `provider: mistral`, `model: ministral-14b-latest`.

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/agent/chat -ContentType 'application/json' -Body '{"message":"What are the rules?"}'
```

## Reset the data

Stop the server (`Ctrl+C`), then:

```powershell
Remove-Item data\*.db* -ErrorAction SilentlyContinue
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Trace shows `offline-fallback` + "402" | Mistral account has no plan → Step 0 |
| Trace shows `offline-fallback` + "401" | Wrong key in `.env` → create a new key at console.mistral.ai/api-keys |
| Trace shows `offline-fallback` + "model is not available" | Change `MISTRAL_MODEL` → Step 0 |
| Reply takes ~1 minute | Normal on the 2 requests/minute plan: the agent waits for a free slot instead of failing |
| Trace shows `offline-fallback` + "rate limit" | You sent messages faster than the plan allows for over a minute; wait and retry |
| Port 8000 already in use | Another server is still running; close it, or run `.\.venv\Scripts\python -m uvicorn app.main:app --port 8001` |
