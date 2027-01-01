"""LLM layer without network: rate limiter, plan validation, offline parser."""
from langchain_core.messages import AIMessage, HumanMessage

from app import config
from app.agent import llm_brain, offline_brain
from app.agent.state import tokenize_pii


def test_rate_limiter_spreads_over_models_then_waits(monkeypatch):
    monkeypatch.setattr(config, "LLM_REQUESTS_PER_MINUTE", 2)
    llm_brain._calls.clear()
    picks = [llm_brain._reserve_model(["a", "b"]) for _ in range(4)]
    assert [m for m, _ in picks] == ["a", "a", "b", "b"]
    model, wait = llm_brain._reserve_model(["a", "b"])
    assert model is None and 55 < wait <= 61
    llm_brain._calls.clear()


def test_plan_calls_validates_tools_and_role(monkeypatch):
    reply = ('{"intent": "register", "steps": ['
             '{"step": "check", "tool": "check_eligibility", "args": {"age": 19, "category": "Youth", '
             '"project_stage": "Prototype", "bogus": 1}},'
             '{"step": "made up", "tool": "delete_everything", "args": {}},'
             '{"step": "score", "tool": "score_submission", "args": {"submission_id": 1}},'
             '{"step": "final", "tool": "finalize_submission", "args": {"submission_id": "{{submission_id}}"}}'
             '], "missing": []}')
    monkeypatch.setattr(llm_brain, "_invoke", lambda *a, **k: AIMessage(content=reply))
    out = llm_brain.plan_calls([HumanMessage("Register me")], "participant")
    assert [c["tool"] for c in out["calls"]] == ["check_eligibility", "finalize_submission"]
    assert "bogus" not in out["calls"][0]["args"]                 # unknown args dropped
    assert out["dropped"] == ["delete_everything"]                # unknown tools dropped
    assert "approval" in out["calls"][1]["step"]                  # critical step labelled


def test_offline_parser_handles_sentence_separated_fields():
    text, _ = tokenize_pii(
        'Submit project "MediQueue" for a@b.com. Problem: long waits. Target users: clinics. '
        'Impact: cut waits by 40%. Business model: SaaS. Prototype https://github.com/x, deck https://x.com/d.pdf',
        {})
    e = offline_brain.extract_entities(text, offline_brain.detect_intent(text))
    assert e["problem_statement"] == "long waits"
    assert e["target_users"] == "clinics"
    assert e["impact_metric"] == "cut waits by 40%"
    assert e["business_model"] == "SaaS"
    assert e["pitch_deck_url"] == "https://x.com/d.pdf"


def test_submit_plan_always_ends_with_finalize(monkeypatch):
    reply = ('{"intent": "submit", "steps": [{"step": "draft", "tool": "create_submission", '
             '"args": {"email": "[EMAIL_1]", "title": "X"}}], "missing": []}')
    monkeypatch.setattr(llm_brain, "_invoke", lambda *a, **k: AIMessage(content=reply))
    out = llm_brain.plan_calls([HumanMessage("Submit X")], "participant")
    assert [c["tool"] for c in out["calls"]] == ["create_submission", "check_submission", "finalize_submission"]


def test_parse_json_repairs_invalid_escapes():
    # models sometimes escape characters JSON does not allow ("\_", "\'"); valid escapes must survive
    raw = '```json\n{"name": "Team\\_lead", "note": "it\\\'s", "path": "a\\\\b", "q": "say \\"hi\\"\\n"}\n```'
    assert llm_brain._parse_json(raw) == {"name": "Team\\_lead", "note": "it\\'s", "path": "a\\b",
                                          "q": 'say "hi"\n'}
