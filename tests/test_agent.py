"""End-to-end tests of the LangGraph agent (offline planner, SQLite checkpointer)."""
from app import services
from app.agent.graph import build_graph

SUBMIT = ('Submit project "MediQueue" for jane@example.com, team "Falcons"; problem: Patients in Dubai clinics '
          'wait over 2 hours for appointments; target users: clinics and patients; impact: reduce average wait '
          'time by 40 percent; business model: SaaS subscription per clinic; prototype: https://github.com/x/mq; '
          'deck: https://example.com/deck.pdf; video: https://youtube.com/watch?v=1')


def test_graph_has_spec_nodes():
    g = build_graph().get_graph()
    for node in ["input_processor", "planner", "tool_selector", "tool_executor", "validator", "responder",
                 "human_approval"]:
        assert node in g.nodes


def test_register_plan_and_team(fresh):
    r = fresh.chat('Register Jane Doe, email jane@example.com, age 19, category Youth, stage Prototype, '
                   'team "Falcons"', "t1")
    assert r["intent"] == "register"
    assert [t["tool"] for t in r["tool_results"]] == ["check_eligibility", "register_participant", "create_team"]
    assert r["validation"]["success_criteria_met"]
    assert "jane@example.com" not in r["final_output"]  # PII masked
    assert services.get_team("Falcons")["members"][0]["full_name"] == "Jane Doe"


def test_multi_turn_missing_information_uses_checkpointer(fresh):
    r = fresh.chat("Register Bob Smith, age 25", "t2")
    assert r["needs_human_input"]
    r = fresh.chat("email bob@example.com, category Healthcare, stage Idea", "t2")
    assert r["intent"] == "register"
    assert r["validation"]["success_criteria_met"]


def test_ineligible_stops_before_registration(fresh):
    r = fresh.chat("Register Old Timer, email old@example.com, age 40, category Youth, stage MVP", "t3")
    assert [t["tool"] for t in r["tool_results"]] == ["check_eligibility"]
    assert services.list_participants() == []


def test_submission_requires_human_approval(fresh):
    fresh.chat('Register Jane Doe, email jane@example.com, age 19, category Youth, stage Prototype, '
               'team "Falcons"', "t4")
    r = fresh.chat(SUBMIT, "t4")
    assert r["awaiting_approval"]["actions"][0]["tool"] == "finalize_submission"
    assert services.get_submission(1)["status"] == "draft"
    r = fresh.resume("t4", True)
    assert r["awaiting_approval"] is None
    assert services.get_submission(1)["status"] == "final"
    assert "FINAL" in r["final_output"]


def test_rejected_approval_changes_nothing(fresh):
    fresh.chat('Register Jane Doe, email jane@example.com, age 19, category Youth, stage Prototype, '
               'team "Falcons"', "t5")
    fresh.chat(SUBMIT, "t5")
    r = fresh.resume("t5", False)
    assert services.get_submission(1)["status"] == "draft"
    assert "declined" in r["final_output"]


def test_jury_only_actions_denied_for_participant(fresh):
    r = fresh.chat("Score submission 1: impact 8, technical 7, business 9", "t6", role="participant")
    assert r["validation"].get("denied")
    assert r["tool_results"] == []


def test_jury_scoring_and_selection(fresh):
    fresh.chat('Register Jane Doe, email jane@example.com, age 19, category Youth, stage Prototype, '
               'team "Falcons"', "t7")
    fresh.chat(SUBMIT, "t7")
    fresh.resume("t7", True)
    r = fresh.chat("Score submission 1: impact 8, technical 7, business 9 as juror Amina", "j1", role="jury")
    assert any(t["tool"] == "score_submission" and t["result"]["ok"] for t in r["tool_results"])
    r = fresh.chat("Run semi-final selection", "j1", role="jury")
    assert r["awaiting_approval"]["actions"][0]["tool"] == "advance_stage"
    fresh.resume("j1", True)
    assert services.get_submission(1)["stage"] == "semi_finalist"


def test_audit_log_is_redacted(fresh):
    fresh.chat("What is the status of jane@example.com", "t8")
    entries = services.list_audit()
    assert entries
    assert all("jane@example.com" not in e["detail"] for e in entries)
