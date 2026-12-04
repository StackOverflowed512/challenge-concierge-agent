import pytest

from app import services
from app.privacy import mask_email, redact_text

FULL = dict(
    problem_statement="Patients wait over two hours for clinic appointments in Dubai",
    target_users="Clinics and their patients",
    impact_metric="Reduce average wait time by 40 percent",
    business_model="SaaS subscription per clinic",
    prototype_url="https://github.com/example/mq",
    pitch_deck_url="https://example.com/deck.pdf",
    demo_video_url="https://youtube.com/watch?v=1",
)


def reg(name, email, age=25, category="Healthcare", stage="Prototype"):
    return services.register_participant(name, email, age, category, stage)


def test_registration_is_free_and_masks_email(fresh):
    p = reg("Jane Doe", "jane@example.com")
    assert p["registration_fee"] == 0
    assert p["email"] == "j***@example.com"


def test_duplicate_email_rejected(fresh):
    reg("Jane Doe", "jane@example.com")
    with pytest.raises(services.ServiceError):
        reg("Jane Two", "JANE@example.com")


def test_youth_age_rule_and_commercialised_rule(fresh):
    assert not services.check_eligibility(21, "Youth", "Prototype")["eligible"]
    assert services.check_eligibility(20, "Youth", "Prototype")["eligible"]
    assert not services.check_eligibility(30, "Finance", "Fully Commercialized")["eligible"]


def test_team_max_six_members_and_individual_registration(fresh):
    reg("Lead Person", "lead@example.com")
    services.create_team("Alpha", "lead@example.com", "Healthcare")
    with pytest.raises(services.ServiceError, match="No participant"):
        services.add_team_member("Alpha", "ghost@example.com")  # FR-02
    for i in range(5):
        reg(f"Member {i}", f"m{i}@example.com")
        services.add_team_member("Alpha", f"m{i}@example.com")
    reg("Seventh Person", "m7@example.com")
    with pytest.raises(services.ServiceError, match="maximum of 6"):
        services.add_team_member("Alpha", "m7@example.com")


def test_youth_team_needs_lead_under_21(fresh):
    reg("Old Lead", "old@example.com", age=30)
    with pytest.raises(services.ServiceError, match="under 21"):
        services.create_team("Kids", "old@example.com", "Youth")


def test_submission_lifecycle_and_multiple_submissions(fresh):
    reg("Jane Doe", "jane@example.com")
    s1 = services.create_submission("jane@example.com", "MediQueue", **FULL)
    s2 = services.create_submission("jane@example.com", "Second Idea")  # FR-14
    assert s1["completeness"]["complete"]
    assert not s2["completeness"]["complete"]
    with pytest.raises(services.ServiceError, match="not ready"):
        services.finalize_submission(s2["id"])
    final = services.finalize_submission(s1["id"])
    assert final["status"] == "final"


def test_non_english_blocked(fresh):
    reg("Jane Doe", "jane@example.com")
    s = services.create_submission("jane@example.com", "مشروع الذكاء", **FULL)
    assert "title" in s["completeness"]["non_english_fields"]


def test_scoring_and_selection(fresh):
    reg("Jane Doe", "jane@example.com")
    ids = []
    for i in range(3):
        s = services.create_submission("jane@example.com", f"Project {i}", **FULL)
        services.finalize_submission(s["id"])
        services.score_submission(s["id"], "Juror A", 5 + i, 5, 5)
        ids.append(s["id"])
    board = services.leaderboard()
    assert board[0]["id"] == ids[2]
    res = services.advance_stage("submitted")
    assert len(res["advanced"]) == 3
    assert services.get_submission(ids[0])["stage"] == "semi_finalist"


def test_privacy_redaction():
    assert mask_email("someone@example.org") == "s***@example.org"
    assert "123 4567" not in redact_text("Call +971 50 123 4567 or mail a.b@x.io on 2026-11-29 10:00")
    assert "2026-11-29 10:00" in redact_text("at 2026-11-29 10:00")


def test_team_submission_uses_team_category(fresh):
    reg("Jane Doe", "jane@example.com", age=19, category="Youth")
    services.create_team("Falcons", "jane@example.com", "Youth")
    s = services.create_submission("jane@example.com", "MediQueue", category="Healthcare", team_name="Falcons", **FULL)
    assert s["category"] == "Youth"
