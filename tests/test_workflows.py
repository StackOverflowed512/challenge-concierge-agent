"""Workflow Builder: requirement text -> validated workflow spec -> compiled LangGraph agent -> runs."""
import json

from langchain_core.messages import AIMessage

from app import config
from app.agent import llm_brain, workflow_builder
from app.agent.workflow_builder import generate_workflow, normalize_spec

JURY = {"X-Jury-Token": "test-jury"}
SUBMIT_REQ = ("Submit a project: check the problem statement is in English, create the draft with all materials, "
              "check it is complete, then finalise it for judging.")
FULL_INPUTS = {
    "email": "jane@example.com", "title": "MediQueue",
    "problem_statement": "Patients in Dubai clinics wait over two hours for appointments",
    "target_users": "Clinics and patients", "impact_metric": "Reduce average wait time by 40 percent",
    "business_model": "SaaS subscription per clinic", "prototype_url": "https://github.com/example/mediqueue",
    "pitch_deck_url": "https://example.com/deck.pdf", "demo_video_url": "https://youtube.com/watch?v=demo",
}


def _register(client):
    client.post("/api/participants", json={"full_name": "Jane Doe", "email": "jane@example.com", "age": 19,
                                           "category": "Youth", "project_stage": "Prototype"})


def test_llm_spec_is_validated_against_tools(monkeypatch):
    reply = json.dumps({
        "name": "Onboard", "description": "d",
        "inputs": [{"name": "Email", "description": "e-mail", "required": True}],
        "steps": [
            {"id": "s1", "tool": "check_eligibility", "args": {"age": "{{inputs.age}}", "category": "Youth",
                                                               "project_stage": "{{inputs.stage}}", "bogus": 1}},
            {"id": "s2", "tool": "delete_everything", "args": {}},
            {"id": "s3", "tool": "advance_stage", "args": {}},
            {"id": "s4", "tool": "create_submission", "args": {"email": "{{inputs.email}}", "title": "X"}},
            {"id": "s5", "tool": "finalize_submission", "args": {"submission_id": "{{steps.s9.id}}"}},
        ],
        "unsupported": ["send an e-mail"]})
    monkeypatch.setattr(config, "LLM_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "x")
    monkeypatch.setattr(llm_brain, "_invoke", lambda *a, **k: AIMessage(content=reply))
    out = generate_workflow("onboard and submit", "participant")
    spec, w = out["spec"], " ".join(out["warnings"])
    assert out["mode"] == "llm"
    assert [s["tool"] for s in spec["steps"]] == ["check_eligibility", "create_submission", "check_submission",
                                                  "finalize_submission"]
    assert "bogus" not in spec["steps"][0]["args"] and "delete_everything" in w and "jury role" in w
    assert "send an e-mail" in w                                          # unsupported parts are reported
    # bad step reference is replaced by the id of the submission created earlier
    assert spec["steps"][3]["args"]["submission_id"] == "{{steps.s4.id}}" and spec["steps"][3]["critical"]
    names = {i["name"]: i for i in spec["inputs"]}
    assert set(names) == {"age", "stage", "email"} and names["age"]["type"] == "integer"


def test_llm_failure_falls_back_to_offline(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "x")

    def boom(*a, **k):
        raise RuntimeError("429 rate limit")
    monkeypatch.setattr(llm_brain, "_invoke", boom)
    out = generate_workflow("check eligibility and register", "participant")
    assert out["mode"] == "offline-fallback" and "429" in out["llm_error"]
    assert [s["tool"] for s in out["spec"]["steps"]] == ["check_eligibility", "register_participant"]


def test_offline_design_orders_checks_before_changes():
    spec, _ = normalize_spec(workflow_builder.offline_design(SUBMIT_REQ))
    assert [s["tool"] for s in spec["steps"]] == ["check_english", "create_submission", "check_submission",
                                                  "finalize_submission"]
    with __import__("pytest").raises(workflow_builder.WorkflowError):
        normalize_spec({"steps": [{"tool": "nope"}]})


def test_generate_save_run_approve(client):
    _register(client)
    out = client.post("/api/workflows/generate", json={"requirement": SUBMIT_REQ}).json()
    assert out["mode"] == "offline" and "finish" in out["mermaid"]
    wf = client.post("/api/workflows", json={"spec": out["spec"], "requirement": SUBMIT_REQ}).json()
    assert client.get("/api/workflows").json()[0]["id"] == wf["id"]

    # required input missing -> rejected before running
    assert client.post(f"/api/workflows/{wf['id']}/run", json={"inputs": {"email": "jane@example.com"}}).status_code == 422

    r = client.post(f"/api/workflows/{wf['id']}/run", json={"inputs": FULL_INPUTS}).json()
    assert r["status"] == "awaiting_approval"
    assert r["awaiting_approval"]["actions"][0]["tool"] == "finalize_submission"
    assert "jane@example.com" not in json.dumps(r)                       # PII masked in the trace
    r = client.post(f"/api/workflows/runs/{r['thread_id']}/approve", json={"approved": True}).json()
    assert r["status"] == "completed" and all(t["ok"] for t in r["trace"])
    assert client.get("/api/submissions").json()[0]["status"] == "final"
    assert client.post(f"/api/workflows/runs/{r['thread_id']}/approve", json={"approved": True}).status_code == 409


def test_run_stops_on_business_rule(client):
    _register(client)
    spec, _ = normalize_spec(workflow_builder.offline_design(SUBMIT_REQ))
    wf = client.post("/api/workflows", json={"spec": spec}).json()
    inputs = {"email": "jane@example.com", "title": "Half done", "problem_statement": "Long clinic waits for patients"}
    r = client.post(f"/api/workflows/{wf['id']}/run", json={"inputs": inputs}).json()
    assert r["status"] == "stopped" and "incomplete" in r["stopped_reason"]
    assert r["awaiting_approval"] is None                                 # never reached finalisation
    assert client.get("/api/submissions").json()[0]["status"] == "draft"


def test_rejecting_approval_stops_run(client):
    _register(client)
    out = client.post("/api/workflows/generate", json={"requirement": SUBMIT_REQ}).json()
    wf = client.post("/api/workflows", json={"spec": out["spec"]}).json()
    r = client.post(f"/api/workflows/{wf['id']}/run", json={"inputs": FULL_INPUTS}).json()
    r = client.post(f"/api/workflows/runs/{r['thread_id']}/approve", json={"approved": False}).json()
    assert r["status"] == "stopped" and "declined" in r["stopped_reason"]
    assert client.get("/api/submissions").json()[0]["status"] == "draft"


def test_jury_workflows_need_token(client):
    req = {"requirement": "Preview which submissions advance to the semi-finals, then advance them.", "role": "jury"}
    assert client.post("/api/workflows/generate", json=req).status_code == 401
    out = client.post("/api/workflows/generate", json=req, headers=JURY).json()
    assert [s["tool"] for s in out["spec"]["steps"]] == ["preview_advancement", "advance_stage"]
    # a participant cannot save a workflow that uses jury tools
    assert client.post("/api/workflows", json={"spec": out["spec"]}).status_code == 422
    wf = client.post("/api/workflows", json={"spec": out["spec"], "role": "jury"}, headers=JURY).json()
    assert client.post(f"/api/workflows/{wf['id']}/run", json={"inputs": {}}).status_code == 401
    assert client.delete(f"/api/workflows/{wf['id']}").status_code == 401
    assert client.delete(f"/api/workflows/{wf['id']}", headers=JURY).status_code == 204
