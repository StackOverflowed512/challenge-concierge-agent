JURY = {"X-Jury-Token": "test-jury"}


def test_health_and_ui(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "Challenge Concierge" in client.get("/").text


def test_rest_flow(client):
    r = client.post("/api/participants", json={"full_name": "Jane Doe", "email": "jane@example.com", "age": 19,
                                               "category": "Youth", "project_stage": "Prototype"})
    assert r.status_code == 201
    assert client.post("/api/participants", json={"full_name": "Jane Doe", "email": "jane@example.com", "age": 19,
                                                  "category": "Youth", "project_stage": "Prototype"}).status_code == 400
    assert client.post("/api/teams", json={"name": "Falcons", "lead_email": "jane@example.com",
                                           "category": "Youth"}).status_code == 201
    s = client.post("/api/submissions", json={
        "email": "jane@example.com", "title": "MediQueue", "team_name": "Falcons",
        "problem_statement": "Long clinic waits for patients", "target_users": "Clinics and patients",
        "impact_metric": "Reduce wait time by 40 percent", "business_model": "SaaS for clinics",
        "prototype_url": "https://github.com/x", "pitch_deck_url": "https://x.com/d.pdf",
        "demo_video_url": "https://youtube.com/watch?v=1"}).json()
    assert client.post(f"/api/submissions/{s['id']}/finalize").json()["status"] == "final"
    # jury endpoints are protected
    score = {"submission_id": s["id"], "juror": "A", "impact": 9, "technical": 8, "business": 7}
    assert client.post("/api/jury/scores", json=score).status_code == 401
    assert client.post("/api/jury/scores", json=score, headers=JURY).status_code == 200
    assert client.get("/api/leaderboard").json()[0]["avg_total"] == 24
    assert client.get("/api/participants").status_code == 401
    assert client.get("/api/audit", headers=JURY).status_code == 200


def test_agent_endpoints(client):
    r = client.post("/api/agent/chat", json={"message": "What are the rules?"}).json()
    assert r["intent"] == "info" and r["final_output"]
    tid = r["thread_id"]
    assert client.get(f"/api/agent/history/{tid}").json()
    assert client.post("/api/agent/approve", json={"thread_id": tid, "approved": True}).status_code == 409
    assert client.post("/api/agent/chat", json={"message": "Run semi-final selection",
                                                "role": "jury"}).status_code == 401
