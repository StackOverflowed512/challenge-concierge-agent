import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["LLM_PROVIDER"] = "offline"  # tests must be deterministic and need no API key
os.environ.setdefault("JURY_TOKEN", "test-jury")


@pytest.fixture()
def fresh(tmp_path, monkeypatch):
    """Point the app at a brand-new SQLite database and checkpointer."""
    from app import config, db
    from app.agent import runner as runner_mod
    from app.agent import workflow_runtime

    monkeypatch.setattr(config, "JURY_TOKEN", "test-jury")
    monkeypatch.setattr(config, "LLM_PROVIDER", "offline")
    db.set_db_path(tmp_path / "app.db")
    r = runner_mod.AgentRunner(tmp_path / "ckpt.db")
    runner_mod.set_runner(r)
    wr = workflow_runtime.WorkflowRunner(tmp_path / "wf_ckpt.db")
    workflow_runtime.set_workflow_runner(wr)
    yield r
    r.close()
    wr.close()
    runner_mod.set_runner(None)
    workflow_runtime.set_workflow_runner(None)


@pytest.fixture()
def client(fresh):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
