"""
Database persistence tests.
Verifies that analysis runs are written to the database and survive
subsequent reads — simulating the behaviour required after a container restart.

Each test gets a fresh in-memory SQLite database via the test_db_session fixture
(defined in conftest.py). The app's get_db dependency is overridden for the
duration of each test and restored afterwards, so no state leaks across files.
"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

PAYLOAD = {
    "graph": {
        "nodes": [
            {"id": "A", "capacity": 100, "demand": 80, "recovery_priority": 0.8},
            {"id": "B", "capacity": 80,  "demand": 60, "recovery_priority": 0.6},
        ],
        "edges": [{"source": "A", "target": "B", "capacity": 70, "cost": 1}],
    },
    "budget": 80,
}


def test_analyze_creates_run(test_db_session):
    """POST /api/analyze must write a row to analysis_runs and return run_id."""
    client = TestClient(app)
    r = client.post("/api/analyze", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert "run_id" in body
    assert isinstance(body["run_id"], int)
    assert body["run_id"] > 0


def test_run_persists_and_is_retrievable(test_db_session):
    """A saved run must be retrievable by ID with the same risk_score."""
    client = TestClient(app)
    r1 = client.post("/api/analyze", json=PAYLOAD)
    run_id = r1.json()["run_id"]
    risk_score = r1.json()["risk_score"]

    r2 = client.get(f"/api/runs/{run_id}")
    assert r2.status_code == 200
    body = r2.json()
    assert body["id"] == run_id
    assert body["score"] == pytest.approx(risk_score, abs=1e-4)
    assert "result" in body
    assert "risk_score" in body["result"]


def test_run_appears_in_list(test_db_session):
    """A saved run must appear in GET /api/runs."""
    client = TestClient(app)
    r1 = client.post("/api/analyze", json=PAYLOAD)
    run_id = r1.json()["run_id"]

    r2 = client.get("/api/runs")
    assert r2.status_code == 200
    ids = [run["id"] for run in r2.json()]
    assert run_id in ids


def test_multiple_runs_ordered_newest_first(test_db_session):
    """GET /api/runs must return runs in descending ID order."""
    client = TestClient(app)
    r1 = client.post("/api/analyze", json=PAYLOAD)
    r2 = client.post("/api/analyze", json=PAYLOAD)
    id1 = r1.json()["run_id"]
    id2 = r2.json()["run_id"]

    runs = client.get("/api/runs").json()
    ids = [r["id"] for r in runs]
    assert ids.index(id2) < ids.index(id1)


def test_run_has_created_at(test_db_session):
    """Each run must have a created_at timestamp."""
    client = TestClient(app)
    r = client.post("/api/analyze", json=PAYLOAD)
    run_id = r.json()["run_id"]

    run = client.get(f"/api/runs/{run_id}").json()
    assert "created_at" in run
    assert run["created_at"] is not None


def test_missing_run_returns_404(test_db_session):
    """GET /api/runs/99999 must return 404 for a nonexistent run."""
    client = TestClient(app)
    r = client.get("/api/runs/99999")
    assert r.status_code == 404


def test_run_result_contains_required_fields(test_db_session):
    """The stored result blob must contain all required fields."""
    client = TestClient(app)
    r = client.post("/api/analyze", json=PAYLOAD)
    result = r.json()
    for field in ("risk_score", "critical_nodes", "recommended_actions",
                  "recovery_plan", "network", "run_id"):
        assert field in result, f"Missing field: {field}"
