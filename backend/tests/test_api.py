from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_analyze_graph():
    payload = {
        "budget": 40,
        "graph": {
            "nodes": [
                {"id": "gateway", "capacity": 100, "demand": 95, "recovery_priority": 0.9},
                {"id": "db", "capacity": 80, "demand": 70, "recovery_priority": 0.8},
                {"id": "worker", "capacity": 50, "demand": 20, "recovery_priority": 0.4},
            ],
            "edges": [
                {"source": "gateway", "target": "db", "capacity": 80, "cost": 1},
                {"source": "db", "target": "worker", "capacity": 40, "cost": 2},
            ],
        },
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "risk_score" in body
    assert len(body["network"]["nodes"]) == 3


def test_reject_duplicate_node_ids():
    payload = {
        "budget": 20,
        "graph": {
            "nodes": [
                {"id": "node", "capacity": 10, "demand": 5},
                {"id": "node", "capacity": 10, "demand": 5},
            ],
            "edges": [],
        },
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 422


def test_reject_edge_with_unknown_node():
    payload = {
        "budget": 20,
        "graph": {
            "nodes": [{"id": "node", "capacity": 10, "demand": 5}],
            "edges": [{"source": "node", "target": "missing", "capacity": 10, "cost": 1}],
        },
    }
    response = client.post("/api/analyze", json=payload)
    assert response.status_code == 422
