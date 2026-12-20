# Autonomous Recovery and Optimization System

A full-stack infrastructure resilience platform that analyzes system graphs, predicts node failure probabilities, detects structural bottlenecks, runs multi-objective recovery optimization, simulates disruption scenarios with Monte Carlo methods, and benchmarks recovery strategies against each other. It includes a React dashboard, a FastAPI backend, and SQLAlchemy persistence with SQLite for local development or MySQL for containerized use.

> **Notice:** Analysis outputs are informational. The system does not execute infrastructure changes. Risk scores and predictions are prototype heuristics and should not be treated as calibrated operational probabilities.

---

## Features

### Core analysis
- Submit a directed system graph (nodes with capacity, demand, and recovery priority; edges with capacity and cost).
- Get per-node risk scores, critical node identification, and a budget-constrained recovery plan.
- Edit nodes **and edges** interactively in the Topology view — add, remove, and reconfigure the full graph structure.
- Browse and reopen saved analyses in History.

### Module 1 — Network Failure Prediction
- A Random Forest and Gradient Boosting ensemble trained on 2 000 synthetic historical node observations.
- Six input features: utilization, betweenness centrality, recovery priority, historical failure rate, normalized response time, and normalized error rate.
- Returns per-node failure probability, a binary predicted-failure flag, and model evaluation metrics (accuracy, precision, recall, F1, ROC-AUC, feature importances).

### Module 2 — Critical Infrastructure Analysis
- Four centrality measures per node: betweenness, closeness, eigenvector, and degree.
- Structural bottleneck detection: articulation points, bridge edges, minimum-cut edges.
- Cascading failure simulation — iterative propagation from any set of initial failed nodes, with configurable propagation threshold.
- Network resilience metrics: weak/strong connectivity, graph density, average shortest path, average redundancy.

### Module 3 — Multi-Objective Recovery Optimization
- Integer linear program that simultaneously minimizes cost and recovery time while maximizing risk reduction.
- Delivers four named plans: balanced, cost-optimal, time-optimal, and risk-optimal.
- Pareto sweep across weight combinations to expose the full cost–time–risk trade-off surface.

### Module 4 — What-if Simulation (Monte Carlo)
- Three disruption types: random disruption, targeted attack (top-k highest-risk nodes), and cascading failure.
- Four recovery strategies per simulation: optimized (ILP), highest-risk-first, lowest-cost-first, random.
- Statistical output per run: mean, std, P5, P50, P95, and worst-case unavailability; demand at risk; recovery rate; 50-trial sparkline.
- Full 12-scenario comparison matrix (3 disruption types × 4 strategies) in one request.

### Module 5 — Performance Evaluation
- Side-by-side comparison of four strategies: random, highest-risk-first, lowest-cost-first, and ILP-optimized.
- Metrics: risk reduction, total cost, budget utilization, efficiency (risk reduction per unit cost), and recovery time.
- Ranks each strategy and quantifies the absolute and percentage improvement the optimized plan delivers over the best baseline.

---

## Technology

| Layer | Stack |
| --- | --- |
| Frontend | React 19, Vite 6 |
| Backend | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2 |
| Database | SQLite (dev) · MySQL 8.4 (Docker) |
| Graph analysis | NetworkX (centrality, connectivity, flow) |
| Machine learning | scikit-learn (Random Forest, Gradient Boosting, Logistic Regression) |
| Optimization | PuLP + CBC solver |
| Numerical | NumPy |
| Migrations | Alembic |
| Tests | pytest, FastAPI TestClient |

---

## Requirements

**Local development:**
- Python 3.12 (the Docker image also uses 3.12)
- Node.js 20 or newer and npm

**Docker deployment:**
- Docker Desktop or Docker Engine with the Compose plugin

---

## Run locally

Run the backend and frontend in separate terminals from the repository root.

### 1. Backend

**Windows PowerShell:**

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

If PowerShell blocks script activation, bypass it by calling the interpreter directly:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**macOS / Linux:**

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Without a `DATABASE_URL` environment variable, the backend uses SQLite at `backend/recovery.db`. SQLAlchemy creates all tables on startup if they do not exist.

### 2. Frontend

In a second terminal:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the app at <http://localhost:5173>. Vite proxies `/api` and `/health` to the backend at `http://localhost:8000`.

---

## Run with Docker Compose

```bash
docker compose up --build
```

| Service | URL |
| --- | --- |
| Frontend | <http://localhost:5173> |
| Backend API | <http://localhost:8000> |
| API docs (Swagger) | <http://localhost:8000/docs> |
| MySQL | `localhost:3306` |

The backend service waits for MySQL to pass its health check before starting, so cold-start race conditions are avoided. The passwords in `docker-compose.yml` are development defaults — replace them and use a secrets mechanism before deploying outside a local environment.

Stop with `Ctrl+C`, or run detached with `docker compose up --build -d` and stop later with `docker compose down`.

---

## Database configuration

The backend reads `DATABASE_URL` from the environment and falls back to SQLite when unset.

```text
mysql+pymysql://<user>:<password>@<host>:3306/<database>
```

The Compose backend connects to `mysql+pymysql://recovery:recovery@mysql:3306/recovery`. Use `mysql` as the hostname only within the Compose network; use `127.0.0.1` when connecting from your host machine.

### Schema — `analysis_runs`

| Column | Type | Description |
| --- | --- | --- |
| `id` | Integer primary key | Auto-incrementing run ID |
| `name` | String (128) | Run label |
| `status` | String (32) | Currently always `completed` |
| `score` | Float | Average risk score across all nodes |
| `result` | JSON | Full analysis response blob |

Schema changes are managed with Alembic. To apply migrations:

```bash
cd backend
python -m alembic upgrade head
```

To generate a migration after changing `models.py`:

```bash
python -m alembic revision --autogenerate -m "describe the change"
```

---

## How the analysis pipeline works

For every submitted node the API computes `utilization = demand / capacity` (defaults to `1.0` when capacity is zero). It builds a `networkx.DiGraph` from the edges and calculates betweenness centrality using edge `cost` as weight.

**Risk scoring:**
1. Each node gets a binary label: `1` if `utilization > 0.85` or `centrality > 0.1`, otherwise `0`.
2. When both label classes are present, a `LogisticRegression` model is fitted on the request's nodes and `predict_proba` provides the risk scores.
3. When all nodes share the same label, a heuristic fallback scores them as `min(1.0, 0.45 × utilization + 0.35 × centrality)`.
4. Nodes with a score ≥ 0.5 are marked critical; those above 0.7 get the action "Restore capacity and reroute traffic".

**Recovery plan:**
A PuLP integer linear program selects nodes to maximize `risk × 70 + priority × 30` subject to total cost ≤ budget, where each node's cost is `max(1, demand)`.

Each successful analysis is persisted as an `AnalysisRun` row and returned with its `run_id`.

---

## Failure prediction model

The ensemble (`prediction.py`) is trained once at process startup on 2 000 synthetic observations generated from realistic feature distributions:

| Feature | Description |
| --- | --- |
| `utilization` | `demand / capacity`, clipped at 1.5 |
| `betweenness_centrality` | Betweenness from the submitted graph |
| `recovery_priority` | Node priority (0–1) |
| `historical_failure_rate` | Past failure frequency (imputed at 0.12 when absent) |
| `avg_response_time_norm` | Normalized latency signal (imputed at 0.35) |
| `error_rate_norm` | Normalized error rate (imputed at 0.08) |

The ensemble blends Random Forest and Gradient Boosting probabilities. Model evaluation metrics (accuracy, precision, recall, F1, ROC-AUC) are available at `GET /api/prediction/model`.

---

## API reference

The interactive Swagger UI is at <http://localhost:8000/docs> when the backend is running.

### Core

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `POST` | `/api/analyze` | Full analysis pipeline — build graph, score risk, plan recovery, persist run |
| `POST` | `/api/analyze/save` | Same as above with a caller-provided run name |
| `GET` | `/api/runs?limit=20` | List recent runs (limit clamped to 1–100) |
| `GET` | `/api/runs/{run_id}` | Retrieve a saved run with its full result |

### Module 1 — Failure Prediction

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/prediction/model` | Ensemble model metrics and feature importances |
| `POST` | `/api/prediction/predict` | Per-node failure probability and predicted-failure flag |

### Module 2 — Infrastructure Analysis

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/infrastructure/analyze` | Centrality, bottlenecks, resilience, and cascade from top-risk node |
| `POST` | `/api/infrastructure/cascade` | Custom cascade from caller-specified initial nodes |

Query parameters for `/api/infrastructure/cascade`:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `initial_nodes` | list[str] | (top-risk node) | Node IDs to seed the cascade |
| `propagation_threshold` | float | `0.6` | Minimum risk score for a node to propagate failure |

### Module 3 — Multi-Objective Optimization

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/optimization/multi-objective` | Four named plans + Pareto sweep |

Query parameter: `pareto_steps` (int, default `9`, range 3–20).

### Module 4 — Simulation

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/simulation/montecarlo` | Monte Carlo simulation for one disruption/strategy pair |
| `POST` | `/api/simulation/scenarios` | Full 12-scenario comparison matrix |

Request body fields (in addition to `graph` and `budget`):

| Field | Type | Default | Options |
| --- | --- | --- | --- |
| `n_trials` | int | `500` | 50–2000 |
| `disruption_type` | str | `random_disruption` | `random_disruption`, `targeted_attack`, `cascading` |
| `recovery_strategy` | str | `optimized` | `optimized`, `highest_risk_first`, `lowest_cost_first`, `random` |

### Module 5 — Performance Evaluation

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/evaluation/compare` | Compare all four strategies with rankings and improvement metrics |

### Request body reference

All analysis and module endpoints accept a request body with these fields:

```json
{
  "budget": 120,
  "graph": {
    "nodes": [
      {
        "id": "gateway",
        "capacity": 100,
        "demand": 95,
        "recovery_priority": 0.9,
        "recovery_time": 0,
        "resource_units": 1.0,
        "historical_failure_rate": 0.12,
        "avg_response_time_norm": 0.35,
        "error_rate_norm": 0.08
      }
    ],
    "edges": [
      {
        "source": "gateway",
        "target": "auth",
        "capacity": 80,
        "cost": 1
      }
    ]
  }
}
```

**Node fields:**

| Field | Required | Default | Constraints |
| --- | --- | --- | --- |
| `id` | Yes | — | Unique string |
| `capacity` | Yes | — | ≥ 0 |
| `demand` | Yes | — | ≥ 0 |
| `recovery_priority` | No | `0.5` | 0–1 |
| `recovery_time` | No | `max(1, demand × 0.5)` | ≥ 0 |
| `resource_units` | No | `1.0` | ≥ 0 |
| `historical_failure_rate` | No | `0.12` | 0–1 |
| `avg_response_time_norm` | No | `0.35` | 0–1 |
| `error_rate_norm` | No | `0.08` | 0–1 |

Duplicate node IDs or edges referencing unknown nodes return HTTP `422`.

---

## Run tests

From the `backend` directory with dependencies installed:

```bash
python -m pytest
```

Or with verbose output:

```bash
python -m pytest -v
```

**15 tests** across two files:

| File | Coverage |
| --- | --- |
| `tests/test_api.py` | Health check, graph analysis, duplicate node ID rejection, unknown edge node rejection |
| `tests/test_modules.py` | Failure prediction (model info + per-node prediction), infrastructure analysis (centrality, cascade, custom cascade, unknown-node validation), multi-objective optimization, Monte Carlo simulation (random, targeted, cascading), scenario comparison, strategy evaluation |

---

## Project layout

```text
.
├── backend/
│   ├── app/
│   │   ├── database.py        # Engine, session factory, get_db dependency
│   │   ├── evaluation.py      # Module 5: strategy comparison
│   │   ├── infrastructure.py  # Module 2: centrality, bottlenecks, cascades, resilience
│   │   ├── main.py            # FastAPI app, all routes, shared helpers
│   │   ├── models.py          # SQLAlchemy AnalysisRun model
│   │   ├── optimization.py    # Module 3: multi-objective ILP
│   │   ├── prediction.py      # Module 1: failure prediction ensemble
│   │   └── simulation.py      # Module 4: Monte Carlo simulation
│   ├── migrations/
│   │   ├── env.py             # Alembic environment (reads DATABASE_URL)
│   │   └── versions/          # Migration scripts
│   ├── tests/
│   │   ├── test_api.py        # Core API tests
│   │   └── test_modules.py    # Five-module tests
│   ├── alembic.ini
│   ├── Dockerfile
│   ├── pytest.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── main.jsx           # React app — all eight views
│   │   └── styles.css         # Custom design system
│   ├── Dockerfile
│   ├── index.html
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.js
├── docker-compose.yml
└── README.md
```

---

## Troubleshooting

- **Frontend loads but API calls fail.** Confirm the backend is running at `http://localhost:8000` and check `http://localhost:8000/health`.
- **Backend crashes immediately on Docker cold start.** This was a known gap — the Compose file now includes a MySQL health check with a 30-second start period. If MySQL is slow on your machine, increase `start_period` in `docker-compose.yml`.
- **Database connection error (local).** Check that your `DATABASE_URL` matches the MySQL server's host, port, database name, and credentials. Use `127.0.0.1` from your host machine, not `mysql`.
- **Port already in use.** Stop the other process using port `5173`, `8000`, or `3306`, or change the port mapping in `docker-compose.yml`.
- **Alembic `target_metadata` warning.** Run `python -m alembic upgrade head` from the `backend` directory to apply the initial migration before starting the server for the first time against a fresh database.
- **`npm ci` fails.** Ensure you are running Node.js 20 or newer and that `frontend/package-lock.json` is present and up to date. Run `npm install` once to regenerate the lockfile if necessary.
