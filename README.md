# Autonomous Recovery and Optimization System

A full-stack infrastructure resilience platform that accepts a directed system graph, scores per-node failure risk, detects structural bottlenecks, runs multi-objective recovery planning, simulates disruption and recovery scenarios with Monte Carlo methods, and benchmarks four recovery strategies against each other — with measurable proof that the optimized strategy outperforms every baseline.

The system is composed of a React 19 dashboard, a FastAPI backend, and SQLAlchemy persistence backed by SQLite for local development or MySQL 8.4 for containerized deployment.

> **Notice:** All outputs are informational. The system does not execute infrastructure changes. Risk scores and predictions are prototype heuristics and should not be treated as calibrated operational probabilities.

---

## Table of contents

1. [Architecture](#architecture)
2. [Features](#features)
3. [Technology stack](#technology-stack)
4. [Requirements](#requirements)
5. [Run locally](#run-locally)
6. [Run with Docker Compose](#run-with-docker-compose)
7. [Database configuration](#database-configuration)
8. [Database migrations](#database-migrations)
9. [How the core analysis works](#how-the-core-analysis-works)
10. [Module 1 — Network failure prediction](#module-1--network-failure-prediction)
11. [Module 2 — Critical infrastructure analysis](#module-2--critical-infrastructure-analysis)
12. [Module 3 — Multi-objective recovery optimization](#module-3--multi-objective-recovery-optimization)
13. [Module 4 — What-if simulation](#module-4--what-if-simulation)
14. [Module 5 — Performance evaluation](#module-5--performance-evaluation)
15. [API reference](#api-reference)
16. [Datasets](#datasets)
17. [Run tests](#run-tests)
18. [Project layout](#project-layout)
19. [Troubleshooting](#troubleshooting)

---

## Architecture

```
Browser
  └── React 19 (Vite 6, port 5173)
        └── /api/* proxied to →
              FastAPI backend (uvicorn, port 8000)
                ├── SQLite (local dev)  ──┐
                └── MySQL 8.4 (Docker) ──┴── analysis_runs table
```

Three Docker Compose services run in production:

| Service | Image | Port |
|---|---|---|
| `frontend` | nginx:1.27-alpine (multi-stage build) | 5173 → 80 |
| `backend` | python:3.12-slim | 8000 |
| `mysql` | mysql:8.4 | 3306 |

The backend depends on MySQL passing a health check before it starts, eliminating cold-start race conditions.

---

## Features

### Core dashboard
- Submit a directed system graph (nodes with capacity, demand, priority; edges with capacity and cost).
- Get per-node risk scores, critical node identification, and a budget-constrained recovery plan.
- Edit nodes **and edges** interactively in the Topology view — add, remove, and reconfigure the full graph structure including edge source, target, capacity, and cost.
- Browse and reopen every saved analysis in the History view.
- Full interactive API documentation at `/docs` (FastAPI Swagger UI).

### Module 1 — Network failure prediction
- Random Forest + Gradient Boosting ensemble trained on 2 000 synthetic historical node observations.
- Six features: utilization, betweenness centrality, recovery priority, historical failure rate, normalized response time, normalized error rate.
- Returns per-node failure probability, a binary predicted-failure flag, model accuracy/precision/recall/F1/ROC-AUC, and feature importances.

### Module 2 — Critical infrastructure analysis
- Four centrality measures per node: betweenness, closeness, eigenvector, and degree (in/out/total).
- Structural bottleneck detection: articulation points, bridge edges, minimum-cut edges and cut value.
- Cascading failure simulation — iterative propagation from any set of initial failed nodes with configurable propagation threshold.
- Network resilience summary: weak/strong connectivity, graph density, average shortest path, average redundancy.

### Module 3 — Multi-objective recovery optimization
- Integer linear program that minimizes cost and recovery time while maximizing risk reduction simultaneously.
- Returns four named plans: balanced, cost-optimal, time-optimal, and risk-optimal.
- Pareto sweep across weight combinations to expose the full cost–time–risk trade-off surface.
- Resource constraint: total resource units ≤ 1.5 × number of nodes (models limited recovery crew availability).

### Module 4 — What-if simulation (Monte Carlo)
- Three disruption types: random disruption, targeted attack (top-k highest-risk nodes), cascading failure.
- Four recovery strategies: optimized (ILP), highest-risk-first, lowest-cost-first, random.
- Statistical output: mean, std, P5, P50, P95, and worst-case unavailability; demand at risk; recovery rate; 50-trial sparkline.
- Full 12-scenario comparison matrix (3 disruption types × 4 strategies) in one request.

### Module 5 — Performance evaluation
- Side-by-side comparison of all four strategies on risk reduction, total cost, budget utilization, efficiency (risk per unit cost), and recovery time.
- Ranks each strategy and quantifies the absolute and percentage improvement the optimized plan delivers over the best baseline — the measurable proof that optimization beats greedy approaches.

---

## Technology stack

| Layer | Library / Tool | Version |
|---|---|---|
| Frontend framework | React | 19.1.0 |
| Frontend build | Vite | 6.3.5 |
| Frontend server (prod) | nginx | 1.27-alpine |
| Backend framework | FastAPI | 0.115.12 |
| Backend server | uvicorn | 0.34.2 |
| Data validation | Pydantic | 2.11.4 |
| ORM | SQLAlchemy | 2.0.40 |
| Migrations | Alembic | 1.14.0 |
| MySQL driver | PyMySQL | 1.1.1 |
| Graph algorithms | NetworkX | 3.4.2 |
| Machine learning | scikit-learn | 1.6.1 |
| Optimization solver | PuLP (CBC) | 3.1.1 |
| Numerical | NumPy | 2.2.5 |
| HTTP client (tests) | httpx | 0.28.1 |
| Test runner | pytest | 8.3.5 |

---

## Requirements

**Local development**
- Python 3.12 (the Docker image also targets 3.12)
- Node.js 20 or newer and npm

**Docker deployment**
- Docker Desktop or Docker Engine with the Compose plugin

---

## Run locally

Run the backend and frontend in two separate terminals from the repository root.

### Backend

**Windows PowerShell:**

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

If PowerShell blocks script activation, call the interpreter directly:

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

Without a `DATABASE_URL` environment variable the backend defaults to SQLite at `backend/recovery.db`. All tables are created automatically on first startup.

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

Open the app at <http://localhost:5173>. Vite proxies `/api` and `/health` to `http://localhost:8000` during development.

---

## Run with Docker Compose

```bash
docker compose up --build
```

| URL | Service |
|---|---|
| <http://localhost:5173> | React dashboard |
| <http://localhost:8000> | Backend API |
| <http://localhost:8000/docs> | Swagger UI (interactive API docs) |
| `localhost:3306` | MySQL |

The backend waits for MySQL to pass its health check (up to 10 retries × 10 s, with a 30 s start period) before accepting connections. No manual retry logic needed.

Run detached:

```bash
docker compose up --build -d
docker compose logs -f   # stream logs
docker compose down      # stop and remove containers
```

> The passwords in `docker-compose.yml` (`recovery` / `root`) are development defaults. Replace them with secrets before deploying to any non-local environment.

---

## Database configuration

The backend reads `DATABASE_URL` from the environment and falls back to SQLite when unset.

**SQLite (default — no config needed):**
```text
sqlite:///./recovery.db
```

**MySQL:**
```text
mysql+pymysql://<user>:<password>@<host>:3306/<database>
```

The Compose backend uses `mysql+pymysql://recovery:recovery@mysql:3306/recovery`. Use the hostname `mysql` only from within the Compose network; use `127.0.0.1` when connecting from your host machine.

### Schema — `analysis_runs`

| Column | Type | Description |
|---|---|---|
| `id` | Integer, primary key | Auto-incrementing run ID |
| `name` | String (128) | Label assigned to the run |
| `status` | String (32) | Currently always `completed` |
| `score` | Float | Average risk score across all nodes |
| `result` | JSON | Full analysis response blob |

---

## Database migrations

Alembic manages schema changes. The `migrations/env.py` reads `DATABASE_URL` from the environment, so the same commands work for both SQLite and MySQL.

**Apply all pending migrations (run this on a fresh database):**

```bash
cd backend
python -m alembic upgrade head
```

**Generate a new migration after editing `models.py`:**

```bash
python -m alembic revision --autogenerate -m "describe the change"
python -m alembic upgrade head
```

**Roll back one migration:**

```bash
python -m alembic downgrade -1
```

SQLAlchemy's `create_all` runs at startup as a safety net for the SQLite development case. For production MySQL, always use `alembic upgrade head` before starting the backend.

---

## How the core analysis works

Every `POST /api/analyze` request runs this pipeline:

1. **Validate** — reject duplicate node IDs and edges referencing unknown nodes (HTTP 422).
2. **Build graph** — construct a `networkx.DiGraph` with node attributes (capacity, demand, priority) and edge attributes (capacity, cost).
3. **Betweenness centrality** — computed with edge `cost` as weight.
4. **Feature extraction** — per node: `utilization = demand / capacity` (defaults to `1.0` when capacity is zero), centrality, and recovery priority.
5. **Risk labels** — binary rule: `1` if `utilization > 0.85` or `centrality > 0.1`, else `0`.
6. **Risk scoring**:
   - Both label classes present → fit `LogisticRegression` on the request's nodes, use `predict_proba` for scores.
   - Single label class → fallback: `min(1.0, 0.45 × utilization + 0.35 × centrality)`.
7. **Critical nodes** — any node with risk ≥ 0.5, sorted descending. Action: "Restore capacity and reroute traffic" if risk > 0.7, else "Monitor and reinforce".
8. **Recovery plan** — PuLP ILP maximises `Σ selected[n] × (risk[n] × 70 + priority[n] × 30)` subject to total cost ≤ budget, where `cost[n] = max(1, demand[n])`.
9. **Persist** — saves the full result JSON as an `AnalysisRun` row and returns it with `run_id`.

---

## Module 1 — Network failure prediction

**File:** `backend/app/prediction.py`

The ensemble is trained once at process startup on 2 000 synthetic node observations generated from realistic beta/exponential distributions. It is not retrained per request — the model is a genuine pre-trained artifact.

### Input features

| Feature | Source | Imputed default |
|---|---|---|
| `utilization` | `demand / capacity`, clipped at 1.5 | — |
| `betweenness_centrality` | Computed from submitted graph | — |
| `recovery_priority` | Node attribute | — |
| `historical_failure_rate` | Optional node field | 0.12 |
| `avg_response_time_norm` | Optional node field | 0.35 |
| `error_rate_norm` | Optional node field | 0.08 |

### Model

A `Pipeline(StandardScaler → RandomForestClassifier(n_estimators=120))` and a `Pipeline(StandardScaler → GradientBoostingClassifier(n_estimators=100, lr=0.1))` are trained on an 80/20 stratified split. Final predictions blend the two probability outputs with equal weight.

### Endpoints

| Method | Path |
|---|---|
| `GET` | `/api/prediction/model` |
| `POST` | `/api/prediction/predict` |

---

## Module 2 — Critical infrastructure analysis

**File:** `backend/app/infrastructure.py`

### Centrality metrics (per node)

| Metric | Description |
|---|---|
| Betweenness | Fraction of shortest paths passing through the node (cost-weighted) |
| Closeness | Inverse average distance to all other nodes (undirected projection) |
| Eigenvector | Influence score based on neighbour importance |
| Degree in / out / total | Raw edge counts |

### Bottleneck detection

- **Articulation points** — nodes whose removal disconnects the graph.
- **Bridge edges** — edges whose removal disconnects the graph.
- **Min-cut edges** — the smallest edge set separating source from sink (capacity-based max-flow).

### Cascading failure simulation

Starting from a seed set of failed nodes, each round propagates failure to any healthy node that:
- has at least one failed upstream predecessor, **and**
- has a risk score ≥ `propagation_threshold` (default 0.6).

Propagation stops when no new nodes fail or `max_rounds` (10) is reached.

### Endpoints

| Method | Path |
|---|---|
| `POST` | `/api/infrastructure/analyze` |
| `POST` | `/api/infrastructure/cascade` |

---

## Module 3 — Multi-objective recovery optimization

**File:** `backend/app/optimization.py`

### Objectives

| Objective | Direction |
|---|---|
| Total recovery cost | Minimise |
| Total recovery time (critical path = max) | Minimise |
| Total risk reduction (risk × priority × 100) | Maximise |

All three objectives are normalised and combined into a single weighted-sum ILP. The Pareto sweep varies `w_cost` from 0 → 1 in `pareto_steps` increments, distributing the remainder equally between time and risk weights.

### Named plans returned

| Plan | Weights |
|---|---|
| `balanced` | cost 0.33, time 0.33, risk 0.34 |
| `cost_optimal` | cost 1.0, time 0.0, risk 0.0 |
| `time_optimal` | cost 0.0, time 1.0, risk 0.0 |
| `risk_optimal` | cost 0.0, time 0.0, risk 1.0 |

### Endpoint

| Method | Path |
|---|---|
| `POST` | `/api/optimization/multi-objective` |

---

## Module 4 — What-if simulation

**File:** `backend/app/simulation.py`

### Disruption types

| Type | Behaviour |
|---|---|
| `random_disruption` | Each node fails independently with probability = its risk score |
| `targeted_attack` | Top-k highest-risk nodes fail deterministically |
| `cascading` | Seed the highest-risk node, propagate via graph topology |

### Recovery strategies

| Strategy | Ordering |
|---|---|
| `optimized` | risk × priority descending (mirrors ILP objective) |
| `highest_risk_first` | risk score descending |
| `lowest_cost_first` | cost ascending |
| `random` | random shuffle |

Each trial selects nodes greedily in order until the budget is exhausted.

### Output statistics

- Unavailability: mean, std, P5, P50, P95, max
- Demand at risk: mean, P50, P95
- Nodes failed: mean, P50, max
- Recovery rate: mean nodes recovered / mean nodes failed
- Trial sparkline: first 50 trials (unavailability, failed, recovered per trial)

### Endpoints

| Method | Path |
|---|---|
| `POST` | `/api/simulation/montecarlo` |
| `POST` | `/api/simulation/scenarios` |

---

## Module 5 — Performance evaluation

**File:** `backend/app/evaluation.py`

Runs all four strategies against the same graph and budget, then computes comparative metrics and rankings.

### Metrics per strategy

| Metric | Description |
|---|---|
| `nodes_recovered` | Number of nodes selected |
| `total_cost` | Sum of recovery costs |
| `budget_utilization` | `total_cost / budget` |
| `risk_reduction` | `Σ risk × priority × 100` for selected nodes |
| `efficiency` | `risk_reduction / total_cost` |
| `total_time` | Critical path (max recovery time among selected nodes) |
| `rank_risk_reduction` | 1 = best risk reduction across all four strategies |
| `rank_efficiency` | 1 = best efficiency across all four strategies |

### Improvement metrics

```
risk_reduction_vs_best_baseline  = optimized.risk_reduction − max(baseline.risk_reduction)
risk_reduction_pct_improvement   = improvement / max(baseline.risk_reduction) × 100
efficiency_vs_best_baseline      = optimized.efficiency − max(baseline.efficiency)
```

### Endpoint

| Method | Path |
|---|---|
| `POST` | `/api/evaluation/compare` |

---

## API reference

The interactive Swagger UI is at <http://localhost:8000/docs> when the backend is running. All endpoints listed below are verified working (HTTP 200 on the sample graph).

### Core endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status":"healthy","service":"recovery-optimization"}` |
| `POST` | `/api/analyze` | Full analysis pipeline — build graph, score risk, plan recovery, persist and return run |
| `POST` | `/api/analyze/save` | Same as analyze, with a caller-provided run name in the body |
| `GET` | `/api/runs?limit=20` | List recent runs (limit clamped to 1–100), ordered by newest first |
| `GET` | `/api/runs/{run_id}` | Full run record including the stored result blob |

### Module endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/prediction/model` | Ensemble model metrics and feature importances |
| `POST` | `/api/prediction/predict` | Per-node failure probability and predicted-failure flag |
| `POST` | `/api/infrastructure/analyze` | Centrality, bottlenecks, resilience, cascade from top-risk node |
| `POST` | `/api/infrastructure/cascade` | Custom cascading failure from caller-specified seed nodes |
| `POST` | `/api/optimization/multi-objective` | Four named plans + Pareto sweep |
| `POST` | `/api/simulation/montecarlo` | Monte Carlo simulation for one disruption/strategy combination |
| `POST` | `/api/simulation/scenarios` | Full 12-scenario comparison matrix (3 disruptions × 4 strategies) |
| `POST` | `/api/evaluation/compare` | Side-by-side strategy comparison with rankings and improvement proof |

### Query parameters

**`/api/infrastructure/cascade`**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `initial_nodes` | `list[str]` | top-risk node | Node IDs to seed the cascade |
| `propagation_threshold` | `float` | `0.6` | Minimum risk score for downstream propagation |

**`/api/optimization/multi-objective`**

| Parameter | Type | Default | Range |
|---|---|---|---|
| `pareto_steps` | `int` | `9` | 3–20 |

### Request body

All `POST` endpoints that accept a graph use this structure:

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

**Node fields**

| Field | Required | Default | Constraints |
|---|---|---|---|
| `id` | Yes | — | Unique string |
| `capacity` | Yes | — | ≥ 0 |
| `demand` | Yes | — | ≥ 0 |
| `recovery_priority` | No | `0.5` | 0–1 |
| `recovery_time` | No | `max(1, demand × 0.5)` | ≥ 0 |
| `resource_units` | No | `1.0` | ≥ 0 |
| `historical_failure_rate` | No | `0.12` | 0–1 |
| `avg_response_time_norm` | No | `0.35` | 0–1 |
| `error_rate_norm` | No | `0.08` | 0–1 |

**Edge fields**

| Field | Required | Default | Constraints |
|---|---|---|---|
| `source` | Yes | — | Must reference an existing node ID |
| `target` | Yes | — | Must reference an existing node ID |
| `capacity` | Yes | — | ≥ 0 |
| `cost` | No | `1` | ≥ 0 |

Duplicate node IDs or edges referencing unknown nodes return HTTP `422`.

**Simulation-only fields** (for `/api/simulation/montecarlo` and `/api/simulation/scenarios`)

| Field | Type | Default | Constraints |
|---|---|---|---|
| `n_trials` | `int` | `500` | 50–2000 |
| `disruption_type` | `str` | `random_disruption` | `random_disruption`, `targeted_attack`, `cascading` |
| `recovery_strategy` | `str` | `optimized` | `optimized`, `highest_risk_first`, `lowest_cost_first`, `random` |

---

## Datasets

Real-world reference datasets are stored in `datasets/` via **Git LFS**. They are not read by any application code — the system generates synthetic training data at runtime. These datasets are available for future model training on real historical failure data.

| Folder | Dataset | Size |
|---|---|---|
| `datasets/Grid2Op/` | `grid2op-datasets-master.zip` | 7 MB |
| `datasets/Grid2Op/` | `l2rpn_case14_sandbox.tar.bz2` | 280 MB |
| `datasets/NetworkRepository/` | `karate.zip` (Zachary's karate club graph) | 1 KB |
| `datasets/RTS-GMLC/` | `RTS-GMLC-master.zip` (IEEE reliability test system) | 80 MB |
| `datasets/SNAP/` | `email-Eu-core.txt.gz` | 78 KB |
| `datasets/SNAP/` | `email-Eu-core-department-labels.txt.gz` | 3 KB |
| `datasets/SNAP/` | `facebook.tar.gz` | 715 KB |

**Git LFS is required to download these files.** After cloning:

```bash
git lfs pull
```

If you only want the code without the large binaries:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone <repo-url>
```

The `.gitattributes` file tracks `*.zip`, `*.tar.bz2`, `*.tar.gz`, and `*.gz` through LFS automatically.

---

## Run tests

From the `backend` directory with the virtual environment activated:

```bash
python -m pytest
```

Verbose output:

```bash
python -m pytest -v
```

**15 tests, 2 files, all passing.**

| File | Tests | Coverage |
|---|---|---|
| `tests/test_api.py` | 4 | Health check; graph analysis (3-node, 2-edge graph); duplicate node ID rejection (422); unknown edge node rejection (422) |
| `tests/test_modules.py` | 11 | Prediction model info; per-node prediction; infrastructure analysis (centrality, bottlenecks, resilience, cascade); custom cascade with unknown-node validation; multi-objective optimization (4 plans + Pareto); Monte Carlo random/targeted/cascading; 12-scenario comparison; strategy evaluation (4 strategies, rankings, improvement) |

---

## Project layout

```text
.
├── .gitattributes                     # Git LFS tracking rules (*.zip, *.tar.*, *.gz)
├── .gitignore
├── docker-compose.yml                 # MySQL + backend + frontend services
├── README.md
│
├── datasets/                          # Reference datasets (Git LFS — not used by app code)
│   ├── Grid2Op/
│   │   ├── grid2op-datasets-master.zip
│   │   └── l2rpn_case14_sandbox.tar.bz2
│   ├── NetworkRepository/
│   │   └── karate.zip
│   ├── RTS-GMLC/
│   │   └── RTS-GMLC-master.zip
│   └── SNAP/
│       ├── email-Eu-core.txt.gz
│       ├── email-Eu-core-department-labels.txt.gz
│       └── facebook.tar.gz
│
├── backend/
│   ├── Dockerfile                     # python:3.12-slim, uvicorn on port 8000
│   ├── alembic.ini                    # Alembic configuration
│   ├── pytest.ini                     # pythonpath = . for test discovery
│   ├── requirements.txt               # Pinned Python dependencies
│   ├── recovery.db                    # SQLite database (local dev, gitignored)
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── database.py                # Engine, SessionLocal, get_db dependency
│   │   ├── models.py                  # AnalysisRun SQLAlchemy model
│   │   ├── main.py                    # FastAPI app — all 13 routes, shared helpers
│   │   ├── prediction.py              # Module 1: failure prediction ensemble
│   │   ├── infrastructure.py          # Module 2: centrality, bottlenecks, cascades
│   │   ├── optimization.py            # Module 3: multi-objective ILP
│   │   ├── simulation.py              # Module 4: Monte Carlo simulation
│   │   └── evaluation.py             # Module 5: strategy comparison
│   │
│   ├── migrations/
│   │   ├── env.py                     # Alembic env — reads DATABASE_URL
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 7998e690f8f8_initial_schema.py
│   │
│   └── tests/
│       ├── test_api.py                # 4 core API tests
│       └── test_modules.py            # 11 module tests
│
└── frontend/
    ├── Dockerfile                     # node:20-alpine build → nginx:1.27-alpine serve
    ├── index.html
    ├── nginx.conf                     # SPA fallback + /api proxy to backend:8000
    ├── package.json                   # React 19, Vite 6, no component libraries
    ├── vite.config.js                 # Dev proxy: /api → localhost:8000
    └── src/
        ├── main.jsx                   # Single App component — 8 views, all state
        └── styles.css                 # Custom design system, no CSS framework
```

---

## Troubleshooting

**Frontend loads but API calls return errors.**
Confirm the backend is running: `curl http://localhost:8000/health` should return `{"status":"healthy"}`. Check there is no other process on port 8000: `netstat -ano | findstr ":8000"` (Windows) or `lsof -i :8000` (macOS/Linux).

**Port already in use.**
Stop the conflicting process or change the port mapping in `docker-compose.yml` and the Vite proxy in `vite.config.js`.

**Backend crashes immediately on Docker cold start.**
The Compose file includes a MySQL health check with 10 retries and a 30-second start period. If MySQL is slow on your hardware, increase `start_period` or `retries` in `docker-compose.yml`.

**Database connection error (local MySQL).**
Check that `DATABASE_URL` matches the MySQL server's host, port, database, and credentials. Use `127.0.0.1` from your host machine, not `mysql` (that hostname only resolves inside the Compose network).

**`alembic upgrade head` fails.**
Make sure `DATABASE_URL` is set in the environment before running Alembic. For SQLite it defaults automatically; for MySQL it must be set explicitly.

**`npm ci` fails.**
Ensure Node.js ≥ 20 is installed and that `frontend/package-lock.json` is present. If the lockfile is missing or corrupt, run `npm install` once to regenerate it, then commit it.

**Git LFS files show as pointers instead of real files after cloning.**
Run `git lfs pull` to download the actual binary content. Requires Git LFS to be installed (`git lfs install` once per machine).

**Old backend version still running after code changes.**
If you see 404 on new endpoints, a previous uvicorn process may still be running. Find and kill it: `netstat -ano | findstr ":8000"` then `Stop-Process -Id <PID> -Force` (Windows), or `kill $(lsof -t -i:8000)` (macOS/Linux). Then restart uvicorn.
