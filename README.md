# Autonomous Recovery and Optimization System

A full-stack infrastructure resilience platform built on real power-system data. It ingests the **RTS-GMLC 73-bus IEEE reliability test system** and the **Grid2Op IEEE case-14 sandbox**, trains a scenario-based risk scoring ensemble on real generator outage statistics (FOR, MTTR, MTTF), identifies structural bottlenecks through graph analysis on an undirected multigraph, plans budget-constrained recovery with a multi-objective integer linear programme, runs Monte Carlo disruption simulations, and produces statistically validated comparisons between recovery strategies — with paired t-tests and 95% confidence intervals as measurable evidence.

> **Notice:** All outputs are informational. The system does not execute infrastructure changes.
> **Model framing:** Module 1 is a *scenario-trained risk scoring* model. Training labels are Bernoulli draws derived from RTS-GMLC forced-outage rates, not observed historical outage events. Output scores are relative risk proxies, not calibrated real-world failure probabilities.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Features](#features)
3. [Technology Stack](#technology-stack)
4. [Requirements](#requirements)
5. [Run Locally](#run-locally)
6. [Run with Docker Compose](#run-with-docker-compose)
7. [Database Configuration](#database-configuration)
8. [Database Migrations](#database-migrations)
9. [Datasets](#datasets)
10. [Core Analysis Pipeline](#core-analysis-pipeline)
11. [Module 1 — Network Failure Prediction](#module-1--network-failure-prediction)
12. [Module 2 — Critical Infrastructure Analysis](#module-2--critical-infrastructure-analysis)
13. [Module 3 — Multi-Objective Recovery Optimization](#module-3--multi-objective-recovery-optimization)
14. [Module 4 — What-if Simulation](#module-4--what-if-simulation)
15. [Module 5 — Performance Evaluation](#module-5--performance-evaluation)
16. [API Reference](#api-reference)
17. [Run Tests](#run-tests)
18. [Project Layout](#project-layout)
19. [Troubleshooting](#troubleshooting)

---

## Architecture

```
Browser
  └── React 19 dashboard (Vite 6, port 5173)
        └── /api/* and /health proxied to →
              FastAPI backend (uvicorn, port 8000)
                ├── SQLite  ──────────────────┐
                └── MySQL 8.4 (Docker) ───────┴── analysis_runs table
```

Three Docker Compose services:

| Service | Image | Internal port | Host port |
|---|---|---|---|
| `frontend` | nginx:1.27-alpine (multi-stage build) | 80 | 5173 |
| `backend` | python:3.12-slim | 8000 | 8000 |
| `mysql` | mysql:8.4 | 3306 | 3306 |

The backend depends on the MySQL service passing a health check before starting, eliminating cold-start race conditions.

---

## Features

### Core dashboard
- Submit any directed system graph — nodes with capacity, demand, and recovery priority; edges with capacity and cost.
- Get per-node risk scores, critical node identification, recommended actions, and a budget-constrained recovery plan.
- **Edit nodes and edges** interactively in the Topology view — add, remove, and reconfigure the full graph including edge source, target, capacity, and cost.
- Browse and reopen every saved analysis in the History view.
- Full interactive Swagger UI at `/docs`.

### Module 1 — Network Failure Prediction
- **Scenario-trained risk scoring** — not real-world failure prediction. Training labels are Bernoulli draws from RTS-GMLC forced-outage rates (FOR). Output is a relative risk score, not a calibrated failure probability.
- Random Forest + Gradient Boosting ensemble, calibrated with isotonic regression.
- 790 scenario observations from 158 RTS-GMLC generators using real FOR, MTTR, MTTF.
- Six consistent features used in both training and prediction: utilization, betweenness centrality, recovery priority, historical failure rate, normalized response time, normalized error rate.
- Baseline comparison against DummyClassifier, LogisticRegression, standalone RF, standalone GB.
- SMOTE oversampling on the training fold only. Threshold tuned by maximising F1 on a held-out validation fold.
- Reports: accuracy with 95% CI, ROC-AUC, PR-AUC, feature importances, baseline comparison table.

### Module 2 — Critical Infrastructure Analysis
- Graph is modelled as an **undirected multigraph** (`nx.MultiGraph`) — transmission lines carry power in both directions and multiple circuits between the same buses are preserved as separate edges.
- Four centrality measures per node: betweenness, closeness, eigenvector, degree.
- Structural bottleneck detection: articulation points, bridge edges, **capacity-weighted minimum cut** (Dinitz max-flow, not edge count).
- **Capacity-overload cascading failure model** — each round recalculates effective capacity after neighbour failures and tracks generation-demand imbalance. Assumptions and limitations are documented in the `model_note` field of every cascade response.
- Network resilience summary: connectivity, density, average shortest path, average redundancy, capacity headroom.
- Validated against the real RTS-GMLC 73-bus topology via `GET /api/datasets/rts-gmlc`.

### Module 3 — Multi-Objective Recovery Optimization
- Integer linear programme minimising cost and recovery time while maximising risk reduction simultaneously.
- **Minimum risk-reduction floor** (default 30%): cost-optimal and time-optimal plans must achieve meaningful risk reduction, preventing empty plans.
- Infeasible plans reported explicitly with `infeasibility_note` rather than silently returning empty.
- Returns four named plans with `solver_status`, `relative_risk_reduction_pct`, and `budget_utilization`.
- Pareto sweep across weight combinations exposing the full cost–time–risk trade-off surface.
- **`/api/analyze` uses the balanced plan from this optimizer**, keeping all endpoints consistent.

### Module 4 — What-if Simulation (Monte Carlo)
- Three disruption types: random disruption (failure probability driven by real `historical_failure_rate` / RTS-GMLC FOR — **not** the model risk score, keeping disruption independent of model output), targeted attack, cascading failure.
- Four recovery strategies: **optimized (actual ILP solver)**, highest-risk-first, lowest-cost-first, random.
- All strategies run on **identical disruption scenarios** per trial (fixed RNG seed before disruption, independent recovery RNG) — comparisons are paired.
- Statistical output: mean, std, P5/P50/P95, worst-case unavailability with 95% bootstrap CI; demand at risk; recovery rate; 50-trial sparkline.
- Full 12-scenario comparison matrix (3 disruption types × 4 strategies) in one request.

### Module 5 — Performance Evaluation
- All four strategies run on **identical disruption scenarios** (200 paired trials).
- **Paired t-test** per baseline with p-value.
- **95% bootstrap CI** on mean risk reduction and efficiency per strategy.
- Explicit **win/loss/tie counts** — reports cases where the optimized strategy loses to a baseline.
- Statistical verdict: confirms whether ILP improvement is significant or not at α=0.05.

---

## Technology Stack

| Layer | Library / Tool | Version |
|---|---|---|
| Frontend framework | React | 19.1.0 |
| Frontend build tool | Vite | 6.3.5 |
| Frontend production server | nginx | 1.27-alpine |
| Backend framework | FastAPI | 0.115.12 |
| Backend server | uvicorn | 0.34.2 |
| Data validation | Pydantic | 2.11.4 |
| ORM | SQLAlchemy | 2.0.40 |
| Migrations | Alembic | 1.14.0 |
| MySQL driver | PyMySQL | 1.1.1 |
| Graph algorithms | NetworkX | 3.4.2 |
| Machine learning | scikit-learn | 1.6.1 |
| Optimization solver | PuLP + CBC | 3.1.1 |
| Numerical computing | NumPy | 2.2.5 |
| Statistical testing | SciPy | 1.15.3 |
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

## Run Locally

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

On startup the prediction model trains on RTS-GMLC failure scenarios — this takes a few seconds and prints no output. Check `/api/prediction/model` to confirm it used real data.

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

The backend waits for MySQL to pass its health check (up to 10 retries × 10 s, 30 s start period) before starting.

Run detached:

```bash
docker compose up --build -d
docker compose logs -f      # stream logs
docker compose down         # stop and remove containers
```

> The passwords in `docker-compose.yml` (`recovery` / `root`) are development defaults. Replace them and use a secrets mechanism before deploying outside a local environment.

---

## Database Configuration

The backend reads `DATABASE_URL` from the environment and falls back to SQLite when unset.

**SQLite (default — no config needed):**
```
sqlite:///./recovery.db
```

**MySQL:**
```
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

## Database Migrations

Alembic manages schema changes. `migrations/env.py` reads `DATABASE_URL` from the environment so the same commands work for SQLite and MySQL.

**Apply all pending migrations (required for a fresh database):**

```bash
cd backend
python -m alembic upgrade head
```

**Generate a new migration after editing `models.py`:**

```bash
python -m alembic revision --autogenerate -m "describe the change"
python -m alembic upgrade head
```

**Roll back one step:**

```bash
python -m alembic downgrade -1
```

SQLAlchemy's `create_all` runs at startup as a safety net for the SQLite development case. For production MySQL, always run `alembic upgrade head` before starting the backend.

---

## Datasets

All datasets are stored in the `datasets/` folder. Archives (`.zip`, `.tar.bz2`, `.tar.gz`, `.gz`) are tracked via **Git LFS**. Extracted folders are committed as regular files.

```
datasets/
├── Grid2Op/
│   ├── grid2op-datasets-master.zip        (7 MB, Git LFS)
│   └── l2rpn_case14_sandbox.tar.bz2       (280 MB, Git LFS)
├── Grid2Op-extracted/                     (34 files, 7.75 MB)
│   └── grid2op-datasets-master/
│       └── updates/
│           └── l2rpn_case14_sandbox_grid.json   ← used by data_ingestion.py
├── NetworkRepository/
│   └── karate.zip                         (1 KB, Git LFS)
├── RTS-GMLC/
│   └── RTS-GMLC-master.zip                (80 MB, Git LFS)
├── RTS-GMLC-extracted/                    (209 files, 208 MB)
│   └── RTS-GMLC-master/
│       └── RTS_Data/
│           ├── SourceData/                ← used by data_ingestion.py
│           │   ├── bus.csv       (73 buses)
│           │   ├── branch.csv    (120 transmission lines)
│           │   ├── gen.csv       (158 generators with FOR, MTTR, MTTF)
│           │   └── ...
│           └── timeseries_data_files/     (load, wind, PV, reserves time series)
└── SNAP/
    ├── email-Eu-core.txt.gz               (78 KB, Git LFS)
    ├── email-Eu-core-department-labels.txt.gz  (3 KB, Git LFS)
    └── facebook.tar.gz                    (715 KB, Git LFS)
```

### Dataset descriptions

| Dataset | Description | Used by |
|---|---|---|
| **RTS-GMLC** | IEEE Reliability Test System — Grid Modernization Lab Consortium. 73-bus power system with 120 transmission lines, 158 generators. Contains forced outage rates (FOR), mean time to repair (MTTR Hr), mean time to failure (MTTF Hr), thermal limits, and hourly time series for load, wind, PV, and reserves. | Modules 1, 2, 3, 4, 5 |
| **Grid2Op case-14** | IEEE case-14 sandbox in pandapower JSON format from the L2RPN competition. 14 buses, 15 lines, generator and load data, power flow results. | Module 2, topology validation |
| **SNAP email-Eu-core** | Stanford SNAP email communication network. Present in the repo for future reference; not currently used by any module. |
| **SNAP facebook** | Stanford SNAP Facebook social graph. Present in the repo for future reference; not currently used by any module. |
| **NetworkRepository karate** | Zachary's karate club graph. Present in the repo for future reference; not currently used by any module. |

### How the datasets are used in code

**`backend/app/data_ingestion.py`** contains three functions:

| Function | Dataset | What it does |
|---|---|---|
| `load_rts_gmlc()` | RTS-GMLC SourceData CSVs | Parses `bus.csv`, `branch.csv`, `gen.csv`. Builds 73 nodes (buses) with demand from MW Load, capacity from summed generator PMax, failure rate from mean FOR, recovery time from mean MTTR. Builds 120 edges from branch reactance and thermal ratings. Returns graph-ready dict for any `/api/*` endpoint. |
| `load_grid2op_case14()` | Grid2Op JSON | Parses pandapower JSON topology. Builds 14 nodes from bus/load/gen tables. Builds 15 edges with thermal capacity from `max_i_ka × vn_kv × √3` and cost from line reactance. |
| `generate_rts_failure_scenarios()` | RTS-GMLC gen.csv | Simulates 790 labelled failure observations across all 158 generators using real FOR, MTTR, utilization, and jitter. Returns feature vectors + binary failure labels for Module 1 training. |

### Cloning and downloading LFS files

After cloning the repository:

```bash
git lfs pull    # download the large archive files
```

The extracted folders are regular git files and are downloaded automatically with the clone. If you only want the code without large binaries:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone <repo-url>
```

The `.gitattributes` file registers `*.zip`, `*.tar.bz2`, `*.tar.gz`, and `*.gz` through LFS.

---

## Core Analysis Pipeline

Every `POST /api/analyze` request runs this pipeline:

1. **Validate** — reject duplicate node IDs and edges referencing unknown nodes (HTTP 422).
2. **Build graph** — construct a `networkx.DiGraph` with node attributes (capacity, demand, priority, recovery time, resource units, failure rate, response time, error rate) and edge attributes (capacity, cost).
3. **Betweenness centrality** — computed with edge `cost` as weight.
4. **Feature extraction** — per node: `utilization = demand / capacity` (defaults to 1.0 when capacity is zero), centrality, recovery priority.
5. **Risk labels** — binary rule: `1` if `utilization > 0.85` or `centrality > 0.1`, else `0`.
6. **Risk scoring**:
   - Both label classes present → fit `LogisticRegression` on the request's nodes, use `predict_proba`.
   - Single label class → fallback: `min(1.0, 0.45 × utilization + 0.35 × centrality)`.
7. **Critical nodes** — any node with risk ≥ 0.5, sorted descending. Action: "Restore capacity and reroute traffic" if risk > 0.7, else "Monitor and reinforce".
8. **Recovery plan** — PuLP ILP maximises `Σ selected[n] × (risk[n] × 70 + priority[n] × 30)` subject to total cost ≤ budget, where `cost[n] = max(1, demand[n])`.
9. **Persist** — saves the full result JSON as an `AnalysisRun` row and returns it with `run_id`.

---

## Module 1 — Network Failure Prediction

**File:** `backend/app/prediction.py`  
**Data source:** `backend/app/data_ingestion.py` → `generate_rts_failure_scenarios()`

### Training data

790 labelled observations generated from all 158 RTS-GMLC generators. Each observation represents one simulated operating window per generator:

| Feature | Source | Imputed default (non-RTS graphs) |
|---|---|---|
| `utilization` | `MW Inj / PMax MW`, clipped at 1.5 | `demand / capacity` |
| `betweenness_centrality` | Computed from submitted graph | 0.0 |
| `recovery_priority` | Derived from utilization + FOR | 0.5 |
| `historical_failure_rate` | Generator FOR (forced outage rate) | 0.12 |
| `avg_response_time_norm` | `MTTR Hr / 200`, clipped at 1.0 | 0.35 |
| `error_rate_norm` | `FOR × 1.5` + noise, clipped at 1.0 | 0.08 |

**Failure label:** Bernoulli draw with probability = `FOR + 0.08 × utilization`, capturing the interaction between loading and outage rate.

### Model architecture

| Component | Configuration |
|---|---|
| Random Forest | `n_estimators=200`, `max_depth=10`, `min_samples_leaf=5` |
| Gradient Boosting | `n_estimators=150`, `learning_rate=0.08`, `max_depth=4` |
| Ensemble | Simple average of both models' `predict_proba` outputs |
| Threshold | Adaptive: `max(0.1, min(0.5, positive_class_rate × 2))` |

### Train/test split

Scenario-based group split by generator UID. 80% of generators (by group) form the training set; 20% form the test set. This ensures the test set contains generators not seen during training, not just held-out rows from the same generators.

### Evaluation metrics (live, from real RTS-GMLC data)

| Metric | Value |
|---|---|
| Data source | RTS-GMLC (real failure scenarios) |
| Training samples | 630 |
| Test samples | 160 |
| Split method | Scenario-based group split |
| Positive class rate (train / test) | 6.67% / 6.88% |
| Classification threshold | 0.1333 |
| Accuracy | 0.7812 |
| Accuracy 95% CI | 0.7123 – 0.8438 |
| Precision | 0.0714 |
| Recall | 0.1818 |
| F1 | 0.1026 |
| ROC-AUC | 0.5485 |

The low precision/recall/F1 reflects genuine real-world class imbalance (6.7% failure rate) — these are honest metrics, not inflated by training on the same distribution as the test set.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/prediction/model` | Full evaluation metrics, feature importances, data source, threshold |
| `POST` | `/api/prediction/predict` | Per-node failure probability and predicted-failure flag |

---

## Module 2 — Critical Infrastructure Analysis

**File:** `backend/app/infrastructure.py`

### Centrality metrics (per node)

| Metric | Description |
|---|---|
| Betweenness | Fraction of shortest paths passing through the node (cost-weighted) |
| Closeness | Inverse average distance to all other nodes (undirected projection) |
| Eigenvector | Influence score based on neighbour importance (via numpy eigenvalue) |
| Degree in / out / total | Raw directed edge counts |

### Bottleneck detection

| Feature | Method |
|---|---|
| Articulation points | `networkx.articulation_points` on undirected projection |
| Bridge edges | `networkx.bridges` on undirected projection |
| Min-cut edges | `networkx.minimum_edge_cut` via shortest augmenting path |
| High-betweenness nodes | Nodes above the 75th percentile of betweenness |

### Cascading failure simulation

Starting from a seed set, each round propagates failure to any healthy node that:
- has at least one failed upstream predecessor in the directed graph, **and**
- has a risk score ≥ `propagation_threshold` (default 0.6)

Stops when no new nodes fail or after 10 rounds.

### Network resilience metrics

Weak and strong connectivity, graph density, average shortest path length, average redundancy (mean node-independent path count across random node pairs).

### Dataset validation

The RTS-GMLC 73-bus graph (available via `GET /api/datasets/rts-gmlc`) provides a real structured power-system topology for validating centrality computation and bottleneck detection against a known IEEE reference system.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/infrastructure/analyze` | Full analysis: centrality, bottlenecks, resilience, cascade from top-risk node |
| `POST` | `/api/infrastructure/cascade` | Cascade from caller-specified seed nodes |

**Query parameters for `/api/infrastructure/cascade`:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `initial_nodes` | `list[str]` | top-risk node | Node IDs to seed the cascade |
| `propagation_threshold` | `float` | `0.6` | Minimum risk score for downstream propagation |

---

## Module 3 — Multi-Objective Recovery Optimization

**File:** `backend/app/optimization.py`

### Objectives

| Objective | Direction | Weight in ILP |
|---|---|---|
| Total recovery cost | Minimise | `w_cost` |
| Total recovery time (critical path = max) | Minimise | `w_time` |
| Risk reduction (`risk × priority × 100`) | Maximise | `w_risk` (negated) |

All objectives are normalised by their respective maximums before combining into a single weighted-sum ILP. A resource constraint limits total `resource_units` to ≤ 1.5 × number of candidate nodes.

### Named plans

| Plan | `w_cost` | `w_time` | `w_risk` |
|---|---|---|---|
| `balanced` | 0.33 | 0.33 | 0.34 |
| `cost_optimal` | 1.00 | 0.00 | 0.00 |
| `time_optimal` | 0.00 | 1.00 | 0.00 |
| `risk_optimal` | 0.00 | 0.00 | 1.00 |

The Pareto sweep varies `w_cost` from 0 → 1 in `pareto_steps` increments, distributing the remainder equally between time and risk weights.

### Endpoint

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/optimization/multi-objective` | Four named plans + Pareto sweep |

**Query parameter:** `pareto_steps` (int, default 9, range 3–20).

---

## Module 4 — What-if Simulation

**File:** `backend/app/simulation.py`

### Disruption types

| Type | Mechanism |
|---|---|
| `random_disruption` | Each node fails with probability = `historical_failure_rate` (real FOR from RTS-GMLC, **not** the model risk score — keeps disruption ground-truth independent of model output) |
| `targeted_attack` | Top-k highest-risk nodes fail deterministically |
| `cascading` | Highest-risk node seeds cascading propagation through the graph |

### Recovery strategies

| Strategy | Selection mechanism |
|---|---|
| `optimized` | **Actual PuLP ILP solver** — same objective as `/api/analyze` |
| `highest_risk_first` | Greedy: sort by risk score descending |
| `lowest_cost_first` | Greedy: sort by cost ascending |
| `random` | Greedy: random permutation |

### Statistical rigour

All four strategies run on **identical disruption scenarios** per trial. The disruption RNG is fixed before each trial; the recovery RNG is seeded independently per strategy. This makes all comparisons paired.

Unavailability statistics are reported with **95% bootstrap confidence intervals** (500 resamples).

### Output per simulation

```
unavailability: { mean, ci_lower_95, ci_upper_95, std, p5, p50, p95, max }
demand_at_risk: { mean, p50, p95 }
nodes_failed:   { mean, p50, max }
nodes_recovered:{ mean, recovery_rate }
budget_utilization: { mean, p50 }
trial_sparkline: [ { trial, unavailability, failed, recovered } × 50 ]
```

### 12-scenario comparison matrix

`POST /api/simulation/scenarios` runs all 3 disruption types × 4 strategies and reports per-scenario CI and improvement of optimized over best baseline per disruption type.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/simulation/montecarlo` | Single disruption/strategy simulation |
| `POST` | `/api/simulation/scenarios` | Full 12-scenario comparison matrix |

**Additional request fields:**

| Field | Type | Default | Range |
|---|---|---|---|
| `n_trials` | int | 500 | 50–2000 |
| `disruption_type` | str | `random_disruption` | `random_disruption`, `targeted_attack`, `cascading` |
| `recovery_strategy` | str | `optimized` | `optimized`, `highest_risk_first`, `lowest_cost_first`, `random` |

---

## Module 5 — Performance Evaluation

**File:** `backend/app/evaluation.py`

### Methodology

200 paired trials. Each trial:
1. Samples the **same** failed node set for all strategies (identical disruption).
2. Runs all four strategies independently on that disruption.
3. Records risk reduction and cost per strategy.

### Metrics per strategy

| Metric | Description |
|---|---|
| `mean_risk_reduction` | Mean of `Σ risk × priority × 100` for recovered nodes across trials |
| `risk_reduction_ci_lower/upper_95` | 95% bootstrap confidence interval |
| `mean_efficiency` | Mean of `risk_reduction / cost` |
| `efficiency_ci_lower/upper_95` | 95% bootstrap confidence interval |
| `mean_cost` | Average budget spent |
| `budget_utilization` | `mean_cost / budget` |
| `rank_risk_reduction` | 1 = best across all four strategies |
| `rank_efficiency` | 1 = best across all four strategies |

### Paired statistical tests

For each baseline (random, highest-risk-first, lowest-cost-first) vs. optimized:

| Output | Description |
|---|---|
| `mean_improvement` | Mean per-trial risk reduction gain of optimized over baseline |
| `improvement_ci_lower/upper_95` | 95% bootstrap CI on mean improvement |
| `t_statistic` | Paired t-test statistic |
| `p_value` | Two-sided p-value |
| `significant_at_0.05` | Boolean — true if p < 0.05 |
| `optimized_wins` | Number of trials where optimized beats the baseline |
| `optimized_losses` | Number of trials where optimized is beaten |
| `win_rate` | `optimized_wins / n_trials` |

### Verdict

The `summary.verdict` field explicitly states whether the ILP improvement is statistically significant across all baselines, or names the cases where it is not.

### Endpoint

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/evaluation/compare` | Paired 200-trial comparison with t-tests and CIs |

---

## API Reference

The interactive Swagger UI is at <http://localhost:8000/docs>. All 16 endpoints below are verified working.

### Core

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status":"healthy","service":"recovery-optimization"}` |
| `POST` | `/api/analyze` | Full analysis pipeline — build graph, score risk, plan recovery, persist and return run |
| `POST` | `/api/analyze/save` | Same as analyze with a caller-provided run name |
| `GET` | `/api/runs?limit=20` | List recent runs (limit clamped 1–100), newest first |
| `GET` | `/api/runs/{run_id}` | Full run record including the stored result blob |

### Module 1 — Failure Prediction

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/prediction/model` | Evaluation metrics, data source, feature importances, threshold |
| `POST` | `/api/prediction/predict` | Per-node failure probability and predicted-failure flag |

### Module 2 — Infrastructure Analysis

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/infrastructure/analyze` | Centrality, bottlenecks, resilience, cascade from top-risk node |
| `POST` | `/api/infrastructure/cascade` | Cascade from caller-specified seed nodes with custom threshold |

### Module 3 — Multi-Objective Optimization

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/optimization/multi-objective` | Four named plans + Pareto sweep |

### Module 4 — Simulation

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/simulation/montecarlo` | Monte Carlo simulation with CI |
| `POST` | `/api/simulation/scenarios` | Full 12-scenario comparison with paired improvement analysis |

### Module 5 — Evaluation

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/evaluation/compare` | 200-trial paired comparison with t-tests, CIs, win/loss counts |

### Dataset Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/datasets/status` | Check which datasets are available on disk |
| `GET` | `/api/datasets/rts-gmlc` | RTS-GMLC 73-node, 120-edge graph ready to POST to any analysis endpoint |
| `GET` | `/api/datasets/grid2op-case14` | Grid2Op IEEE case-14, 14-node, 15-edge graph |

### Request body reference

All `POST` analysis endpoints accept:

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

**Edge fields:**

| Field | Required | Default | Constraints |
|---|---|---|---|
| `source` | Yes | — | Must reference an existing node ID |
| `target` | Yes | — | Must reference an existing node ID |
| `capacity` | Yes | — | ≥ 0 |
| `cost` | No | `1` | ≥ 0 |

Duplicate node IDs or edges referencing unknown nodes return HTTP `422`.

---

## Run Tests

```bash
cd backend
python -m pytest -v
```

**39 tests, 3 files, all passing.**

| File | Tests | Coverage |
|---|---|---|
| `tests/test_api.py` | 4 | Health check; graph analysis; duplicate node ID rejection (422); unknown edge node rejection (422) |
| `tests/test_modules.py` | 28 | Prediction (honest framing, baselines, feature consistency, bounded probabilities); Infrastructure (bidirectional edges, parallel circuits, known-graph min-cut 30 MW, cascade `model_note`); Optimization (non-empty plans, solver status, zero-budget infeasibility); Simulation (random/targeted/cascading, zero-failure-rate floor, 95% CI present); Evaluation (identical scenarios, paired tests, CI, verdict); Datasets (status, RTS-GMLC 73 nodes, Grid2Op 14 nodes, ILP flag) |
| `tests/test_persistence.py` | 7 | Run creation, retrieval by ID, appearance in list, newest-first ordering, `created_at` timestamp, 404 for missing run, required result fields |

---

## Project Layout

```text
.
├── .gitattributes              # Git LFS: *.zip, *.tar.bz2, *.tar.gz, *.gz
├── .gitignore
├── docker-compose.yml          # MySQL + backend + frontend, MySQL health check
├── README.md
│
├── datasets/
│   ├── Grid2Op/
│   │   ├── grid2op-datasets-master.zip        (Git LFS, 7 MB)
│   │   └── l2rpn_case14_sandbox.tar.bz2       (Git LFS, 280 MB)
│   ├── Grid2Op-extracted/                     (34 files, 7.75 MB)
│   │   └── grid2op-datasets-master/
│   │       └── updates/
│   │           └── l2rpn_case14_sandbox_grid.json
│   ├── NetworkRepository/
│   │   └── karate.zip                         (Git LFS)
│   ├── RTS-GMLC/
│   │   └── RTS-GMLC-master.zip                (Git LFS, 80 MB)
│   ├── RTS-GMLC-extracted/                    (209 files, 208 MB)
│   │   └── RTS-GMLC-master/
│   │       └── RTS_Data/
│   │           ├── SourceData/
│   │           │   ├── bus.csv                (73 buses)
│   │           │   ├── branch.csv             (120 transmission lines)
│   │           │   ├── gen.csv                (158 generators, FOR/MTTR/MTTF)
│   │           │   └── reserves.csv, storage.csv, ...
│   │           └── timeseries_data_files/     (load, wind, PV, reserves CSVs)
│   └── SNAP/
│       ├── email-Eu-core.txt.gz               (Git LFS)
│       ├── email-Eu-core-department-labels.txt.gz  (Git LFS)
│       └── facebook.tar.gz                    (Git LFS)
│
├── backend/
│   ├── Dockerfile                  # python:3.12-slim, uvicorn on port 8000
│   ├── alembic.ini                 # Alembic configuration (URL set by env.py at runtime)
│   ├── pytest.ini                  # pythonpath = . for test discovery
│   ├── requirements.txt            # 15 pinned dependencies
│   ├── recovery.db                 # SQLite (local dev, gitignored)
│   ├── schema_reference.sql        # Reference-only early schema design (not used by app)
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── database.py             # Engine, SessionLocal, get_db dependency
│   │   ├── models.py               # AnalysisRun SQLAlchemy model
│   │   ├── main.py                 # FastAPI app — all 16 routes, shared helpers
│   │   ├── data_ingestion.py       # RTS-GMLC loader, Grid2Op loader, failure scenario generator
│   │   ├── prediction.py           # Module 1: RF + GB ensemble on real RTS-GMLC data
│   │   ├── infrastructure.py       # Module 2: centrality, bottlenecks, cascades, resilience
│   │   ├── optimization.py         # Module 3: multi-objective weighted-sum ILP
│   │   ├── simulation.py           # Module 4: Monte Carlo with real ILP, paired scenarios
│   │   └── evaluation.py           # Module 5: paired t-tests, bootstrap CI, win/loss
│   │
│   ├── migrations/
│   │   ├── env.py                  # Reads DATABASE_URL, imports Base.metadata
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 7998e690f8f8_initial_schema.py
│   │
│   └── tests/
│       ├── test_api.py             # 4 core API tests
│       ├── test_modules.py         # 28 module + dataset tests
│       └── test_persistence.py     # 7 database persistence tests
│
└── frontend/
    ├── Dockerfile                  # node:20-alpine build → nginx:1.27-alpine serve
    ├── index.html
    ├── nginx.conf                  # SPA fallback + /api proxy to backend:8000
    ├── package.json                # React 19, Vite 6, no component libraries
    ├── vite.config.js              # Dev proxy: /api and /health → localhost:8000
    └── src/
        ├── main.jsx                # Single App component — 8 views, all state
        └── styles.css              # Custom design system, no CSS framework
```

---

## Troubleshooting

**Frontend loads but API calls return errors.**
Confirm the backend is running: `curl http://localhost:8000/health` should return `{"status":"healthy"}`. Check for a conflicting process on port 8000:
- Windows: `netstat -ano | findstr ":8000"` then `Stop-Process -Id <PID> -Force`
- macOS/Linux: `lsof -i :8000` then `kill <PID>`

**Old backend version still running after code changes.**
A previous uvicorn process may still be alive. Find and kill it as above, then restart.

**Backend crashes on Docker cold start.**
The Compose file includes a MySQL health check (10 retries, 10 s interval, 30 s start period). If MySQL is slow on your machine, increase `start_period` in `docker-compose.yml`.

**Database connection error (local MySQL).**
Check that `DATABASE_URL` matches your MySQL server's host, port, database, and credentials. Use `127.0.0.1` from your host machine — `mysql` only resolves inside the Compose network.

**`alembic upgrade head` fails.**
Ensure `DATABASE_URL` is set before running Alembic. For SQLite it defaults automatically; for MySQL it must be set explicitly.

**`npm ci` fails.**
Ensure Node.js ≥ 20 is installed and that `frontend/package-lock.json` is present and up to date. If the lockfile is missing, run `npm install` once to regenerate it, then commit it.

**Git LFS files show as text pointers instead of real files.**
Run `git lfs install` once per machine, then `git lfs pull` to download the actual binaries.

**LF will be replaced by CRLF warnings during `git add`.**
These are informational only on Windows. Git is normalising line endings. The commit and push will succeed.

**Prediction model startup warning about undefined metrics.**
The model falls back to synthetic data and prints sklearn warnings when the RTS-GMLC extracted folder is missing. Ensure `datasets/RTS-GMLC-extracted/` exists (it is committed to the repo). Check `GET /api/prediction/model` — the `data_source` field will say which data was used.
