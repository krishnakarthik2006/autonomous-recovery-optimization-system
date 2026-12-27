# Autonomous Recovery and Optimization System

A full-stack infrastructure resilience platform built on real power-system data. It ingests the **RTS-GMLC 73-bus IEEE reliability test system** and the **Grid2Op IEEE case-14 sandbox**, trains a scenario-based risk scoring ensemble on real generator outage statistics, identifies structural bottlenecks through graph analysis on an undirected multigraph, plans budget-constrained recovery with a multi-objective integer linear programme, runs Monte Carlo disruption simulations, and produces statistically validated comparisons between recovery strategies — with paired t-tests, 95% confidence intervals, and win/loss counts as measurable evidence.

> **Important notices**
> - All outputs are informational. The system does not execute infrastructure changes.
> - **Module 1 is scenario-trained risk scoring, not real-world failure prediction.** Training labels are Bernoulli draws derived from RTS-GMLC forced-outage rates (FOR), not observed historical outage events. Output scores are relative risk proxies, not calibrated real-world failure probabilities.

---

## Table of Contents

1. [Architecture](#1-architecture)
2. [Features](#2-features)
3. [Technology Stack](#3-technology-stack)
4. [Requirements](#4-requirements)
5. [Run Locally](#5-run-locally)
6. [Run with Docker Compose](#6-run-with-docker-compose)
7. [Environment Variables](#7-environment-variables)
8. [Database Configuration](#8-database-configuration)
9. [Database Migrations](#9-database-migrations)
10. [Datasets](#10-datasets)
11. [Core Analysis Pipeline](#11-core-analysis-pipeline)
12. [Module 1 — Scenario-Trained Risk Scoring](#12-module-1--scenario-trained-risk-scoring)
13. [Module 2 — Critical Infrastructure Analysis](#13-module-2--critical-infrastructure-analysis)
14. [Module 3 — Multi-Objective Recovery Optimization](#14-module-3--multi-objective-recovery-optimization)
15. [Module 4 — What-if Simulation](#15-module-4--what-if-simulation)
16. [Module 5 — Performance Evaluation](#16-module-5--performance-evaluation)
17. [API Reference](#17-api-reference)
18. [Run Tests](#18-run-tests)
19. [Project Layout](#19-project-layout)
20. [Troubleshooting](#20-troubleshooting)

---

## 1. Architecture

```
Browser
  └── React 19 dashboard (Vite 6, port 5173)
        └── /api/* and /health proxied →
              FastAPI backend (uvicorn, port 8000)
                ├── SQLite  (local dev, default)
                └── MySQL 8.4 (Docker Compose) ── analysis_runs table
```

**Docker Compose services:**

| Service | Image | Internal port | Host port |
|---|---|---|---|
| `frontend` | nginx:1.27-alpine (multi-stage build) | 80 | 5173 |
| `backend` | python:3.12-slim | 8000 | 8000 |
| `mysql` | mysql:8.4 | 3306 | 3306 |

The backend depends on MySQL passing a health check before it starts, eliminating cold-start race conditions.

---

## 2. Features

### Core dashboard
- Submit any directed system graph — nodes with capacity, demand, recovery priority, failure rate, response time, error rate; edges with capacity and cost.
- Get per-node risk scores, critical node identification, recommended actions, and a budget-constrained recovery plan.
- Edit nodes **and edges** interactively in the Topology view — add, remove, and reconfigure source, target, capacity, and cost.
- **Load real datasets directly** — "Load RTS-GMLC (73 buses)" and "Load Grid2Op case-14" buttons populate the graph editor from the actual dataset files.
- Browse and reopen every saved analysis in the History view, with timestamps.
- Interactive Swagger UI at `/docs`.

### Module 1 — Scenario-trained risk scoring
- RF + GB ensemble trained on **790 scenario observations** from 158 RTS-GMLC generators using real FOR, MTTR, and MTTF values.
- Labels are **Bernoulli draws from FOR**, not observed failures — the module is correctly described as risk scoring, not prediction.
- Six features consistent between training and prediction: utilization, betweenness centrality, recovery priority, historical failure rate, normalized response time, normalized error rate.
- Calibrated with isotonic regression. Threshold tuned by maximising F1 on a held-out validation fold.
- **Baseline comparison** against DummyClassifier, LogisticRegression, standalone RF, standalone GB.
- Reports: accuracy with 95% CI, ROC-AUC, PR-AUC, feature importances, baseline comparison table, and an honest `module_description` field.

### Module 2 — Critical infrastructure analysis
- **Undirected multigraph** (`nx.MultiGraph`) — transmission lines are bidirectional and parallel circuits are preserved as separate edges.
- Four centrality measures: betweenness, closeness, eigenvector, degree.
- Bottleneck detection: articulation points, bridge edges, **capacity-weighted minimum cut** (Dinitz max-flow algorithm, not edge count).
- **Capacity-overload cascading failure model** — each round recalculates effective capacity after proportional neighbour-loss reduction and tracks generation-demand imbalance. Assumptions are documented in the `model_note` response field.
- Resilience summary: connectivity, density, shortest path, redundancy, capacity headroom.

### Module 3 — Multi-objective recovery optimization
- ILP minimising cost and recovery time while maximising risk reduction simultaneously.
- **Minimum risk-reduction floor** (default 30%): cost-optimal and time-optimal plans must achieve meaningful risk reduction — empty plans are prevented.
- Infeasible plans reported explicitly with an `infeasibility_note`.
- Four named plans: balanced, cost-optimal, time-optimal, risk-optimal — each with `solver_status`, `relative_risk_reduction_pct`, `budget_utilization`.
- Pareto sweep across weight combinations.
- `/api/analyze` uses the **balanced plan from this optimizer** — all endpoints are consistent.

### Module 4 — What-if simulation (Monte Carlo)
- Three disruption types: random (uses `historical_failure_rate` / real FOR — independent of model output), targeted attack, cascading.
- Four recovery strategies: **optimized (actual ILP)**, highest-risk-first, lowest-cost-first, random.
- All strategies run on **identical disruption scenarios** per trial (fixed RNG seed) — comparisons are properly paired.
- Disruption floor: at least one node always fails per trial, weighted by failure rate.
- Output: mean, 95% bootstrap CI, std, P5/P50/P95, worst-case unavailability; demand at risk; recovery rate; 50-trial sparkline.
- Full 12-scenario comparison matrix (3 disruption types × 4 strategies) in one request.

### Module 5 — Performance evaluation
- 200 paired trials — all strategies face **identical disruption scenarios**.
- **Paired t-test** per baseline (p-value, t-statistic).
- **95% bootstrap CI** on mean risk reduction and efficiency per strategy.
- Explicit **win/loss/tie counts** — reports cases where the optimized strategy loses.
- Statistical verdict: confirms whether ILP improvement is significant at α=0.05 or not.

---

## 3. Technology Stack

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
| Class imbalance | imbalanced-learn | 0.13.0 |
| sklearn compatibility | sklearn-compat | 0.1.7 |
| Optimization solver | PuLP + CBC | 3.1.1 |
| Numerical computing | NumPy | 2.2.5 |
| Statistical testing | SciPy | 1.15.3 |
| HTTP client (tests) | httpx | 0.28.1 |
| Test runner | pytest | 8.3.5 |

---

## 4. Requirements

**Local development**
- Python 3.12 (the Docker image also targets 3.12)
- Node.js 20 or newer and npm

**Docker deployment**
- Docker Desktop or Docker Engine with the Compose plugin

---

## 5. Run Locally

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

If PowerShell blocks activation, call the interpreter directly:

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

Without a `DATABASE_URL` environment variable the backend defaults to SQLite at `backend/recovery.db`. All tables are created automatically on first startup. On startup the prediction model trains on RTS-GMLC scenario data — this takes a few seconds and produces no output. Check `GET /api/prediction/model` to verify it used real data.

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

Open the app at <http://localhost:5173>. Vite proxies `/api` and `/health` to `http://localhost:8000`.

---

## 6. Run with Docker Compose

```bash
docker compose up --build
```

| URL | Service |
|---|---|
| <http://localhost:5173> | React dashboard |
| <http://localhost:8000> | Backend API |
| <http://localhost:8000/docs> | Swagger UI |
| `localhost:3306` | MySQL |

The backend waits for MySQL to pass its health check (10 retries × 10 s, 30 s start period) before starting.

Run detached:

```bash
docker compose up --build -d
docker compose logs -f      # stream logs
docker compose down         # stop and remove containers
```

> The default credentials in `docker-compose.yml` (`recovery` / `root`) are for local development only. Override them with environment variables or a secrets mechanism before deploying outside a local environment.

---

## 7. Environment Variables

Copy `.env.example` to `.env` and fill in real values. The backend reads these at startup.

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./recovery.db` | SQLAlchemy connection string |
| `MYSQL_DATABASE` | `recovery` | MySQL database name (Compose only) |
| `MYSQL_USER` | `recovery` | MySQL username (Compose only) |
| `MYSQL_PASSWORD` | `recovery` | MySQL password (Compose only) |
| `MYSQL_ROOT_PASSWORD` | `root` | MySQL root password (Compose only) |

**SQLite (default — no config needed):**
```
sqlite:///./recovery.db
```

**MySQL:**
```
mysql+pymysql://<user>:<password>@<host>:3306/<database>
```

---

## 8. Database Configuration

The `analysis_runs` table is the only table in the schema.

| Column | Type | Description |
|---|---|---|
| `id` | Integer, primary key | Auto-incrementing run ID |
| `name` | String (128) | Label assigned to the run |
| `status` | String (32) | Currently always `completed` |
| `score` | Float | Average risk score across all nodes |
| `result` | JSON | Full analysis response blob |
| `created_at` | DateTime (timezone-aware) | UTC timestamp of run creation |

For production MySQL, always run `alembic upgrade head` before starting the backend for the first time. For local SQLite, `create_all` runs at startup automatically.

---

## 9. Database Migrations

Alembic manages schema changes. `migrations/env.py` reads `DATABASE_URL` from the environment so the same commands work for SQLite and MySQL.

> `alembic.ini` contains a placeholder URL (`driver://user:pass@localhost/dbname`). You do not need to edit it — `migrations/env.py` overrides it at runtime from the environment.

**Apply all pending migrations:**
```bash
cd backend
python -m alembic upgrade head
```

**Generate a migration after editing `models.py`:**
```bash
python -m alembic revision --autogenerate -m "describe the change"
python -m alembic upgrade head
```

**Roll back one step:**
```bash
python -m alembic downgrade -1
```

**Current migrations:**

| Revision | Description |
|---|---|
| `7998e690f8f8` | Initial schema — creates `analysis_runs` table |
| `3b3ef62e9fd4` | Adds `created_at` column with backfill |

---

## 10. Datasets

All datasets are stored in `datasets/`. Archives are tracked via **Git LFS**. Extracted folders are committed as regular files.

### After cloning

```bash
git lfs pull    # download archive files (zips, tarballs)
```

The `.gitattributes` file registers `*.zip`, `*.tar.bz2`, `*.tar.gz`, and `*.gz` through LFS.

To clone without large binaries:
```bash
GIT_LFS_SKIP_SMUDGE=1 git clone <repo-url>
```

### Dataset directory

```
datasets/
├── RTS-GMLC/
│   └── RTS-GMLC-master.zip              (Git LFS, 80 MB)
├── RTS-GMLC-extracted/                  (209 files, 208 MB — regular git)
│   └── RTS-GMLC-master/
│       └── RTS_Data/
│           └── SourceData/
│               ├── bus.csv              (73 buses: MW Load, BaseKV, Bus Type)
│               ├── branch.csv           (120 lines: Cont Rating, X, Perm OutRate)
│               └── gen.csv              (158 generators: FOR, MTTR Hr, MTTF Hr, PMax MW)
├── Grid2Op/
│   ├── grid2op-datasets-master.zip      (Git LFS, 7 MB)
│   └── l2rpn_case14_sandbox.tar.bz2     (Git LFS, 280 MB)
├── Grid2Op-extracted/                   (34 files, 7.75 MB — regular git)
│   └── grid2op-datasets-master/
│       └── updates/
│           └── l2rpn_case14_sandbox_grid.json
├── NetworkRepository/
│   └── karate.zip                       (Git LFS — not used by any module)
└── SNAP/
    ├── email-Eu-core.txt.gz             (Git LFS — not used by any module)
    ├── email-Eu-core-department-labels.txt.gz  (Git LFS — not used by any module)
    └── facebook.tar.gz                  (Git LFS — not used by any module)
```

### What is real vs. derived

| Field | Source | Notes |
|---|---|---|
| `FOR` (forced outage rate) | `gen.csv` column | Real measured value |
| `MTTR Hr` (mean time to repair) | `gen.csv` column | Real measured value |
| `MTTF Hr` (mean time to failure) | `gen.csv` column | Real measured value |
| `MW Inj`, `PMax MW` | `gen.csv` columns | Real operating data |
| `historical_failure_rate` | Mean FOR per bus | Aggregated from real FOR |
| `avg_response_time_norm` | MTTR / 200 | **Derived** — 200 h is domain-chosen maximum |
| `error_rate_norm` | FOR × 1.5 | **Derived proxy** — no independent error-rate measurement |
| `recovery_priority` | 0.5 × util + 0.5 × FOR | **Domain heuristic** |
| Failure labels (Module 1) | Bernoulli(FOR + 0.08 × util) | **Scenario-simulated** — not observed outages |

### How the code uses the datasets

**`backend/app/data_ingestion.py`** provides three functions:

| Function | Dataset | Output |
|---|---|---|
| `load_rts_gmlc()` | RTS-GMLC SourceData CSVs | 73 nodes + 120 edges, graph-ready dict |
| `load_grid2op_case14()` | Grid2Op JSON | 14 nodes + 15 edges, graph-ready dict |
| `generate_rts_failure_scenarios()` | RTS-GMLC gen.csv | 790 scenario observations for Module 1 training |

Both `load_*` functions return dicts that can be POSTed directly to any `/api/*` endpoint.

---

## 11. Core Analysis Pipeline

Every `POST /api/analyze` request runs this pipeline:

1. **Validate** — reject duplicate node IDs and edges referencing unknown nodes (HTTP 422).
2. **Build multigraph** — construct `nx.MultiGraph` with node attributes (capacity, demand, priority, failure rate, response time, error rate) and edges (capacity, cost). Parallel circuits are preserved.
3. **Betweenness centrality** — computed on a simple-graph projection with edge `cost` as weight.
4. **Risk scoring** — calls the pre-trained scenario ensemble from Module 1 using the same 6 features as training. No per-request retraining.
5. **Critical nodes** — any node with risk ≥ 0.5, sorted descending. Action: "Restore capacity and reroute traffic" if risk > 0.7, else "Monitor and reinforce".
6. **Recovery plan** — calls `multi_objective_optimize()` (balanced plan) with a 30% minimum risk-reduction floor. The same optimizer used by `/api/optimization/multi-objective`, ensuring consistency.
7. **Persist** — saves the full result JSON as an `AnalysisRun` row with `created_at` timestamp and returns it with `run_id`.

---

## 12. Module 1 — Scenario-Trained Risk Scoring

**File:** `backend/app/prediction.py`  
**Data:** `backend/app/data_ingestion.py` → `generate_rts_failure_scenarios()`

### Training data

790 scenario observations from 158 RTS-GMLC generators. Each observation is one simulated operating window per generator with jitter on utilization.

### Features (consistent between training and prediction)

| Feature | Source at training | Source at prediction |
|---|---|---|
| `utilization` | `MW Inj / PMax`, jittered | `demand / capacity` |
| `betweenness_centrality` | 0.0 (placeholder at training time) | Computed from submitted graph |
| `recovery_priority` | 0.5 × util + 0.5 × FOR | Node attribute |
| `historical_failure_rate` | Real FOR from gen.csv | Node attribute (default 0.12) |
| `avg_response_time_norm` | MTTR / 200 | Node attribute (default 0.35) |
| `error_rate_norm` | FOR × 1.5 + noise | Node attribute (default 0.08) |

### Model

| Component | Configuration |
|---|---|
| Random Forest | n_estimators=300, max_depth=8, min_samples_leaf=3, class_weight="balanced" |
| Gradient Boosting | n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8 |
| Ensemble | Simple average of both `predict_proba` outputs |
| Resampling | SMOTE (sampling_strategy=0.4, training fold only) |
| Calibration | CalibratedClassifierCV isotonic regression |
| Threshold | Tuned by maximising F1 on held-out validation fold |

### Train/test split

Generator-group split: 80% of generators form the training set, 20% form the test set. Falls back to stratified random split if the group split produces a degenerate test set.

### Live evaluation metrics

| Metric | Value |
|---|---|
| Data source | RTS-GMLC scenario-simulated |
| Training samples | 698 (after SMOTE) |
| Test samples | 160 |
| Split method | Generator-group split |
| Positive class rate (train / test) | 28.5% / 6.9% |
| Classification threshold | 0.127 |
| Accuracy | 0.6687 |
| Accuracy 95% CI | 0.5938 – 0.7470 |
| Precision | 0.0962 |
| Recall | 0.4545 |
| F1 | 0.1587 |
| ROC-AUC | 0.6785 |
| PR-AUC | 0.1067 |

The low precision/recall/F1 reflects genuine real-world class imbalance (~6.9% failure rate) and honest evaluation on held-out generator groups, not rows from the same generators.

### Endpoints

| Method | Path |
|---|---|
| `GET` | `/api/prediction/model` |
| `POST` | `/api/prediction/predict` |

---

## 13. Module 2 — Critical Infrastructure Analysis

**File:** `backend/app/infrastructure.py`

### Graph representation

The network is an **undirected multigraph** (`nx.MultiGraph`) because:
- Transmission lines carry power in both directions (AC power flow).
- Multiple circuits can connect the same two buses (parallel circuits).
- `nx.DiGraph` was incorrect for this domain.

Centrality algorithms run on a simple-graph projection (parallel edges collapsed, capacities summed).

### Centrality metrics (per node)

| Metric | Description |
|---|---|
| Betweenness | Fraction of shortest paths passing through the node (cost-weighted) |
| Closeness | Inverse average distance to all other nodes |
| Eigenvector | Influence score based on neighbour importance |
| Degree | Total edge count (counts parallel circuits separately) |

### Bottleneck detection

| Feature | Method |
|---|---|
| Articulation points | `nx.articulation_points` on simple projection |
| Bridge edges | `nx.bridges` on simple projection |
| Min-cut value (MW) | Dinitz max-flow (`nx.algorithms.flow.dinitz`) — **capacity-weighted, not edge count** |
| High-betweenness nodes | Nodes above 75th percentile of betweenness |

### Cascading failure model

**Explicitly defined propagation rule (Option A — topological model):**

At each round, a healthy node fails if:
1. At least one of its neighbours has already failed, **and**
2. Its effective capacity after proportional neighbour-loss reduction drops below `propagation_threshold`, **and**
3. Its `risk_score >= 0.4` (not fully resilient).

Generation-demand imbalance is tracked after each round.

**Limitations (documented in `model_note` field of every cascade response):**
- Proportional capacity redistribution — not based on electrical power-flow laws.
- Does not model frequency deviation, voltage collapse, or protection relay behaviour.
- Not a physical power-flow simulation.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/infrastructure/analyze` | Centrality, bottlenecks, resilience, cascade from top-risk node |
| `POST` | `/api/infrastructure/cascade` | Custom cascade from caller-specified seed nodes |

**Query parameters for `/api/infrastructure/cascade`:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `initial_nodes` | `list[str]` | top-risk node | Seed node IDs |
| `propagation_threshold` | `float` | `0.6` | Effective utilization threshold for failure propagation |

---

## 14. Module 3 — Multi-Objective Recovery Optimization

**File:** `backend/app/optimization.py`

### Objectives

| Objective | Direction |
|---|---|
| Total recovery cost | Minimise |
| Total recovery time (critical path = max node time) | Minimise |
| Risk reduction (Σ risk × priority × 100 for selected nodes) | Maximise |

All three are normalised before combining in a weighted-sum ILP.

### Named plans

| Plan | w_cost | w_time | w_risk | Min risk floor |
|---|---|---|---|---|
| `balanced` | 0.33 | 0.33 | 0.34 | 30% |
| `cost_optimal` | 1.0 | 0.0 | 0.0 | 30% |
| `time_optimal` | 0.0 | 1.0 | 0.0 | 30% |
| `risk_optimal` | 0.0 | 0.0 | 1.0 | none needed |

The 30% minimum floor prevents cost and time plans from trivially selecting zero nodes.

### Response fields per plan

`solver_status`, `selected[]`, `total_cost`, `total_time`, `risk_reduction`, `relative_risk_reduction_pct`, `nodes_recovered`, `budget_utilization`, `infeasibility_note` (when applicable).

### Endpoint

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/optimization/multi-objective` | Four named plans + Pareto sweep |

**Query parameter:** `pareto_steps` (int, default 9, range 3–20).

---

## 15. Module 4 — What-if Simulation

**File:** `backend/app/simulation.py`

### Disruption types

| Type | Mechanism |
|---|---|
| `random_disruption` | Each node fails with probability = `historical_failure_rate` (real FOR — independent of model output). Floor: at least one node always fails per trial, weighted by failure rate. |
| `targeted_attack` | Top-k highest-risk nodes fail deterministically |
| `cascading` | Highest-risk node seeds cascading propagation |

### Recovery strategies

| Strategy | Mechanism |
|---|---|
| `optimized` | **Actual PuLP ILP solver** — same objective as the core optimizer |
| `highest_risk_first` | Greedy: sort by risk score descending |
| `lowest_cost_first` | Greedy: sort by cost ascending |
| `random` | Greedy: random permutation |

### Statistical rigour

All strategies run on **identical disruption scenarios** per trial (fixed disruption RNG seed, independent recovery RNG). Unavailability statistics include **95% bootstrap CI** (500 resamples).

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/simulation/montecarlo` | Single disruption/strategy simulation |
| `POST` | `/api/simulation/scenarios` | Full 12-scenario comparison matrix with per-disruption improvement analysis |

**Additional request fields:**

| Field | Default | Range |
|---|---|---|
| `n_trials` | 500 | 50–2000 |
| `disruption_type` | `random_disruption` | `random_disruption`, `targeted_attack`, `cascading` |
| `recovery_strategy` | `optimized` | `optimized`, `highest_risk_first`, `lowest_cost_first`, `random` |

---

## 16. Module 5 — Performance Evaluation

**File:** `backend/app/evaluation.py`

### Methodology

200 paired trials. Each trial uses the **same disruption mechanism as Module 4** (historical_failure_rate with floor), so Modules 4 and 5 results are directly comparable on the same ground truth.

### Metrics per strategy

| Metric | Description |
|---|---|
| `mean_risk_reduction` | Mean of Σ risk × priority × 100 across trials |
| `risk_reduction_ci_lower/upper_95` | 95% bootstrap CI |
| `mean_efficiency` | Mean of risk_reduction / cost |
| `efficiency_ci_lower/upper_95` | 95% bootstrap CI |
| `mean_cost` | Average budget spent |
| `budget_utilization` | mean_cost / budget |
| `rank_risk_reduction` | 1 = best across all four strategies |
| `rank_efficiency` | 1 = best across all four strategies |

### Paired tests (optimized vs. each baseline)

| Output | Description |
|---|---|
| `mean_improvement` | Mean per-trial risk reduction gain |
| `improvement_ci_lower/upper_95` | 95% bootstrap CI on improvement |
| `t_statistic` | Paired t-test statistic |
| `p_value` | Two-sided p-value |
| `significant_at_0.05` | True if p < 0.05 |
| `optimized_wins` | Trials where optimized beats this baseline |
| `optimized_losses` | Trials where optimized is beaten |
| `win_rate` | optimized_wins / n_trials |

The `summary.verdict` field explicitly states whether ILP improvement is statistically significant across all baselines.

### Endpoint

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/evaluation/compare` | 200-trial paired comparison |

---

## 17. API Reference

The interactive Swagger UI is at <http://localhost:8000/docs>. All 16 endpoints are verified working.

### Core endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status":"healthy","service":"recovery-optimization"}` |
| `POST` | `/api/analyze` | Full pipeline — multigraph, risk scoring, balanced ILP plan, persist, return |
| `POST` | `/api/analyze/save` | Same as analyze with a caller-provided run name |
| `GET` | `/api/runs?limit=20` | List recent runs (limit clamped 1–100), newest first, includes `created_at` |
| `GET` | `/api/runs/{run_id}` | Full run record including result blob and `created_at` |

### Module endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/prediction/model` | Evaluation metrics, baseline comparison, feature importances, honest framing |
| `POST` | `/api/prediction/predict` | Per-node risk score and predicted-failure flag |
| `POST` | `/api/infrastructure/analyze` | Centrality, bottlenecks (capacity-weighted cut), resilience, cascade |
| `POST` | `/api/infrastructure/cascade` | Custom cascade from caller-specified seed nodes |
| `POST` | `/api/optimization/multi-objective` | Four named plans with min-risk floor + Pareto sweep |
| `POST` | `/api/simulation/montecarlo` | Monte Carlo simulation with 95% CI |
| `POST` | `/api/simulation/scenarios` | 12-scenario comparison matrix with improvement analysis |
| `POST` | `/api/evaluation/compare` | 200-trial paired comparison with t-tests, CIs, win/loss counts |

### Dataset endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/datasets/status` | Check which datasets are available on disk |
| `GET` | `/api/datasets/rts-gmlc` | RTS-GMLC 73-node, 120-edge graph ready to POST to any analysis endpoint |
| `GET` | `/api/datasets/grid2op-case14` | Grid2Op IEEE case-14 14-node, 15-edge graph |

### Request body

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

Duplicate node IDs or edges referencing unknown nodes return HTTP `422`. Parallel edges (same source and target) are accepted and preserved as separate circuits.

---

## 18. Run Tests

```bash
cd backend
python -m pytest -v
```

**39 tests, 3 files, all passing.**

| File | Tests | Coverage |
|---|---|---|
| `tests/test_api.py` | 4 | Health check; graph analysis; duplicate node ID rejection (422); unknown edge node rejection (422) |
| `tests/test_modules.py` | 28 | Prediction (honest framing, baselines, 6-feature consistency, bounded probabilities, RTS-GMLC data); Infrastructure (bidirectional edges, parallel circuits, known-graph min-cut 30 MW, cascade `model_note`); Optimization (non-empty plans, solver status, relative reduction, zero-budget infeasibility); Simulation (random/targeted/cascading, zero-failure-rate floor, 95% CI, ILP flag); Evaluation (identical scenarios, paired tests, CI, verdict); Datasets (status, 73 nodes, 14 nodes) |
| `tests/test_persistence.py` | 7 | Run creation, retrieval by ID, list appearance, newest-first ordering, `created_at` present, 404 for missing run, required result fields |

Each persistence test gets a fresh in-memory SQLite database via a function-scoped pytest fixture (defined in `tests/conftest.py`), with `get_db` overridden and restored after each test.

---

## 19. Project Layout

```text
.
├── .env.example                    # Environment variable template
├── .gitattributes                  # Git LFS: *.zip, *.tar.bz2, *.tar.gz, *.gz
├── .gitignore
├── docker-compose.yml              # MySQL + backend + frontend, health check
├── README.md
│
├── datasets/
│   ├── RTS-GMLC/
│   │   └── RTS-GMLC-master.zip               (Git LFS, 80 MB)
│   ├── RTS-GMLC-extracted/                   (209 files, 208 MB)
│   │   └── RTS-GMLC-master/RTS_Data/SourceData/
│   │       ├── bus.csv                        ← 73 buses
│   │       ├── branch.csv                     ← 120 transmission lines
│   │       └── gen.csv                        ← 158 generators (FOR, MTTR, MTTF)
│   ├── Grid2Op/
│   │   ├── grid2op-datasets-master.zip        (Git LFS, 7 MB)
│   │   └── l2rpn_case14_sandbox.tar.bz2       (Git LFS, 280 MB)
│   ├── Grid2Op-extracted/                     (34 files, 7.75 MB)
│   │   └── grid2op-datasets-master/updates/
│   │       └── l2rpn_case14_sandbox_grid.json  ← used by data_ingestion.py
│   ├── NetworkRepository/
│   │   └── karate.zip                         (Git LFS — not used by any module)
│   └── SNAP/
│       ├── email-Eu-core.txt.gz               (Git LFS — not used by any module)
│       ├── email-Eu-core-department-labels.txt.gz  (Git LFS — not used)
│       └── facebook.tar.gz                    (Git LFS — not used by any module)
│
├── backend/
│   ├── Dockerfile                  # python:3.12-slim, uvicorn on port 8000
│   ├── alembic.ini                 # Alembic config — URL set by env.py at runtime
│   ├── pytest.ini                  # pythonpath = . for test discovery
│   ├── requirements.txt            # 15 pinned dependencies
│   ├── recovery.db                 # SQLite (local dev, gitignored)
│   ├── schema_reference.sql        # Reference-only early schema design (not used by app)
│   │
│   ├── app/
│   │   ├── __init__.py
│   │   ├── database.py             # Engine, SessionLocal, get_db dependency
│   │   ├── models.py               # AnalysisRun (id, name, status, score, result, created_at)
│   │   ├── main.py                 # FastAPI app — all 16 routes, _build_graph (MultiGraph)
│   │   ├── data_ingestion.py       # RTS-GMLC loader, Grid2Op loader, scenario generator
│   │   ├── prediction.py           # Module 1: scenario-trained RF + GB ensemble
│   │   ├── infrastructure.py       # Module 2: centrality, Dinitz min-cut, cascade model
│   │   ├── optimization.py         # Module 3: multi-objective ILP with risk floor
│   │   ├── simulation.py           # Module 4: Monte Carlo, real ILP, identical scenarios
│   │   └── evaluation.py           # Module 5: paired t-tests, 95% CI, win/loss counts
│   │
│   ├── migrations/
│   │   ├── env.py                  # Reads DATABASE_URL, imports Base.metadata
│   │   ├── script.py.mako
│   │   └── versions/
│   │       ├── 7998e690f8f8_initial_schema.py
│   │       └── 3b3ef62e9fd4_add_created_at_to_analysis_runs.py
│   │
│   └── tests/
│       ├── conftest.py             # Scoped in-memory SQLite fixture for persistence tests
│       ├── test_api.py             # 4 core API tests
│       ├── test_modules.py         # 28 algorithm-correctness tests
│       └── test_persistence.py     # 7 database persistence tests
│
└── frontend/
    ├── Dockerfile                  # node:20-alpine build → nginx:1.27-alpine serve
    ├── index.html
    ├── nginx.conf                  # SPA fallback + /api proxy to backend:8000
    ├── package.json                # React 19.1.0, Vite 6.3.5, no component libraries
    ├── vite.config.js              # Dev proxy: /api and /health → localhost:8000
    └── src/
        ├── main.jsx                # Single App component — 8 views, all state
        └── styles.css              # Custom design system, no CSS framework
```

---

## 20. Troubleshooting

**Frontend loads but API calls return errors.**
Check the backend is running: `curl http://localhost:8000/health` should return `{"status":"healthy"}`. Check for a conflicting process on port 8000:
- Windows: `netstat -ano | findstr ":8000"` then `Stop-Process -Id <PID> -Force`
- macOS/Linux: `lsof -i :8000` then `kill <PID>`

**Old backend version still running after code changes.**
A previous uvicorn process may still be alive (from a prior session). Kill it and restart.

**Backend crashes on Docker cold start.**
The Compose file includes a MySQL health check (10 retries, 10 s interval, 30 s start period). If MySQL is slow on your machine, increase `start_period` in `docker-compose.yml`.

**Database connection error (local MySQL).**
Check `DATABASE_URL` matches the MySQL server's host, port, database, and credentials. Use `127.0.0.1` from your host machine — `mysql` only resolves inside the Compose network.

**`alembic upgrade head` fails with "table already exists".**
The initial migration checks for the table's existence before creating it. If it still fails, check the Alembic version table: `sqlite3 recovery.db "SELECT * FROM alembic_version;"` — if it's empty, run `alembic stamp 7998e690f8f8` to mark the initial migration as applied, then `alembic upgrade head` again.

**`alembic upgrade head` fails with "Cannot add NOT NULL column".**
This occurs when adding `created_at` to an existing SQLite database. The migration adds the column as `nullable=True` and backfills existing rows. If the error persists, delete `recovery.db` and restart the backend to recreate it from scratch (data loss — only do this in development).

**`npm ci` fails.**
Ensure Node.js ≥ 20 is installed and that `frontend/package-lock.json` is present. If the lockfile is missing, run `npm install` once to regenerate it, then commit it.

**Git LFS files show as text pointers instead of real files.**
Run `git lfs install` once per machine, then `git lfs pull` to download the actual binaries.

**LF will be replaced by CRLF warnings during `git add`.**
Informational only on Windows. The commit and push will succeed.

**Prediction model startup — degenerate class balance warning.**
If the group split produces a single-class test set, the model falls back to a stratified split and logs a note in `split_method`. Check `GET /api/prediction/model` to see which split was used.
