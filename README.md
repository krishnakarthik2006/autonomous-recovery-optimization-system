# Autonomous Recovery and Optimization System

A prototype dashboard and API for assessing a system graph, estimating node risk, and creating a budget-constrained recovery plan. The project includes a React frontend, a FastAPI backend, and SQLAlchemy persistence with SQLite for local development or MySQL for containerized use.

> **Prototype notice:** The analysis operates on the graph submitted in each request. Its logistic-regression labels are derived from rules in the API, not from a separately trained historical model. Recovery recommendations are informational: the application does not execute infrastructure changes.

## Features

- View a sample system's capacity utilization and overall analysis results.
- Edit the sample nodes' names, capacities, demands, and recovery priorities in the **Topology** view.
- Set a recovery budget and ask the API to analyze the current graph.
- Review estimated node risks, critical nodes, suggested actions, and a budget-constrained recovery plan.
- Browse and reopen saved analyses in **History**.
- Inspect and call the HTTP API through FastAPI's generated Swagger UI.

The frontend starts with a built-in four-node example graph (`gateway`, `auth`, `database`, and `workers`). The prototype currently lets you edit nodes in the UI; the graph's edges are part of the sample input and are not edited there.

## Technology

- **Frontend:** React 19, Vite 6
- **Backend:** Python, FastAPI, Pydantic, SQLAlchemy
- **Database:** SQLite by default; MySQL 8.4 in Docker Compose
- **Analysis:** NetworkX betweenness centrality, scikit-learn logistic regression, PuLP optimization, NumPy
- **Tests:** pytest and FastAPI's `TestClient`

## Requirements

For running the frontend and backend directly:

- Python 3.12 is recommended (the backend Docker image uses Python 3.12).
- Node.js 20 or newer and npm.

For the containerized setup, install Docker Desktop (or Docker Engine) with the Compose plugin.

## Run locally

Run the backend and frontend in separate terminals from the repository root.

### 1. Backend

Create and activate a virtual environment, then install the backend dependencies.

**Windows PowerShell:**

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

If PowerShell blocks activation, use the virtual environment's interpreter directly instead:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**macOS/Linux:**

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Unless `DATABASE_URL` is set, the backend uses SQLite at `backend/recovery.db` when started from the `backend` directory. On startup, SQLAlchemy creates the `analysis_runs` table if it does not exist.

### 2. Frontend

In another terminal:

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

The same commands work in macOS/Linux shells. `npm ci` installs the versions recorded in `frontend/package-lock.json`.

Open the frontend at <http://localhost:5173>. During development, Vite proxies `/api` and `/health` requests to the backend at `http://localhost:8000`.

## Run with Docker Compose

From the repository root, build and start the frontend, backend, and MySQL services:

```bash
docker compose up --build
```

Then open:

- Frontend: <http://localhost:5173>
- Backend API: <http://localhost:8000>
- API documentation: <http://localhost:8000/docs>
- MySQL: `localhost:3306`

The Compose configuration creates a database named `recovery` and a MySQL user named `recovery`; it configures the backend to connect to the MySQL service using the internal Compose hostname `mysql`. The passwords in `docker-compose.yml` are development defaults only. Replace them and use a secrets mechanism before using this setup outside a local prototype environment.

To stop the Compose services, press `Ctrl+C` in the terminal running Compose. To run them in the background, use `docker compose up --build -d`; view logs with `docker compose logs -f`, and stop the services with `docker compose down`.

## Database configuration

The backend reads `DATABASE_URL` from its environment. With no value configured, it falls back to SQLite. To use a separately running MySQL server, configure the URL in the backend process environment:

```text
mysql+pymysql://<user>:<password>@<host>:3306/<database>
```

For example, the Compose backend uses the equivalent of:

```text
mysql+pymysql://recovery:recovery@mysql:3306/recovery
```

Use `mysql` as the hostname only from another service in the same Compose network. For a backend running directly on your computer, use the MySQL server's host address (often `127.0.0.1` for a local server with port `3306` published). Do not commit real credentials to the repository.

The current SQLAlchemy model is `analysis_runs`:

| Column | Type | Description |
| --- | --- | --- |
| `id` | Integer primary key | Unique analysis run identifier |
| `name` | String (up to 128 characters) | Run name |
| `status` | String (up to 32 characters) | Run status; currently `completed` |
| `score` | Float | Average risk score |
| `result` | JSON | Full analysis response |

Tables are currently created from SQLAlchemy metadata at application startup. No database migration tool is configured.

## How analysis works

For every submitted node, the API derives utilization as `demand / capacity`; when capacity is zero, utilization is treated as `1.0`. It builds a directed graph from the supplied edges and computes betweenness centrality using edge `cost` as the weight.

Risk scoring uses node utilization, centrality, and recovery priority:

1. The API derives a binary label from the rules `utilization > 0.85` or `centrality > 0.1`.
2. If the graph contains both label classes, a logistic-regression model estimates risk probabilities from the nodes in that request.
3. If all nodes have the same label, the API uses a bounded fallback score based on utilization and centrality.
4. Nodes with a risk score of at least `0.5` are marked critical. Suggested actions depend on whether risk is above `0.7`.
5. PuLP selects a subset of nodes to maximize the risk/priority objective while keeping estimated recovery cost within the submitted budget. A node's estimated cost is `max(1, demand)`.
6. The API persists the result and returns its `run_id`.

These are prototype heuristics, not an externally validated production risk model. Scores depend on the input graph and the rule-generated labels; they should not be treated as calibrated operational probabilities.

## API reference

The interactive API reference is available at <http://localhost:8000/docs> when the backend is running.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `POST` | `/api/analyze` | Analyze a graph, save the run, and return the analysis |
| `POST` | `/api/analyze/save` | Analyze and assign a caller-provided run name |
| `GET` | `/api/runs?limit=20` | List recent runs (limit is bounded to 1–100) |
| `GET` | `/api/runs/{run_id}` | Retrieve a saved run and its full result |

### Analyze request example

```json
{
  "budget": 40,
  "graph": {
    "nodes": [
      {
        "id": "gateway",
        "capacity": 100,
        "demand": 95,
        "recovery_priority": 0.9
      },
      {
        "id": "database",
        "capacity": 80,
        "demand": 70,
        "recovery_priority": 0.8
      }
    ],
    "edges": [
      {
        "source": "gateway",
        "target": "database",
        "capacity": 80,
        "cost": 1
      }
    ]
  }
}
```

Each node requires a unique `id` and non-negative `capacity` and `demand`; `recovery_priority` defaults to `0.5` and must be between `0` and `1`. Each edge must reference existing node IDs and have non-negative `capacity` and `cost`; `cost` defaults to `1`. The analysis `budget` defaults to `100` and must be non-negative. Invalid graph references and duplicate node IDs return HTTP `422`.

The response includes `risk_score`, `critical_nodes`, `recommended_actions`, `recovery_plan`, `network`, and `run_id`. Each successful analysis is saved as a completed run.

## Run tests

From the `backend` directory, with the backend dependencies installed:

```bash
python -m pytest
```

The tests cover the health check, graph analysis, duplicate node ID validation, and rejection of edges that reference missing nodes.

## Project layout

```text
.
├── backend/
│   ├── app/
│   │   ├── database.py       # Database engine and session dependency
│   │   ├── main.py           # FastAPI routes and graph analysis
│   │   └── models.py         # SQLAlchemy analysis-run model
│   ├── tests/
│   │   └── test_api.py       # API tests
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── main.jsx          # React dashboard and sample graph
│   │   └── styles.css
│   ├── package.json
│   └── vite.config.js
└── docker-compose.yml
```

## Troubleshooting

- **Frontend loads but API calls fail:** Confirm the backend is running at `http://localhost:8000` and check `http://localhost:8000/health`.
- **Database connection error:** Confirm the MySQL server is running, the database/user/credentials match `DATABASE_URL`, and port `3306` is reachable. From the Compose backend, the hostname is `mysql`; from your host machine, it is typically `127.0.0.1`.
- **Port already in use:** Stop the other process using port `5173`, `8000`, or `3306`, or change the corresponding service configuration.
- **MySQL table is missing:** Start the backend successfully; it calls `Base.metadata.create_all()` during application startup.
