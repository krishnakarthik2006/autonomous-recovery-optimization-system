# autonomous-recovery-optimization-system
An autonomous recovery and optimization system with React, FastAPI, MySQL, machine learning, graph algorithms, and optimization.

## Stack

- React.js frontend
- FastAPI backend
- SQLAlchemy with MySQL (SQLite fallback for local development)
- Scikit-learn, NetworkX, OR-Tools/PuLP, NumPy, SciPy
- Plotly visualization

## Quick start

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

API documentation is available at `http://localhost:8000/docs`.
