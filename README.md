## EPL Model API

FastAPI backend that wraps the serialized XGBoost model contained in `model.joblib`. The service exposes health and prediction endpoints and is pre-configured for deployment on Render.

### Local Development

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### API Endpoints

- `GET /health` – basic readiness check.
- `POST /predict` – accepts a JSON payload with a `features` object that must contain each of the model features (`day_code`, `team_code`, ..., `matches_played_gap`). Returns the predicted class (`0`, `1`, or `2`) plus per-class probabilities.

Example request:

```json
{
  "features": {
    "day_code": 1,
    "team_code": 17,
    "opponent_code": 3,
    "...": 0.0,
    "matches_played_gap": -1.0
  }
}
```

### Deployment on Render

1. Push this repository to a GitHub project.
2. In Render, select **New Web Service** and connect the repo.
3. Render reads `render.yaml` to build and serve the API with `uvicorn`.

The service requires no additional environment variables; keep `model.joblib` at the repository root so it can be loaded on start-up.

