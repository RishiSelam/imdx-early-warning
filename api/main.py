
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "xgboost_pipeline.joblib"

FEATURES = [
    "size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
    "file_type",
    "protocol",
    "source",
    "region",
]

FN_COST = 20
FP_COST = 2
REVIEW_COST = 4

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="IMDX Early Warning API",
    description="Cost-sensitive file-transfer failure prediction.",
    version="1.0.0",
)


class TransferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    size_mb: float | None = Field(default=None, ge=0)
    hour_of_day: float | None = Field(default=None, ge=0, le=23)
    day_of_week: float | None = Field(default=None, ge=0, le=6)
    concurrent_jobs: float | None = Field(default=None, ge=0)
    queue_depth: float | None = Field(default=None, ge=0)
    dest_latency_ms: float | None = Field(default=None, ge=0)
    chunk_size_mb: float | None = Field(default=None, ge=0)
    quota_warning: float | None = Field(default=None, ge=0, le=1)

    file_type: str | None = None
    protocol: str | None = None
    source: str | None = None
    region: str | None = None


def make_decision(probability: float):
    success_cost = probability * FN_COST
    failure_cost = (1 - probability) * FP_COST
    review_cost = REVIEW_COST

    costs = {
        "success": success_cost,
        "failure": failure_cost,
        "review": review_cost,
    }

    decision = min(costs, key=costs.get)

    return decision, costs


@app.get("/")
def root():
    return {
        "project": "IMDX Early Warning System",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "model": "XGBoost",
    }


@app.post("/predict")
def predict(request: TransferRequest):
    try:
        payload = request.model_dump()
        input_df = pd.DataFrame([payload], columns=FEATURES)

        probability = float(model.predict_proba(input_df)[0][1])

        decision, costs = make_decision(probability)

        return {
            "failure_probability": round(probability, 6),
            "failure_probability_percent": round(probability * 100, 2),
            "decision": decision,
            "expected_costs": {
                key: round(value, 4)
                for key, value in costs.items()
            },
            "decision_threshold": round(
                FP_COST / (FN_COST + FP_COST), 6
            ),
            "review_available": decision == "review",
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal model error.",
        ) from None
