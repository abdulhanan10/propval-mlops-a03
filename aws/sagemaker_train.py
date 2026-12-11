"""
PropVal Analytics — Amazon SageMaker AI Training & Inference Entrypoint
=======================================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Implements SageMaker Script Mode hooks:
  - model_fn
  - input_fn
  - predict_fn
  - output_fn
and training entrypoint storing model.joblib in SM_MODEL_DIR.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def build_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "preprocessor",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.06,
                    max_depth=8,
                    min_samples_leaf=20,
                    l2_regularization=0.1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def model_fn(model_dir: str) -> Pipeline:
    """Load serialized model.joblib from SageMaker model directory."""
    model_path = Path(model_dir) / "model.joblib"
    return joblib.load(model_path)


def input_fn(request_body: str | bytes, request_content_type: str) -> pd.DataFrame:
    """Deserialize JSON payload into an ordered feature DataFrame."""
    if request_content_type != "application/json":
        raise ValueError(f"Unsupported content type: {request_content_type}")

    body = request_body.decode("utf-8") if isinstance(request_body, bytes) else request_body
    payload = json.loads(body)

    if isinstance(payload, dict) and "instances" in payload:
        records = payload["instances"]
    elif isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = [payload]
    else:
        raise ValueError("JSON input must be a feature dict, list of dicts, or {'instances': [...]}.")

    return pd.DataFrame(records, columns=FEATURE_COLUMNS)


def predict_fn(input_data: pd.DataFrame, model: Pipeline) -> List[float]:
    """Run regression inference using the loaded scikit-learn Pipeline."""
    preds = model.predict(input_data[FEATURE_COLUMNS])
    return [round(float(v), 4) for v in preds]


def output_fn(prediction: List[float], response_content_type: str) -> str:
    """Serialize predictions as JSON."""
    if response_content_type not in ("application/json", "*/*"):
        raise ValueError(f"Unsupported accept type: {response_content_type}")
    return json.dumps({"predictions": prediction})


def train(args: argparse.Namespace) -> None:
    train_dir = Path(args.train)
    csv_files = sorted(train_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No training CSV files found in '{train_dir}'.")

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    pipeline = build_pipeline(random_state=args.seed)
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    rmse = float(np.sqrt(mean_squared_error(y, preds)))
    mae = float(mean_absolute_error(y, preds))
    r2 = float(r2_score(y, preds))
    print(f"SageMaker training complete: rows={len(X)}, RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "model.joblib")

    metrics: Dict[str, Any] = {
        "model_family": "HistGradientBoostingRegressor",
        "train_rows": int(len(X)),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "random_state": args.seed,
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "artifacts/sagemaker")
    )
    parser.add_argument(
        "--train", type=str, default=os.environ.get("SM_CHANNEL_TRAINING", "data")
    )
    train(parser.parse_args())
