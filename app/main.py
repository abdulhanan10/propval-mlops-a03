"""
PropVal Analytics — FastAPI Inference Service
=============================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Exposes the six required endpoints:
  - GET  /health
  - POST /predict
  - POST /predict/batch
  - GET  /model/info
  - GET  /stats
  - POST /model/reload
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    BatchSummary,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    ModelReloadResponse,
    PredictResponse,
    StatsResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("propval.api")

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


def _get_config() -> Dict[str, str]:
    return {
        "model_path": os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"),
        "metadata_path": os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"),
        "batch_stats_path": os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"),
        "prediction_log_path": os.getenv(
            "PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"
        ),
        "inference_mode": os.getenv("INFERENCE_MODE", "local").strip().lower(),
        "sagemaker_endpoint_name": os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip(),
        "aws_region": os.getenv("AWS_REGION", "us-east-1").strip(),
    }


class ModelRegistryState:
    """Thread-safe container holding the active model, metadata, and optional SageMaker client."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}
        self.sagemaker_client: Any = None
        self.inference_mode: str = "local"
        self.sagemaker_endpoint_name: str = ""

    def load_from_disk(self) -> None:
        cfg = _get_config()
        self.inference_mode = cfg["inference_mode"]
        self.sagemaker_endpoint_name = cfg["sagemaker_endpoint_name"]

        model_path = Path(cfg["model_path"])
        metadata_path = Path(cfg["metadata_path"])

        if not metadata_path.exists():
            logger.error("Champion metadata file missing at '%s'", metadata_path)
            raise FileNotFoundError(f"Champion metadata not found: {metadata_path}")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        if self.inference_mode == "sagemaker":
            if not self.sagemaker_endpoint_name:
                raise RuntimeError(
                    "INFERENCE_MODE=sagemaker requires SAGEMAKER_ENDPOINT_NAME."
                )
            import boto3

            self.sagemaker_client = boto3.client(
                "sagemaker-runtime", region_name=cfg["aws_region"]
            )
            local_model = joblib.load(model_path) if model_path.exists() else None
            with self.lock:
                self.model = local_model
                self.metadata = metadata
            logger.info(
                "Initialized SageMaker inference mode (endpoint='%s', region='%s', metadata v%s)",
                self.sagemaker_endpoint_name,
                cfg["aws_region"],
                metadata.get("model_version"),
            )
            return

        if not model_path.exists():
            logger.error("Champion model artifact missing at '%s'", model_path)
            raise FileNotFoundError(f"Champion model artifact not found: {model_path}")

        loaded_model = joblib.load(model_path)
        with self.lock:
            self.model = loaded_model
            self.metadata = metadata
        logger.info(
            "Loaded local champion model v%s (%s) from '%s'",
            metadata.get("model_version"),
            metadata.get("model_family"),
            model_path,
        )


state = ModelRegistryState()
_log_lock = threading.Lock()


def _append_audit_log(entry: Dict[str, Any], log_path: str) -> None:
    """Append a single JSONL audit record asynchronously."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry) + "\n"
    with _log_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def _predict_records(records: List[HousingFeatures]) -> tuple[List[float], str]:
    """Execute inference either locally or via Amazon SageMaker Serverless Endpoint."""
    rows = [r.model_dump() for r in records]

    with state.lock:
        mode = state.inference_mode
        model = state.model
        sm_client = state.sagemaker_client
        endpoint_name = state.sagemaker_endpoint_name

    if mode == "sagemaker":
        if sm_client is None or not endpoint_name:
            raise HTTPException(
                status_code=503, detail="SageMaker runtime client is not configured."
            )
        payload = json.dumps({"instances": rows})
        response = sm_client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=payload.encode("utf-8"),
        )
        raw_body = response["Body"].read().decode("utf-8")
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict) and "predictions" in parsed:
            preds = [round(float(v), 4) for v in parsed["predictions"]]
        elif isinstance(parsed, list):
            preds = [round(float(v), 4) for v in parsed]
        else:
            preds = [round(float(parsed), 4)]
        return preds, "sagemaker"

    if model is None:
        raise HTTPException(status_code=503, detail="Local champion model is not loaded.")

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    preds = [round(float(v), 4) for v in model.predict(df)]
    return preds, "local"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Fail fast on startup if champion model or metadata is unavailable."""
    state.load_from_disk()
    yield


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    description="Production MLOps serving API for California Housing valuation.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    with state.lock:
        loaded = (
            state.model is not None
            if state.inference_mode == "local"
            else state.sagemaker_client is not None
        )
        version = str(state.metadata.get("model_version", "unknown"))
    return HealthResponse(status="ok", model_loaded=loaded, model_version=version)


@app.post("/predict", response_model=PredictResponse)
def predict(
    payload: HousingFeatures,
    background_tasks: BackgroundTasks,
) -> PredictResponse:
    t0 = time.perf_counter()
    preds, source = _predict_records([payload])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))

    predicted_val = preds[0]
    cfg = _get_config()
    background_tasks.add_task(
        _append_audit_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict",
            "model_version": version,
            "latency_ms": latency_ms,
            "predicted_median_value": predicted_val,
            "inference_source": source,
        },
        cfg["prediction_log_path"],
    )

    return PredictResponse(
        predicted_median_value=predicted_val,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(
    payload: BatchPredictRequest,
    background_tasks: BackgroundTasks,
) -> BatchPredictResponse:
    t0 = time.perf_counter()
    preds, source = _predict_records(payload.records)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with state.lock:
        version = str(state.metadata.get("model_version", "unknown"))

    summary = BatchSummary(
        count=len(preds),
        mean=round(sum(preds) / len(preds), 4),
        min=round(min(preds), 4),
        max=round(max(preds), 4),
    )

    cfg = _get_config()
    background_tasks.add_task(
        _append_audit_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict/batch",
            "model_version": version,
            "latency_ms": latency_ms,
            "batch_size": len(preds),
            "inference_source": source,
        },
        cfg["prediction_log_path"],
    )

    return BatchPredictResponse(
        predictions=preds,
        summary=summary,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    with state.lock:
        meta = dict(state.metadata)

    if not meta:
        raise HTTPException(status_code=503, detail="Champion metadata not loaded.")

    return ModelInfoResponse(
        model_version=str(meta.get("model_version", "unknown")),
        model_family=str(meta.get("model_family", "unknown")),
        feature_names=list(meta.get("feature_names", FEATURE_COLUMNS)),
        rmse=float(meta.get("rmse", 0.0)),
        mae=float(meta.get("mae", 0.0)),
        r2=float(meta.get("r2", 0.0)),
        promoted_at=str(meta.get("promoted_at") or meta.get("trained_at") or ""),
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    cfg = _get_config()
    log_path = Path(cfg["prediction_log_path"])
    batch_stats_path = Path(cfg["batch_stats_path"])

    total_served = 0
    latencies: List[float] = []

    if log_path.exists():
        with _log_lock:
            lines = log_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                total_served += int(rec.get("batch_size", 1))
                if "latency_ms" in rec:
                    latencies.append(float(rec["latency_ms"]))
            except json.JSONDecodeError:
                continue

    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    batch_stats = None
    if batch_stats_path.exists():
        try:
            batch_stats = json.loads(batch_stats_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            batch_stats = None

    return StatsResponse(
        total_predictions_served=total_served,
        mean_latency_ms=mean_latency,
        batch_stats=batch_stats,
    )


@app.post("/model/reload", response_model=ModelReloadResponse)
def model_reload() -> ModelReloadResponse:
    with state.lock:
        previous_version = str(state.metadata.get("model_version", "unknown"))

    try:
        state.load_from_disk()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc

    with state.lock:
        new_version = str(state.metadata.get("model_version", "unknown"))
        family = str(state.metadata.get("model_family", "unknown"))

    return ModelReloadResponse(
        status="reloaded",
        previous_model_version=previous_version,
        new_model_version=new_version,
        model_family=family,
    )
