"""
PropVal Analytics — DAG 2: Scheduled Batch Inference & Monitoring Summary
=========================================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Operationally independent Airflow DAG running every six hours (0 */6 * * *).
Validates champion artifacts and incoming scoring CSV, executes batch
inference, and fans out into prediction export and monitoring stats tasks.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

try:
    from airflow.sdk import TriggerRule, dag, task
except ImportError:  # Fallback for Airflow 2.x environments
    from airflow.decorators import dag, task
    from airflow.utils.trigger_rule import TriggerRule

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(os.getenv("AIRFLOW_HOME", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
STAGING_DIR = ARTIFACTS_DIR / "staging"


@dag(
    dag_id="batch_scoring_pipeline",
    description="Scheduled batch valuation scoring and monitoring stats summary",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["mlops", "batch-inference", "monitoring"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> Dict[str, str]:
        """Pre-flight guard verifying champion artifacts and incoming scoring schema."""
        model_path = CHAMPION_DIR / "model.joblib"
        metrics_path = CHAMPION_DIR / "metrics.json"
        scoring_path = DATA_DIR / "incoming_scoring.csv"

        for required_path in (model_path, metrics_path, scoring_path):
            if not required_path.exists():
                raise FileNotFoundError(
                    f"Pre-flight check failed: missing required file '{required_path}'."
                )

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        df_scoring = pd.read_csv(scoring_path)
        validate_dataframe(df_scoring, require_target=False)

        logger.info(
            "Pre-flight check passed: %d scoring rows, champion v%s",
            len(df_scoring),
            metrics.get("model_version", "unknown"),
        )
        return {
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "scoring_path": str(scoring_path),
            "model_version": str(metrics.get("model_version", "unknown")),
        }

    @task
    def run_batch_inference(preflight: Dict[str, str], **context: Any) -> Dict[str, str]:
        """Load active champion model and generate predictions for incoming_scoring.csv."""
        model = joblib.load(preflight["model_path"])
        df_scoring = pd.read_csv(preflight["scoring_path"])
        X_score = df_scoring[FEATURE_COLUMNS]

        preds = model.predict(X_score)
        scored_df = df_scoring.copy()
        scored_df["predicted_median_value"] = np.round(preds, 4)
        scored_df["model_version"] = preflight["model_version"]

        raw_run_id = str(context.get("run_id", datetime.now(timezone.utc).isoformat()))
        safe_run_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_run_id)

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        staged_preds_path = STAGING_DIR / f"staged_batch_{safe_run_id}.csv"
        scored_df.to_csv(staged_preds_path, index=False)

        logger.info(
            "Generated %d batch predictions using champion v%s -> %s",
            len(scored_df),
            preflight["model_version"],
            staged_preds_path,
        )
        return {
            "staged_predictions_path": str(staged_preds_path),
            "model_version": preflight["model_version"],
            "safe_run_id": safe_run_id,
        }

    @task
    def save_batch_predictions(inference_meta: Dict[str, str]) -> str:
        """Write timestamped batch predictions to artifacts/predictions/batch_<run_id>.csv."""
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = PREDICTIONS_DIR / f"batch_{inference_meta['safe_run_id']}.csv"

        df_preds = pd.read_csv(inference_meta["staged_predictions_path"])
        df_preds.to_csv(out_path, index=False)
        logger.info("Saved batch predictions (%d rows) to %s", len(df_preds), out_path)
        return str(out_path)

    @task
    def compute_monitoring_stats(inference_meta: Dict[str, str]) -> str:
        """Compute batch prediction monitoring stats and save artifacts/batch_stats.json."""
        df_preds = pd.read_csv(inference_meta["staged_predictions_path"])
        preds = df_preds["predicted_median_value"].astype(float)

        extreme_count = int(((preds < 0.5) | (preds > 5.0)).sum())
        stats_payload = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": extreme_count,
            "model_version": inference_meta["model_version"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        stats_path = ARTIFACTS_DIR / "batch_stats.json"
        stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")
        logger.info("Saved batch monitoring stats to %s: %s", stats_path, stats_payload)
        return str(stats_path)

    preflight_info = check_inputs_and_model()
    inference_res = run_batch_inference(preflight_info)
    save_batch_predictions(inference_res)
    compute_monitoring_stats(inference_res)


batch_scoring_pipeline()
