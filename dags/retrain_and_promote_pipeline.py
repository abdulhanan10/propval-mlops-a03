"""
PropVal Analytics — DAG 1: Automated Retraining & Champion-Challenger Promotion
===============================================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Automates periodic retraining on merged baseline + new batch data, trains two
candidate models in parallel (RandomForestRegressor and HistGradientBoostingRegressor),
evaluates both on the fixed holdout set, and promotes the best challenger only
when held-out R² >= 0.78 and improvement over the active champion is >= 0.005.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

try:
    from airflow.sdk import TriggerRule, dag, task
except ImportError:  # Fallback for Airflow 2.x environments
    from airflow.decorators import dag, task
    from airflow.utils.trigger_rule import TriggerRule

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from include.ml.train import train_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(os.getenv("AIRFLOW_HOME", Path(__file__).resolve().parents[1]))
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"
STAGING_DIR = ARTIFACTS_DIR / "staging"

MIN_PROMOTION_R2 = 0.78
MIN_R2_IMPROVEMENT = 0.005
RANDOM_STATE = 42


def _bump_major_version(version_str: str) -> str:
    """Increment the major semantic version (e.g. '1.0.0' -> '2.0.0')."""
    try:
        major = int(str(version_str).split(".")[0])
        return f"{major + 1}.0.0"
    except (ValueError, IndexError):
        return "2.0.0"


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Daily housing model retraining and champion-challenger promotion",
    schedule="@daily",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["mlops", "retraining", "champion-challenger"],
)
def retrain_and_promote_pipeline():
    @task
    def ingest_and_validate_data() -> str:
        """Merge baseline_train.csv and new_batch.csv, validate schema/nulls, and persist."""
        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        if not baseline_path.exists():
            raise FileNotFoundError(f"Missing baseline training file: {baseline_path}")
        if not new_batch_path.exists():
            raise FileNotFoundError(f"Missing new batch file: {new_batch_path}")

        df_base = pd.read_csv(baseline_path)
        df_new = pd.read_csv(new_batch_path)
        validate_dataframe(df_base, require_target=True)
        validate_dataframe(df_new, require_target=True)

        merged_df = pd.concat([df_base, df_new], ignore_index=True)
        expected_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        merged_df = merged_df[expected_cols]
        validate_dataframe(merged_df, require_target=True)

        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        merged_path = STAGING_DIR / "merged_train.csv"
        merged_df.to_csv(merged_path, index=False)

        logger.info(
            "Merged %d baseline + %d new rows = %d validated rows at %s",
            len(df_base),
            len(df_new),
            len(merged_df),
            merged_path,
        )
        return str(merged_path)

    @task
    def train_model_a_rf(train_csv_path: str) -> Dict[str, str]:
        """Train Candidate Model A: RandomForestRegressor Pipeline."""
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CANDIDATES_DIR / "model_a_rf.joblib"
        train_model(
            data_path=train_csv_path,
            output_path=out_path,
            model_name="random_forest",
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": "model_a",
            "model_name": "random_forest",
            "model_family": "RandomForestRegressor",
            "model_path": str(out_path),
        }

    @task
    def train_model_b_hgb(train_csv_path: str) -> Dict[str, str]:
        """Train Candidate Model B: HistGradientBoostingRegressor Pipeline."""
        CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CANDIDATES_DIR / "model_b_hgb.joblib"
        train_model(
            data_path=train_csv_path,
            output_path=out_path,
            model_name="hist_gb",
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": "model_b",
            "model_name": "hist_gb",
            "model_family": "HistGradientBoostingRegressor",
            "model_path": str(out_path),
        }

    @task
    def evaluate_candidate(candidate_info: Dict[str, str]) -> Dict[str, Any]:
        """Evaluate a trained candidate on eval_holdout.csv and return lightweight XCom summary."""
        eval_path = DATA_DIR / "eval_holdout.csv"
        if not eval_path.exists():
            raise FileNotFoundError(f"Missing holdout evaluation dataset: {eval_path}")

        metrics_out = CANDIDATES_DIR / f"{candidate_info['candidate_id']}_metrics.json"
        metrics = evaluate_model(
            model_path=candidate_info["model_path"],
            eval_path=eval_path,
            metrics_path=metrics_out,
            model_version="candidate",
            model_family=candidate_info["model_family"],
            random_state=RANDOM_STATE,
        )
        return {
            "candidate_id": candidate_info["candidate_id"],
            "model_family": candidate_info["model_family"],
            "model_path": candidate_info["model_path"],
            "metrics_path": str(metrics_out),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "eval_rows": metrics["eval_rows"],
        }

    @task.branch
    def select_champion_or_challenger(
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
    ) -> str:
        """Compare best challenger against current champion and route branch."""
        best = eval_a if eval_a["r2"] >= eval_b["r2"] else eval_b

        champion_metrics_path = CHAMPION_DIR / "metrics.json"
        if champion_metrics_path.exists():
            current_metrics = json.loads(
                champion_metrics_path.read_text(encoding="utf-8")
            )
            current_r2 = float(current_metrics.get("r2", 0.0))
            current_version = str(current_metrics.get("model_version", "1.0.0"))
        else:
            current_r2 = 0.0
            current_version = "0.0.0"

        delta_r2 = best["r2"] - current_r2
        logger.info(
            "Champion v%s R²=%.4f | Best Challenger (%s) R²=%.4f | ΔR²=%.4f",
            current_version,
            current_r2,
            best["model_family"],
            best["r2"],
            delta_r2,
        )

        if best["r2"] >= MIN_PROMOTION_R2 and delta_r2 >= MIN_R2_IMPROVEMENT:
            return "promote_challenger"
        return "keep_current_champion"

    @task
    def promote_challenger(
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Archive current champion and promote winning challenger to artifacts/champion/."""
        best = eval_a if eval_a["r2"] >= eval_b["r2"] else eval_b

        CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
        champ_model_path = CHAMPION_DIR / "model.joblib"
        champ_metrics_path = CHAMPION_DIR / "metrics.json"

        old_version = "0.0.0"
        if champ_metrics_path.exists():
            old_meta = json.loads(champ_metrics_path.read_text(encoding="utf-8"))
            old_version = str(old_meta.get("model_version", "1.0.0"))

            version_archive_dir = ARCHIVE_DIR / f"v{old_version}"
            version_archive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(champ_metrics_path, version_archive_dir / "metrics.json")
            if champ_model_path.exists():
                shutil.copyfile(champ_model_path, version_archive_dir / "model.joblib")
            logger.info("Archived previous champion v%s to %s", old_version, version_archive_dir)

        new_version = _bump_major_version(old_version)
        shutil.copyfile(best["model_path"], champ_model_path)

        now_iso = datetime.now(timezone.utc).isoformat()
        promoted_metadata = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "r2": best["r2"],
            "random_state": RANDOM_STATE,
            "trained_at": now_iso,
            "promoted_at": now_iso,
            "previous_version": old_version,
        }
        champ_metrics_path.write_text(
            json.dumps(promoted_metadata, indent=2), encoding="utf-8"
        )
        logger.info(
            "Promoted %s as Champion v%s (R²=%.4f, RMSE=%.4f, MAE=%.4f)",
            best["model_family"],
            new_version,
            best["r2"],
            best["rmse"],
            best["mae"],
        )
        return {
            "decision": "promoted",
            "new_version": new_version,
            "model_family": best["model_family"],
            "r2": best["r2"],
        }

    @task
    def keep_current_champion(
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Log comparison metrics and keep existing champion untouched."""
        best = eval_a if eval_a["r2"] >= eval_b["r2"] else eval_b
        champ_metrics_path = CHAMPION_DIR / "metrics.json"
        current_meta = (
            json.loads(champ_metrics_path.read_text(encoding="utf-8"))
            if champ_metrics_path.exists()
            else {"model_version": "none", "r2": 0.0}
        )
        reason = (
            f"Best challenger ({best['model_family']}, R²={best['r2']:.4f}) did not "
            f"satisfy promotion gates (R² >= {MIN_PROMOTION_R2} and "
            f"ΔR² >= {MIN_R2_IMPROVEMENT} over v{current_meta.get('model_version')} "
            f"R²={current_meta.get('r2', 0.0):.4f})."
        )
        logger.info("Keeping current champion. %s", reason)
        return {
            "decision": "kept_champion",
            "champion_version": current_meta.get("model_version"),
            "reason": reason,
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Join task executing after promotion or keep branch."""
        champ_metrics_path = CHAMPION_DIR / "metrics.json"
        active_meta = (
            json.loads(champ_metrics_path.read_text(encoding="utf-8"))
            if champ_metrics_path.exists()
            else {}
        )
        summary = {
            "model_a": {
                "family": eval_a["model_family"],
                "rmse": eval_a["rmse"],
                "mae": eval_a["mae"],
                "r2": eval_a["r2"],
            },
            "model_b": {
                "family": eval_b["model_family"],
                "rmse": eval_b["rmse"],
                "mae": eval_b["mae"],
                "r2": eval_b["r2"],
            },
            "active_champion_version": active_meta.get("model_version", "unknown"),
            "active_champion_family": active_meta.get("model_family", "unknown"),
            "active_champion_r2": active_meta.get("r2", None),
        }
        logger.info("Pipeline Summary: %s", json.dumps(summary))
        return summary

    merged_csv = ingest_and_validate_data()
    cand_a = train_model_a_rf(merged_csv)
    cand_b = train_model_b_hgb(merged_csv)

    eval_a_res = evaluate_candidate.override(task_id="evaluate_model_a")(cand_a)
    eval_b_res = evaluate_candidate.override(task_id="evaluate_model_b")(cand_b)

    branch = select_champion_or_challenger(eval_a_res, eval_b_res)
    promoted = promote_challenger(eval_a_res, eval_b_res)
    kept = keep_current_champion(eval_a_res, eval_b_res)
    summary = log_pipeline_summary(eval_a_res, eval_b_res)

    branch >> [promoted, kept] >> summary


retrain_and_promote_pipeline()
