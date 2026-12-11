"""
PropVal Analytics — Pydantic v2 Request and Response Schemas
============================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HousingFeatures(BaseModel):
    """Single California Housing feature record with domain-range validation."""

    model_config = ConfigDict(extra="forbid")

    MedInc: float = Field(..., gt=0.0, le=50.0, description="Median income in block group (tens of thousands)")
    HouseAge: float = Field(..., ge=0.0, le=100.0, description="Median house age in block group")
    AveRooms: float = Field(..., gt=0.0, le=200.0, description="Average number of rooms per household")
    AveBedrms: float = Field(..., gt=0.0, le=50.0, description="Average number of bedrooms per household")
    Population: float = Field(..., gt=0.0, le=50000.0, description="Block group population")
    AveOccup: float = Field(..., gt=0.0, le=1500.0, description="Average number of household members")
    Latitude: float = Field(..., ge=32.0, le=42.5, description="Block group latitude (California)")
    Longitude: float = Field(..., ge=-125.0, le=-114.0, description="Block group longitude (California)")


class BatchPredictRequest(BaseModel):
    """Batch inference payload accepting between 1 and 50 housing records."""

    model_config = ConfigDict(extra="forbid")

    records: List[HousingFeatures] = Field(..., min_length=1, max_length=50)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class PredictResponse(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str


class ModelInfoResponse(BaseModel):
    model_version: str
    model_family: str
    feature_names: List[str]
    rmse: float
    mae: float
    r2: float
    promoted_at: str


class StatsResponse(BaseModel):
    total_predictions_served: int
    mean_latency_ms: float
    batch_stats: Optional[Dict[str, Any]] = None


class ModelReloadResponse(BaseModel):
    status: str
    previous_model_version: str
    new_model_version: str
    model_family: str
