"""
PropVal Analytics — Automated FastAPI Endpoint Verification Client
==================================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Usage:
    python client/test_client.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import httpx

VALID_SAMPLES: List[Dict[str, float]] = [
    {
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.98412698,
        "AveBedrms": 1.02380952,
        "Population": 322.0,
        "AveOccup": 2.55555556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {
        "MedInc": 5.6431,
        "HouseAge": 52.0,
        "AveRooms": 5.81735160,
        "AveBedrms": 1.07305936,
        "Population": 558.0,
        "AveOccup": 2.54794521,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
    {
        "MedInc": 3.8462,
        "HouseAge": 52.0,
        "AveRooms": 6.28185328,
        "AveBedrms": 1.08108108,
        "Population": 565.0,
        "AveOccup": 2.18146718,
        "Latitude": 37.85,
        "Longitude": -122.25,
    },
]

INVALID_SAMPLE: Dict[str, float] = {
    "MedInc": -1.5,
    "HouseAge": 25.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 400.0,
    "AveOccup": 2.5,
    "Latitude": 37.85,
    "Longitude": -122.25,
}


def run_suite(base_url: str) -> int:
    base = base_url.rstrip("/")
    results: List[Tuple[str, str, int, float, bool, str]] = []

    def execute_check(
        name: str,
        method: str,
        path: str,
        expected_status: int,
        json_body: Any = None,
        validator: Callable[[Dict[str, Any]], bool] | None = None,
    ) -> None:
        url = f"{base}{path}"
        t0 = time.perf_counter()
        resp = client.request(method, url, json=json_body)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = resp.status_code == expected_status
        detail = ""
        try:
            body = resp.json()
            if ok and validator is not None and not validator(body):
                ok = False
                detail = f"Assertion failed on body: {body}"
            elif not ok:
                detail = str(body)
        except ValueError:
            if ok and validator is not None:
                ok = False
            detail = resp.text[:120]
        results.append((name, method, resp.status_code, latency_ms, ok, detail))

    with httpx.Client(timeout=20.0) as client:
        execute_check(
            "GET /health",
            "GET",
            "/health",
            200,
            validator=lambda b: b.get("status") == "ok" and b.get("model_loaded") is True,
        )
        execute_check(
            "GET /model/info",
            "GET",
            "/model/info",
            200,
            validator=lambda b: "model_version" in b and "r2" in b,
        )
        for idx, sample in enumerate(VALID_SAMPLES, start=1):
            execute_check(
                f"POST /predict (valid #{idx})",
                "POST",
                "/predict",
                200,
                json_body=sample,
                validator=lambda b: "predicted_median_value" in b and "model_version" in b,
            )
        execute_check(
            "POST /predict (invalid 422)",
            "POST",
            "/predict",
            422,
            json_body=INVALID_SAMPLE,
        )
        execute_check(
            "POST /predict/batch (3 records)",
            "POST",
            "/predict/batch",
            200,
            json_body={"records": VALID_SAMPLES},
            validator=lambda b: b.get("summary", {}).get("count") == 3,
        )
        execute_check(
            "GET /stats",
            "GET",
            "/stats",
            200,
            validator=lambda b: "total_predictions_served" in b and "mean_latency_ms" in b,
        )
        execute_check(
            "POST /model/reload",
            "POST",
            "/model/reload",
            200,
            validator=lambda b: b.get("status") == "reloaded",
        )

    print(f"\nPropVal FastAPI Verification Suite -> {base}")
    print("-" * 82)
    print(f"{'Check':<34} {'Method':<7} {'Status':<8} {'Latency (ms)':<14} {'Result'}")
    print("-" * 82)
    failures = 0
    for name, method, status, lat, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"{name:<34} {method:<7} {status:<8} {lat:<14.2f} {tag}")
        if detail and not ok:
            print(f"    -> {detail}")
    print("-" * 82)
    print(f"Summary: {len(results) - failures}/{len(results)} checks passed.\n")
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify PropVal FastAPI endpoints.")
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Target FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_suite(args.base_url))
