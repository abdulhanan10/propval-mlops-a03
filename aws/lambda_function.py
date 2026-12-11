"""
PropVal Analytics — AWS Lambda Validation & EC2 FastAPI Proxy
=============================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Uses Python standard library only (urllib.request, json, os, time) so no
external dependency layer is required on Python 3.12 / 3.13 Lambda runtime.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict

REQUIRED_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def _response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    ec2_api_url = os.environ.get("EC2_API_URL", "").strip().rstrip("/")
    if not ec2_api_url:
        print("ERROR: EC2_API_URL environment variable is not configured.")
        return _response(500, {"error": "EC2_API_URL environment variable is not set."})

    raw_body = event.get("body", event)
    if isinstance(raw_body, str):
        try:
            payload = json.loads(raw_body) if raw_body.strip() else {}
        except json.JSONDecodeError:
            return _response(400, {"error": "Request body must be valid JSON."})
    elif isinstance(raw_body, dict):
        payload = raw_body
    else:
        return _response(400, {"error": "Unsupported request body format."})

    missing_keys = [key for key in REQUIRED_FEATURES if key not in payload]
    if missing_keys:
        msg = f"Missing required housing feature(s): {missing_keys}"
        print(f"VALIDATION_ERROR status=400 detail={msg}")
        return _response(400, {"error": msg})

    target_url = f"{ec2_api_url}/predict"
    req_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        target_url,
        data=req_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=15) as upstream_resp:
            upstream_status = upstream_resp.getcode()
            upstream_body = json.loads(upstream_resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        round_trip_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_text = exc.read().decode("utf-8", errors="replace")
        print(
            f"PROXY_UPSTREAM_HTTP_ERROR status={exc.code} latency_ms={round_trip_ms} body={err_text}"
        )
        return _response(
            exc.code,
            {
                "error": "Upstream FastAPI returned an error.",
                "upstream_status": exc.code,
                "upstream_detail": err_text,
                "lambda_round_trip_ms": round_trip_ms,
            },
        )
    except urllib.error.URLError as exc:
        round_trip_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        print(f"PROXY_CONNECTION_ERROR latency_ms={round_trip_ms} reason={exc.reason}")
        return _response(
            502,
            {
                "error": f"Failed to reach EC2 FastAPI upstream: {exc.reason}",
                "lambda_round_trip_ms": round_trip_ms,
            },
        )

    round_trip_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        f"PROXY_SUCCESS upstream_status={upstream_status} lambda_round_trip_ms={round_trip_ms}"
    )

    combined = {
        "proxy": "aws-lambda",
        "upstream_status": upstream_status,
        "lambda_round_trip_ms": round_trip_ms,
        **upstream_body,
    }
    return _response(200, combined)
