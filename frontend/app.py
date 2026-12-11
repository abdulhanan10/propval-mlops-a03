"""
PropVal Analytics — Slim Streamlit Frontend Card
================================================
Author: Muhammad Abdul Hanan Nadeem (22F-8762)

Communicates strictly with the FastAPI backend over HTTP (API_BASE_URL).
Never imports joblib or reads model artifacts directly.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="PropVal Analytics — Housing Valuation",
    page_icon="🏠",
    layout="centered",
)

st.title("PropVal Analytics — Residential Valuation")
st.caption(f"Connected FastAPI Service: `{API_BASE_URL}`")


def fetch_json(method: str, path: str, json_body: Dict[str, Any] | None = None) -> tuple[int, Any]:
    url = f"{API_BASE_URL}{path}"
    with httpx.Client(timeout=15.0) as client:
        resp = client.request(method, url, json=json_body)
    try:
        data = resp.json()
    except ValueError:
        data = {"detail": resp.text}
    return resp.status_code, data


st.subheader("1. Property Valuation Input")
col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input("MedInc (10k USD)", value=8.3252, step=0.1, format="%.4f")
    house_age = st.number_input("HouseAge (years)", value=41.0, step=1.0, format="%.1f")
    ave_rooms = st.number_input("AveRooms", value=6.9841, step=0.1, format="%.4f")
    ave_bedrms = st.number_input("AveBedrms", value=1.0238, step=0.05, format="%.4f")

with col2:
    population = st.number_input("Population", value=322.0, step=10.0, format="%.1f")
    ave_occup = st.number_input("AveOccup", value=2.5556, step=0.1, format="%.4f")
    latitude = st.number_input("Latitude", value=37.88, step=0.05, format="%.4f")
    longitude = st.number_input("Longitude", value=-122.23, step=0.05, format="%.4f")

if st.button("Predict", type="primary", use_container_width=True):
    payload = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }
    try:
        status_code, data = fetch_json("POST", "/predict", json_body=payload)
        if status_code == 200:
            val_usd = data["predicted_median_value"] * 100_000
            st.success(
                f"Predicted Median Value: **{data['predicted_median_value']:.4f}** "
                f"(${val_usd:,.0f}) | Model: **v{data['model_version']}** | "
                f"Latency: **{data['latency_ms']:.2f} ms** ({data['inference_source']})"
            )
        else:
            st.error(f"Validation / API Error (HTTP {status_code}): {data}")
    except httpx.HTTPError as exc:
        st.error(f"Could not reach FastAPI service at {API_BASE_URL}: {exc}")

st.divider()
st.subheader("2. Champion Model & Batch Stats Card")

btn_col1, btn_col2 = st.columns(2)
with btn_col1:
    if st.button("Refresh Stats", use_container_width=True):
        st.rerun()

with btn_col2:
    if st.button("Reload Champion Model", use_container_width=True):
        try:
            status_code, reload_data = fetch_json("POST", "/model/reload")
            if status_code == 200:
                st.info(
                    f"Reloaded: v{reload_data['previous_model_version']} -> "
                    f"v{reload_data['new_model_version']} ({reload_data['model_family']})"
                )
            else:
                st.error(f"Reload failed (HTTP {status_code}): {reload_data}")
        except httpx.HTTPError as exc:
            st.error(f"Reload request failed: {exc}")

info_col, stats_col = st.columns(2)
with info_col:
    st.markdown("**Active Champion (`/model/info`)**")
    try:
        code, info_data = fetch_json("GET", "/model/info")
        if code == 200:
            st.json(info_data)
        else:
            st.warning(f"HTTP {code}: {info_data}")
    except httpx.HTTPError as exc:
        st.warning(f"Unavailable: {exc}")

with stats_col:
    st.markdown("**Live Serving & Batch Stats (`/stats`)**")
    try:
        code, stats_data = fetch_json("GET", "/stats")
        if code == 200:
            st.json(stats_data)
        else:
            st.warning(f"HTTP {code}: {stats_data}")
    except httpx.HTTPError as exc:
        st.warning(f"Unavailable: {exc}")
