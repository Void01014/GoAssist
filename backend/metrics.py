"""Prometheus metrics for GoAssist API, 4-agent latencies, ML predictions, and LLM tokens."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "goassist_requests_total",
    "Total GoAssist API requests",
    labelnames=["endpoint", "status"],
)

AGENT_LATENCY_SECONDS = Histogram(
    "goassist_agent_latency_seconds",
    "Latency of each GoAssist LangGraph agent step in seconds",
    labelnames=["agent_name"],
    buckets=(0.005, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0),
)

REVIEWER_REJECTIONS_TOTAL = Counter(
    "goassist_reviewer_rejections_total",
    "Total times Reviewer agent rejected generated GDScript/Scene and triggered revision",
    labelnames=["reason"],
)

ML_PREDICTIONS_TOTAL = Counter(
    "goassist_ml_predictions_total",
    "Total supervised ML intent predictions",
    labelnames=["intent_class"],
)

LLM_TOKENS_TOTAL = Counter(
    "goassist_llm_tokens_total",
    "Total LLM tokens consumed by GoAssist",
    labelnames=["token_type", "backend"],
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
