"""Offline unit tests for OpenRouter API key resolution, budget guard, and leaderboard table."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.benchmark_godot4 import _resolve_api_key
from ml.run_flagship_leaderboard import (
    compute_run_cost_usd,
    format_leaderboard_table,
    should_stop_for_budget,
)


def test_resolve_api_key_from_dotenv_without_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    fake_env = tmp_path / ".env"
    fake_env.write_text('# comment\nOPENROUTER_API_KEY="sk-or-v1-test123"\n', encoding="utf-8")

    assert _resolve_api_key("", env_path=fake_env) == "sk-or-v1-test123"
    assert _resolve_api_key("explicit-key", env_path=fake_env) == "explicit-key"

    empty_env = tmp_path / "empty.env"
    empty_env.write_text("LLM_BACKEND=ollama\n", encoding="utf-8")
    assert _resolve_api_key("", env_path=empty_env) == "not-needed"


def test_cost_budget_guard_and_leaderboard_formatting() -> None:
    pricing = {"acme/model-x": (1e-6, 5e-6)}
    cost = compute_run_cost_usd("acme/model-x", {"prompt_tokens": 10000, "completion_tokens": 5000, "reported_cost_usd": 0.0}, pricing)
    assert cost == pytest.approx(0.035)
    assert compute_run_cost_usd("acme/model-x", {"reported_cost_usd": 0.123}, pricing) == pytest.approx(0.123)

    assert should_stop_for_budget(1.50, 1.50) is True
    assert should_stop_for_budget(0.42, 1.50) is False

    table = format_leaderboard_table(
        [
            {
                "model": "local: 1.5B (v0)",
                "gdscript_benchmark": {
                    "compile_pass_rate": 0.16,
                    "headless_runtime_pass_rate": 0.75,
                    "mean_veteran_score": 0.092,
                    "gd3_regression_rate": 0.52,
                },
                "architect_benchmark": {"exact_match_rate": 0.0, "schema_valid_rate": 0.0},
                "cost_usd": None,
            },
            {
                "model": "acme/flagship",
                "gdscript_benchmark": {
                    "compile_pass_rate": 0.92,
                    "headless_runtime_pass_rate": 0.95,
                    "mean_veteran_score": 0.74,
                    "gd3_regression_rate": 0.04,
                },
                "architect_benchmark": {"exact_match_rate": 0.80, "schema_valid_rate": 1.0},
                "cost_usd": 0.125,
            },
        ]
    )
    assert "acme/flagship" in table
    assert "92.0%" in table
    assert "$0.1250" in table
    assert "local ($0)" in table
