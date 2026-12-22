"""Budget-Capped OpenRouter Flagship Ceiling Benchmark Runner.

Evaluates multiple frontier models via OpenRouter on GoAssist's exact 3-Pillar
Uncheatable Scoreboard (25 Godot 4.7.2 CLI + 60-FPS Headless Sim + Veteran Score
tasks + 10 Multi-Node Architect JSON tasks), enforcing a hard USD budget cap and
printing a unified side-by-side leaderboard alongside our local 1.5B v0 baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

import httpx

from ml.benchmark_godot4 import (
    ARTIFACTS_DIR,
    _resolve_api_key,
    run_llm_gdscript_benchmark,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"
DEFAULT_FLAGSHIP_MODELS: list[str] = [
    "deepseek/deepseek-v4-pro-0813",
    "qwen/qwen4-max",
    "anthropic/claude-sonnet-5.6",
    "google/gemini-4-neon",
    "openai/gpt-6.3-astra",
]


def fetch_openrouter_pricing() -> dict[str, tuple[float, float]]:
    """Return `{model_id: (prompt_usd_per_token, completion_usd_per_token)}` from OpenRouter."""
    try:
        resp = httpx.get(f"{OPENROUTER_BASE_URL}/models", timeout=15.0)
        resp.raise_for_status()
        out: dict[str, tuple[float, float]] = {}
        for item in resp.json().get("data", []):
            mid = str(item.get("id", ""))
            pricing = item.get("pricing") or {}
            if mid:
                out[mid] = (
                    float(pricing.get("prompt") or 0.0),
                    float(pricing.get("completion") or 0.0),
                )
        return out
    except Exception:
        return {}


def compute_run_cost_usd(
    model_id: str,
    token_usage: dict[str, Any],
    pricing_map: dict[str, tuple[float, float]],
) -> float:
    reported = float(token_usage.get("reported_cost_usd") or 0.0)
    if reported > 0.0:
        return round(reported, 6)
    p_tok = int(token_usage.get("prompt_tokens") or 0)
    c_tok = int(token_usage.get("completion_tokens") or 0)
    p_rate, c_rate = pricing_map.get(model_id, (0.0, 0.0))
    return round(p_tok * p_rate + c_tok * c_rate, 6)


def should_stop_for_budget(spent_usd: float, max_budget_usd: float) -> bool:
    return spent_usd >= max_budget_usd


def format_leaderboard_table(entries: list[dict[str, Any]]) -> str:
    header = (
        "| Model | Compile (25) | Headless Sim | Veteran Score | GD3 Regressions | Architect JSON (10) | Cost ($) |\n"
        "|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for e in entries:
        arch = e.get("architect_benchmark") or {}
        gd = e.get("gdscript_benchmark") or {}
        arch_str = f"{arch.get('exact_match_rate', 0.0):.0%} ({arch.get('schema_valid_rate', 0.0):.0%} valid)" if arch else "n/a"
        cost_str = f"${float(e.get('cost_usd', 0.0)):.4f}" if e.get("cost_usd") is not None else "local ($0)"
        lines.append(
            f"| `{e['model']}` "
            f"| {gd.get('compile_pass_rate', 0.0):.1%} "
            f"| {gd.get('headless_runtime_pass_rate', 0.0):.1%} "
            f"| {gd.get('mean_veteran_score', 0.0):.3f} "
            f"| {gd.get('gd3_regression_rate', 0.0):.1%} "
            f"| {arch_str} "
            f"| {cost_str} |"
        )
    return "\n".join(lines)


def _slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenRouter Flagship Ceiling Benchmark with hard USD budget cap.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_FLAGSHIP_MODELS)
    parser.add_argument("--max-budget-usd", type=float, default=1.50)
    parser.add_argument("--max-tokens", type=int, default=2500)
    parser.add_argument("--godot-bin", default=os.getenv("GODOT_BIN", DEFAULT_GODOT_BIN))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-headless-sim", action="store_true")
    args = parser.parse_args()

    api_key = _resolve_api_key()
    if api_key == "not-needed":
        raise SystemExit(
            "OPENROUTER_API_KEY not found. Add `OPENROUTER_API_KEY=sk-or-v1-...` to your local .env file and re-run."
        )

    pricing_map = fetch_openrouter_pricing()
    leaderboard: list[dict[str, Any]] = []

    # Include local untrained 1.5B v0 baseline if present
    v0_path = ARTIFACTS_DIR / "benchmark_base_1.5b_v0.json"
    if v0_path.is_file():
        v0 = json.loads(v0_path.read_text(encoding="utf-8"))
        leaderboard.append(
            {
                "model": "local: Qwen2.5-Coder-1.5B (v0 base)",
                "gdscript_benchmark": v0.get("gdscript_benchmark", {}),
                "architect_benchmark": v0.get("architect_benchmark", {}),
                "cost_usd": None,
            }
        )

    spent_usd = 0.0
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        if should_stop_for_budget(spent_usd, args.max_budget_usd):
            print(f"[BUDGET GUARD] Reached ${spent_usd:.4f} >= cap ${args.max_budget_usd:.2f}. Stopping gracefully.")
            break

        print(f"\n>>> Benchmarking {model_id} (spent so far: ${spent_usd:.4f} / cap ${args.max_budget_usd:.2f}) ...")
        try:
            report = run_llm_gdscript_benchmark(
                base_url=OPENROUTER_BASE_URL,
                model=model_id,
                api_key=api_key,
                godot_bin=args.godot_bin or None,
                limit=args.limit,
                run_headless_sim=not args.no_headless_sim,
                include_architect=True,
                max_tokens=args.max_tokens,
            )
        except Exception as exc:
            print(f"    [SKIPPED] {model_id} failed cleanly: {type(exc).__name__}: {str(exc)[:180]}")
            continue
        arch_block = report.pop("architect_benchmark", {})
        usage = report.get("token_usage", {})
        cost_usd = compute_run_cost_usd(model_id, usage, pricing_map)
        spent_usd = round(spent_usd + cost_usd, 6)

        model_out = ARTIFACTS_DIR / f"benchmark_flagship_{_slug(model_id)}.json"
        model_out.write_text(
            json.dumps(
                {
                    "run_name": f"flagship_{_slug(model_id)}",
                    "gdscript_benchmark": report,
                    "architect_benchmark": arch_block,
                    "cost_usd": cost_usd,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"    Compile={report['compile_pass_rate']:.1%} | "
            f"Sim={report['headless_runtime_pass_rate']:.1%} | "
            f"Vet={report['mean_veteran_score']:.3f} | "
            f"GD3={report['gd3_regression_rate']:.1%} | "
            f"Arch={arch_block.get('exact_match_rate', 0.0):.1%} | "
            f"Cost=${cost_usd:.4f} (Total=${spent_usd:.4f})"
        )
        leaderboard.append(
            {
                "model": model_id,
                "gdscript_benchmark": report,
                "architect_benchmark": arch_block,
                "cost_usd": cost_usd,
            }
        )

    summary_path = ARTIFACTS_DIR / "flagship_leaderboard.json"
    summary_path.write_text(
        json.dumps({"total_spent_usd": spent_usd, "max_budget_usd": args.max_budget_usd, "leaderboard": leaderboard}, indent=2),
        encoding="utf-8",
    )
    print("\n=== GoAssist Flagship Ceiling Leaderboard ===")
    print(format_leaderboard_table(leaderboard))
    print(f"\nTotal OpenRouter Spend: ${spent_usd:.4f} / ${args.max_budget_usd:.2f}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
