"""Targeted Flagship Tutoring on Real Trained-7B Failures (`ml/tutor_7b_failures.py`).

Selects diverse, non-truncated real failures made by our trained `Qwen2.5-Coder-7B`
brains (`stage2`, `stage3`, `blend`) from `ml/data/nightshift_errors/raw_attempts.jsonl`,
escalates `qwen/qwen4-max` -> `anthropic/claude-sonnet-5.6` through OpenRouter under a
hard USD budget cap, gates every candidate through GoAssist's 3-Check Gatekeeper
(real Godot 4.7.2 CLI + 60-FPS Headless Sim + Veteran Score >= 0.45, 0 anti-patterns),
and writes clean Round-2 tutoring exports to `ml/data/distilled_round2/`.

Never modifies frozen vaults (`raw_attempts.jsonl` is opened read-only) and never
prints `OPENROUTER_API_KEY`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from mcp_server.static_validator import check_script_static
from ml.benchmark_godot4 import (
    ARCHITECT_BENCHMARK,
    GDSCRIPT_BENCHMARK,
    _resolve_api_key,
    extract_gdscript,
)
from ml.build_curriculum import _SYSTEM_CODER, _write_jsonl
from ml.build_overnight_curriculum import make_conversational_dpo_row
from ml.headless_sim import DEFAULT_GODOT_BIN, simulate_script_headless
from ml.mine_nightshift_errors import looks_truncated
from ml.run_flagship_leaderboard import (
    OPENROUTER_BASE_URL,
    compute_run_cost_usd,
    fetch_openrouter_pricing,
    should_stop_for_budget,
)
from ml.veteran_scorer import score_veteran_idioms

DATA_ROOT = Path(__file__).resolve().parent / "data"
RAW_ATTEMPTS_PATH = DATA_ROOT / "nightshift_errors" / "raw_attempts.jsonl"
OUT_DIR = DATA_ROOT / "distilled_round2"

TEACHER_MODELS: tuple[str, ...] = (
    "qwen/qwen4-max",
    "anthropic/claude-sonnet-5.6",
)

_SYSTEM_REPAIR = (
    "You are a Godot 4.3+ GDScript veteran debugging tutor. Fix the broken GDScript "
    "so it compiles cleanly in Godot 4.7.2 and runs without runtime errors. Return ONLY "
    "the complete corrected GDScript inside a ```gdscript code block."
)

_SYSTEM_BENCH_CODER = (
    "You are a Godot 4.3+ GDScript veteran expert. Output ONLY valid, idiomatic GDScript 4 code."
)

# Ordered priority tags matching the real top trained-7B error patterns
_PRIORITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("variant_inference", re.compile(r"inferred from a Variant|Variant value", re.I)),
    ("undeclared_type_player", re.compile(r'Could not find type "Player"|Could not find type', re.I)),
    ("move_toward_vec", re.compile(r"move_toward\(", re.I)),
    ("get_vector", re.compile(r"get_vector\(", re.I)),
    ("nested_typed_collection", re.compile(r"Nested typed collections", re.I)),
    ("connect_callable", re.compile(r'Invalid argument for "connect\(\)"|Vector2.*StringName|GD3_CONNECT', re.I)),
    ("tool_annotation", re.compile(r'Annotation "@tool"|@tool.*top of the script', re.I)),
    ("async_keyword", re.compile(r'Unexpected identifier "async"', re.I)),
    ("is_zero_approx", re.compile(r"is_zero_approx\(", re.I)),
    ("fileaccess_json", re.compile(r"FileAccess|JSON\.parse_string|GD3_FILE_NEW", re.I)),
    ("missing_member", re.compile(r'Identifier "(body_entered|modulate|gravity)" not declared', re.I)),
    ("extends_once", re.compile(r'"extends" can only be used once|Expected end of file', re.I)),
    ("headless_runtime", re.compile(r"HEADLESS_RUNTIME_ERROR", re.I)),
    ("gd3_regression", re.compile(r"GD3_MOVE_AND_SLIDE|GD3_TWEEN_NODE|GD3_YIELD|GD3_INSTANCE", re.I)),
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def classify_error_tag(error_codes: list[str], error_messages: list[str]) -> str:
    blob = "\n".join([*(str(c) for c in error_codes), *(str(m) for m in error_messages)])
    for tag, pat in _PRIORITY_PATTERNS:
        if pat.search(blob):
            return tag
    return "other_godot_cli"


def select_diverse_7b_failures(
    raw_attempts: list[dict[str, Any]],
    target_tasks: int = 70,
    max_per_task_id: int = 2,
) -> list[dict[str, Any]]:
    """Select diverse, non-truncated real trained-7B failures prioritized by error tag."""
    bench_prompts = {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }

    candidates: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    for row in raw_attempts:
        brain = str(row.get("brain", ""))
        if brain == "v0_untrained" or not brain:
            continue
        if bool(row.get("compile_valid")) and bool(row.get("runtime_passed")):
            continue
        code = str(row.get("code", "")).strip()
        prompt = str(row.get("prompt", "")).strip()
        if not code or not prompt or len(code) > 2800 or len(prompt) > 1800:
            continue
        if prompt.lower() in bench_prompts:
            continue
        codes = [str(c) for c in (row.get("error_codes") or [])]
        msgs = [str(m) for m in (row.get("error_messages") or [])]
        if looks_truncated(code, codes):
            continue
        sha = str(row.get("code_sha1", "")) or f"{row.get('task_id')}::{hash(code)}"
        if sha in seen_sha:
            continue
        seen_sha.add(sha)

        tag = classify_error_tag(codes, msgs)
        candidates.append(
            {
                "task_id": str(row.get("task_id", "")),
                "stream": str(row.get("stream", "")),
                "brain": brain,
                "prompt": prompt,
                "broken_code": code,
                "code_sha1": sha,
                "error_codes": codes[:8],
                "error_messages": msgs[:6],
                "error_tag": tag,
            }
        )

    # Group by error tag; prefer distinct task_ids and selfplay_b variety
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        # Sort key puts shorter cleaner failures & non-duplicate errors first
        by_tag[c["error_tag"]].append(c)

    for _tag, items in by_tag.items():
        items.sort(key=lambda x: (0 if x["stream"] == "selfplay_b" else 1, len(x["error_messages"]), x["task_id"]))

    tag_order = [t for t, _ in _PRIORITY_PATTERNS] + ["other_godot_cli"]
    selected: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    picked_sha: set[str] = set()

    # Pass 1: round-robin up to 1 per task_id for maximum topic breadth across priority tags
    tag_idx = {t: 0 for t in tag_order}
    while len(selected) < target_tasks:
        progressed = False
        for tag in tag_order:
            if len(selected) >= target_tasks:
                break
            items = by_tag.get(tag) or []
            while tag_idx[tag] < len(items):
                cand = items[tag_idx[tag]]
                tag_idx[tag] += 1
                tid = cand["task_id"]
                if cand["code_sha1"] in picked_sha or task_counts[tid] >= 1:
                    continue
                selected.append(cand)
                picked_sha.add(cand["code_sha1"])
                task_counts[tid] += 1
                progressed = True
                break
        if not progressed:
            break

    # Pass 2: allow up to max_per_task_id if we still have room
    if len(selected) < target_tasks and max_per_task_id > 1:
        tag_idx = {t: 0 for t in tag_order}
        while len(selected) < target_tasks:
            progressed = False
            for tag in tag_order:
                if len(selected) >= target_tasks:
                    break
                items = by_tag.get(tag) or []
                while tag_idx[tag] < len(items):
                    cand = items[tag_idx[tag]]
                    tag_idx[tag] += 1
                    tid = cand["task_id"]
                    if cand["code_sha1"] in picked_sha or task_counts[tid] >= max_per_task_id:
                        continue
                    selected.append(cand)
                    picked_sha.add(cand["code_sha1"])
                    task_counts[tid] += 1
                    progressed = True
                    break
            if not progressed:
                break

    return selected


def build_tutor_user_prompt(item: dict[str, Any]) -> str:
    err_lines = []
    for m in item["error_messages"][:5]:
        err_lines.append(f"- {m.strip()[:260]}")
    err_block = "\n".join(err_lines) if err_lines else "- Godot compile/runtime failure."
    return (
        f"Task:\n{item['prompt']}\n\n"
        f"Broken Godot 4 attempt:\n```gdscript\n{item['broken_code']}\n```\n\n"
        f"Real Godot 4.7.2 errors caught:\n{err_block}\n\n"
        "Fix the script so it compiles cleanly with ZERO errors, passes a 60-FPS headless run, "
        "uses idiomatic Godot 4.3+ GDScript (static typing, `extends`, `Callable` signals, safe null guards, "
        "and NO undeclared external classes like `Player`). Output ONLY the fixed GDScript inside ```gdscript ... ```."
    )


def verify_teacher_script(
    raw_text: str,
    godot_bin: str | None,
    min_veteran_score: float = 0.45,
) -> tuple[bool, str, float, list[str]]:
    """Run GoAssist's 3-Check Gatekeeper: static CLI + 60-FPS sim + Veteran score."""
    code = extract_gdscript(raw_text).strip()
    if not code or "extends " not in code:
        return False, "", 0.0, ["MISSING_EXTENDS_OR_EMPTY"]
    static = check_script_static(code, "res://tutor_check.gd", godot_bin=godot_bin)
    if not static.valid:
        errs = [e.message[:200] for e in static.errors[:3]]
        return False, code, 0.0, [f"STATIC: {e}" for e in errs]
    sim = simulate_script_headless(code, godot_bin=godot_bin) if godot_bin else None
    if sim is not None and sim.ran and not sim.passed:
        return False, code, 0.0, [f"RUNTIME: {e[:200]}" for e in sim.runtime_errors[:3]]
    vet = score_veteran_idioms(code)
    if vet.anti_patterns:
        ap_labels = [str(a.get("code") or a.get("name") or a) if isinstance(a, dict) else str(a) for a in vet.anti_patterns]
        return False, code, float(vet.score), [f"ANTI_PATTERN: {','.join(ap_labels)}"]
    if float(vet.score) < min_veteran_score:
        return False, code, float(vet.score), [f"LOW_VETERAN_SCORE: {vet.score:.3f} < {min_veteran_score}"]
    return True, code, float(vet.score), []


def _call_openrouter(
    client: httpx.Client,
    api_key: str,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 2500,
) -> tuple[str, dict[str, Any]]:
    resp = client.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/goassist-godot",
            "X-Title": "GoAssist Round-2 Tutoring",
        },
        json={
            "model": model_id,
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=90.0,
    )
    if resp.status_code == 402:
        raise RuntimeError("HTTP_402_INSUFFICIENT_CREDITS")
    resp.raise_for_status()
    payload = resp.json()
    text = str(payload["choices"][0]["message"]["content"] or "")
    usage = payload.get("usage") or {}
    return text, {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reported_cost_usd": float(usage.get("cost") or 0.0),
    }


def _save_exports(out_dir: Path, results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_scratch: list[dict[str, Any]] = []
    sft_repairs: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []

    for r in results:
        if not r.get("accepted"):
            continue
        fenced_good = f"```gdscript\n{r['chosen_code']}\n```"
        fenced_bad = f"```gdscript\n{r['broken_code']}\n```"
        sft_scratch.append(
            {
                "exercise": "round2_flagship_tutor_scratch",
                "task_id": r["task_id"],
                "error_tag": r["error_tag"],
                "solved_by": r["solved_by"],
                "veteran_score": r["veteran_score"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_CODER},
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": fenced_good},
                ],
            }
        )
        sft_repairs.append(
            {
                "exercise": "round2_flagship_tutor_repair",
                "task_id": r["task_id"],
                "error_tag": r["error_tag"],
                "solved_by": r["solved_by"],
                "veteran_score": r["veteran_score"],
                "messages": [
                    {"role": "system", "content": _SYSTEM_REPAIR},
                    {"role": "user", "content": r["repair_user_prompt"]},
                    {"role": "assistant", "content": fenced_good},
                ],
            }
        )
        dpo_pairs.append(
            make_conversational_dpo_row(
                exercise="dpo_round2_flagship_vs_7b",
                repo=f"tutor_{r['solved_by']}",
                system_prompt=_SYSTEM_BENCH_CODER,
                user_prompt=r["prompt"],
                chosen_text=fenced_good,
                rejected_text=fenced_bad,
            )
        )

    _write_jsonl(out_dir / "tutor_results.jsonl", results)
    _write_jsonl(out_dir / "sft_flagship_from_scratch.jsonl", sft_scratch)
    _write_jsonl(out_dir / "sft_flagship_repairs.jsonl", sft_repairs)
    _write_jsonl(out_dir / "dpo_flagship_vs_7b.jsonl", dpo_pairs)
    (out_dir / "tutor_round2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_tutoring(
    target_tasks: int = 70,
    max_budget_usd: float = 0.80,
    godot_bin: str = DEFAULT_GODOT_BIN,
    raw_attempts_path: Path = RAW_ATTEMPTS_PATH,
    out_dir: Path = OUT_DIR,
    dry_run: bool = False,
) -> dict[str, Any]:
    raw_attempts = _read_jsonl(raw_attempts_path)
    selected = select_diverse_7b_failures(raw_attempts, target_tasks=target_tasks)
    tag_dist = dict(Counter(item["error_tag"] for item in selected))

    if dry_run:
        return {
            "dry_run": True,
            "selected_count": len(selected),
            "unique_task_ids": len({x["task_id"] for x in selected}),
            "error_tag_distribution": tag_dist,
        }

    api_key = _resolve_api_key()
    if api_key == "not-needed":
        raise SystemExit("OPENROUTER_API_KEY not found in environment or .env.")

    godot_resolved = godot_bin if (godot_bin and Path(godot_bin).is_file()) else None
    if not godot_resolved:
        print("[warn] Godot binary not found; falling back to regex static check.", flush=True)

    pricing_map = fetch_openrouter_pricing()
    # Resume cleanly from any prior checkpointed accepted results (preserving prior spend toward budget cap)
    prior_rows = _read_jsonl(out_dir / "tutor_results.jsonl")
    results: list[dict[str, Any]] = [r for r in prior_rows if r.get("accepted")]
    accepted_ids = {str(r.get("task_id", "")) for r in results}
    spent_usd = round(sum(float(r.get("cost_usd") or 0.0) for r in prior_rows), 6)
    solved_by_counts: Counter[str] = Counter(str(r.get("solved_by", "")) for r in results if r.get("solved_by"))
    stop_reason = "completed"
    t0 = time.perf_counter()

    if accepted_ids:
        print(
            f"[resume] Kept {len(accepted_ids)} already-verified fixes; prior spend=${spent_usd:.4f} / cap=${max_budget_usd:.2f}",
            flush=True,
        )

    pending = [item for item in selected if item["task_id"] not in accepted_ids]

    with httpx.Client() as client:
        for idx, item in enumerate(pending, 1):
            if should_stop_for_budget(spent_usd, max_budget_usd):
                stop_reason = "budget_cap_reached"
                print(
                    f"[budget] Reached ${spent_usd:.4f} >= cap ${max_budget_usd:.2f}. Stopping cleanly.",
                    flush=True,
                )
                break

            repair_user_prompt = build_tutor_user_prompt(item)
            accepted = False
            solved_by = ""
            chosen_code = ""
            vet_score = 0.0
            task_cost = 0.0
            attempts_log: list[dict[str, Any]] = []

            for model_id in TEACHER_MODELS:
                if should_stop_for_budget(spent_usd + task_cost, max_budget_usd):
                    stop_reason = "budget_cap_reached"
                    break
                try:
                    raw_resp, usage = _call_openrouter(
                        client=client,
                        api_key=api_key,
                        model_id=model_id,
                        system_prompt=_SYSTEM_REPAIR,
                        user_prompt=repair_user_prompt,
                    )
                    call_cost = compute_run_cost_usd(model_id, usage, pricing_map)
                    task_cost = round(task_cost + call_cost, 6)
                except RuntimeError as exc:
                    if "HTTP_402" in str(exc):
                        stop_reason = "insufficient_credits_402"
                        print("[credits] OpenRouter returned 402 insufficient credits; saving partial results.", flush=True)
                        break
                    attempts_log.append({"model": model_id, "ok": False, "reasons": [str(exc)[:180]]})
                    continue
                except Exception as exc:
                    attempts_log.append(
                        {"model": model_id, "ok": False, "reasons": [f"{type(exc).__name__}: {str(exc)[:160]}"]}
                    )
                    continue

                ok, code, score, reasons = verify_teacher_script(raw_resp, godot_resolved, min_veteran_score=0.45)
                attempts_log.append({"model": model_id, "ok": ok, "score": round(score, 3), "reasons": reasons})
                if ok:
                    accepted = True
                    solved_by = model_id
                    chosen_code = code
                    vet_score = score
                    solved_by_counts[model_id] += 1
                    break

            spent_usd = round(spent_usd + task_cost, 6)
            results.append(
                {
                    "task_id": item["task_id"],
                    "source_brain": item["brain"],
                    "stream": item["stream"],
                    "error_tag": item["error_tag"],
                    "prompt": item["prompt"],
                    "repair_user_prompt": repair_user_prompt,
                    "broken_code": item["broken_code"],
                    "error_codes": item["error_codes"],
                    "accepted": accepted,
                    "solved_by": solved_by,
                    "chosen_code": chosen_code,
                    "veteran_score": round(vet_score, 4),
                    "cost_usd": task_cost,
                    "attempts": attempts_log,
                }
            )
            status_lbl = f"PASS({solved_by.split('/')[-1]}, v={vet_score:.2f})" if accepted else "UNSOLVED"
            print(
                f"[{idx:02d}/{len(pending):02d}] {item['task_id']:<26} tag={item['error_tag']:<22} "
                f"{status_lbl:<36} cost=${task_cost:.4f} total=${spent_usd:.4f}",
                flush=True,
            )

            if stop_reason == "insufficient_credits_402":
                break

            # Checkpoint every 5 tasks so progress is never lost
            if idx % 5 == 0:
                partial_summary = {
                    "in_progress": True,
                    "processed": len(results),
                    "accepted": sum(1 for r in results if r["accepted"]),
                    "spent_usd": spent_usd,
                }
                _save_exports(out_dir, results, partial_summary)

    accepted_count = sum(1 for r in results if r["accepted"])
    summary = {
        "stop_reason": stop_reason,
        "selected_count": len(selected),
        "processed_count": len(results),
        "accepted_count": accepted_count,
        "acceptance_rate": round(accepted_count / len(results), 4) if results else 0.0,
        "solved_by": dict(solved_by_counts),
        "error_tag_selected": tag_dist,
        "error_tag_solved": dict(Counter(r["error_tag"] for r in results if r["accepted"])),
        "spent_usd": spent_usd,
        "max_budget_usd": max_budget_usd,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    _save_exports(out_dir, results, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted flagship tutoring on real trained-7B failures.")
    parser.add_argument("--target-tasks", type=int, default=70)
    parser.add_argument("--max-budget-usd", type=float, default=0.80)
    parser.add_argument("--godot-bin", default=os.getenv("GODOT_BIN", DEFAULT_GODOT_BIN))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = run_tutoring(
        target_tasks=args.target_tasks,
        max_budget_usd=args.max_budget_usd,
        godot_bin=args.godot_bin,
        dry_run=args.dry_run,
    )
    print("\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
