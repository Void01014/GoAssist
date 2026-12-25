"""Pure-CPU unit tests for the 10-hour compiler night-shift error-mining factory."""

from __future__ import annotations

import json
from pathlib import Path

from agents.schemas import ReviewVerdict
from ml.benchmark_godot4 import ARCHITECT_BENCHMARK, GDSCRIPT_BENCHMARK
from ml.mine_nightshift_errors import (
    build_fresh_selfplay_prompts,
    export_mined_datasets,
    parse_args,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.hours == 10.0
    assert args.batch_size == 4
    assert args.max_batches == 0
    assert args.dry_run is False

    dry = parse_args(["--dry-run", "--max-batches", "2"])
    assert dry.dry_run is True
    assert dry.max_batches == 2


def test_fresh_selfplay_prompts_disjoint_from_benchmarks() -> None:
    prompts = build_fresh_selfplay_prompts()
    assert len(prompts) >= 40
    bench_ids = {t["id"] for t in GDSCRIPT_BENCHMARK} | {t["id"] for t in ARCHITECT_BENCHMARK}
    bench_texts = {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }
    for p in prompts:
        assert p["id"] not in bench_ids
        assert p["prompt"].strip().lower() not in bench_texts


def test_export_mined_datasets_all_three_decks(tmp_path: Path) -> None:
    ak_path = tmp_path / "keys.jsonl"
    raw_path = tmp_path / "attempts.jsonl"
    _write_jsonl(
        ak_path,
        [
            {
                "task_id": "ak_1",
                "source": "flagship_verified",
                "prompt": "Write a dash CharacterBody2D script.",
                "gold_code": "extends CharacterBody2D\nfunc _physics_process(_d: float) -> void:\n\tmove_and_slide()\n",
            }
        ],
    )
    bad_a = "extends KinematicBody2D\nfunc _physics_process(d):\n\tmove_and_slide(velocity)\n"
    student_good_b = "extends Node2D\n@export var speed: float = 10.0\nfunc _ready() -> void:\n\tpass\n"
    bad_b = "extends Node2D\n@tool\nfunc _ready() -> void:\n\tpass\n"
    bad_c = "extends Node\nfunc foo():\n\treturn float.is_finite(1.0)\n"

    _write_jsonl(
        raw_path,
        [
            # Stream A failure -> must pair against gold_code
            {
                "task_id": "ak_1",
                "brain": "v0_untrained",
                "prompt": "Write a dash CharacterBody2D script.",
                "code": bad_a,
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GD3_KINEMATIC2D", "GD3_MOVE_AND_SLIDE"],
                "error_messages": ["Line 1: KinematicBody2D removed.", "Line 3: move_and_slide takes 0 args."],
                "veteran_score": 0.0,
                "anti_patterns": [],
            },
            # Duplicate of bad_a -> must be deduplicated
            {
                "task_id": "ak_1",
                "brain": "v0_untrained",
                "prompt": "Write a dash CharacterBody2D script.",
                "code": bad_a,
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GD3_KINEMATIC2D"],
                "error_messages": ["Line 1: KinematicBody2D removed."],
                "veteran_score": 0.0,
                "anti_patterns": [],
            },
            # Stream B Best-of-4: one student pass + one student fail
            {
                "task_id": "sp_bob",
                "brain": "stage2",
                "prompt": "Write a bobbing Node2D script.",
                "code": student_good_b,
                "compile_valid": True,
                "runtime_passed": True,
                "error_codes": [],
                "error_messages": [],
                "veteran_score": 0.65,
                "anti_patterns": [],
            },
            {
                "task_id": "sp_bob",
                "brain": "stage3",
                "prompt": "Write a bobbing Node2D script.",
                "code": bad_b,
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GODOT_CLI_ERROR"],
                "error_messages": ["Line 2: @tool must be before extends."],
                "veteran_score": 0.2,
                "anti_patterns": [],
            },
            # Stream B where ALL fail -> still produces Reviewer NEEDS_REVISION, no DPO
            {
                "task_id": "sp_all_fail",
                "brain": "stage3",
                "prompt": "Write a math Node script.",
                "code": bad_c,
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GODOT_CLI_ERROR"],
                "error_messages": ["Line 3: is_finite not found in base float."],
                "veteran_score": 0.1,
                "anti_patterns": [],
            },
        ],
    )

    dpo_out = tmp_path / "dpo.jsonl"
    rep_out = tmp_path / "rep.jsonl"
    rev_out = tmp_path / "rev.jsonl"
    sum_json = tmp_path / "sum.json"
    sum_md = tmp_path / "sum.md"

    summary = export_mined_datasets(
        raw_attempts_path=raw_path,
        answer_keys_path=ak_path,
        dpo_out=dpo_out,
        repair_out=rep_out,
        review_out=rev_out,
        summary_json_out=sum_json,
        summary_md_out=sum_md,
    )

    dpo_rows = _read_jsonl(dpo_out)
    rep_rows = _read_jsonl(rep_out)
    rev_rows = _read_jsonl(rev_out)

    # Deduplicated: 2 paired failures (ak_1 + sp_bob)
    assert len(dpo_rows) == 2
    assert len(rep_rows) == 2
    for row in dpo_rows:
        assert isinstance(row["prompt"], list) and row["prompt"][0]["role"] == "system"
        assert isinstance(row["chosen"], list) and row["chosen"][0]["role"] == "assistant"
        assert isinstance(row["rejected"], list) and row["rejected"][0]["role"] == "assistant"

    # Stream B prefers student's own pass
    sp_dpo = next(r for r in dpo_rows if "sp_bob" in r["repo"])
    assert "student_stage2" in sp_dpo["exercise"]
    assert "@export var speed" in sp_dpo["chosen"][0]["content"]

    # Balanced Reviewer cards validated by Pydantic (topped up from clean expansion scripts!)
    assert summary["exported_cards"]["sft_reviewer_buggy"] == summary["exported_cards"]["sft_reviewer_clean"]
    assert len(rev_rows) == 6  # 3 buggy + 3 clean (1 topped up from clean expansion vault)
    for r in rev_rows:
        ReviewVerdict.model_validate_json(r["messages"][2]["content"])

    assert sum_json.is_file() and sum_md.is_file()


def test_truncated_scripts_detected_and_never_exported(tmp_path: Path) -> None:
    from ml.mine_nightshift_errors import looks_truncated

    assert looks_truncated("```gdscript\nextends Node\nfunc a():\n\tpass\n") is True
    assert looks_truncated("extends Node\nfunc _get_first_free_slot() -> int:\n\treturn -1\n\nfunc") is True
    assert looks_truncated("extends Node\nfunc foo(a,") is True
    assert looks_truncated("extends Node\nfunc foo() -> void:\n\tif true:") is True
    assert looks_truncated("extends Node\nfunc foo() -> void:\n\tpass\n") is False
    assert looks_truncated("extends Node\nfunc foo():\n\treturn float.is_finite(1.0)\n") is False

    ak_path = tmp_path / "keys.jsonl"
    raw_path = tmp_path / "attempts.jsonl"
    _write_jsonl(
        ak_path,
        [
            {
                "task_id": "ak_t",
                "source": "flagship_verified",
                "prompt": "Write a Node script.",
                "gold_code": "extends Node\nfunc _ready() -> void:\n\tpass\n",
            }
        ],
    )
    _write_jsonl(
        raw_path,
        [
            {
                "task_id": "ak_t",
                "brain": "stage2",
                "prompt": "Write a Node script.",
                "code": "```gdscript\nextends Node\nfunc a():\n\tpass\n",
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GODOT_CLI_ERROR"],
                "error_messages": ["Unexpected backtick in class body."],
                "veteran_score": 0.0,
                "anti_patterns": [],
            },
            {
                "task_id": "ak_t",
                "brain": "stage2",
                "prompt": "Write a Node script.",
                "code": "extends Node\nfunc a(:\n\tpass\n",
                "compile_valid": False,
                "runtime_passed": False,
                "error_codes": ["GODOT_CLI_ERROR"],
                "error_messages": ["Line 2: real syntax slip."],
                "veteran_score": 0.0,
                "anti_patterns": [],
            },
        ],
    )
    summary = export_mined_datasets(
        raw_attempts_path=raw_path,
        answer_keys_path=ak_path,
        dpo_out=tmp_path / "dpo.jsonl",
        repair_out=tmp_path / "rep.jsonl",
        review_out=tmp_path / "rev.jsonl",
        summary_json_out=tmp_path / "sum.json",
        summary_md_out=tmp_path / "sum.md",
    )
    assert summary["truncated_attempts_excluded"] == 1
    assert summary["exported_cards"]["dpo_compiler_pairs"] == 1
    rep_rows = _read_jsonl(tmp_path / "rep.jsonl")
    assert all("```gdscript\nextends Node\nfunc a():" not in r["messages"][1]["content"] for r in rep_rows)
