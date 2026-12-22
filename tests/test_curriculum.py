"""Tests for Multi-Exercise Staged Curriculum, strict repo split, loss masking, and CLI args."""

from __future__ import annotations

import json
from pathlib import Path

from agents.schemas import ArchitecturePlan, ReviewVerdict
from ml.build_curriculum import (
    build_exercise3_reviews,
    build_exercise4_mcp_tool_use,
    extract_smart_fim_spans,
    split_strictly_by_repo,
)
from ml.train_qlora_vast import mask_labels_after_marker, parse_args


def test_strict_repo_split_zero_overlap() -> None:
    files = [
        {"repo": f"repo_{i}", "path": f"s_{j}.gd", "content": "extends Node\n"}
        for i in range(10)
        for j in range(3)
    ]
    tr, va, tr_repos, va_repos = split_strictly_by_repo(files, val_ratio=0.2, seed=42)
    assert set(tr_repos).isdisjoint(va_repos)
    assert len(tr) + len(va) == len(files)
    assert {f["repo"] for f in tr}.isdisjoint({f["repo"] for f in va})


def test_smart_fim_anchors_on_godot4_idioms() -> None:
    code = """extends CharacterBody2D
@warning_ignore("unused_signal")
class_name SmartFimHero

@export var speed: float = 240.0
@onready var sprite: Sprite2D = $Sprite2D

signal health_changed(new_hp: int)

func _physics_process(_delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = direction * speed
\tmove_and_slide()
"""
    spans = extract_smart_fim_spans(code, "player.gd", "demo", "MIT", max_spans=3, seed=1)
    assert len(spans) >= 2
    for s in spans:
        t = s["text"]
        assert t.startswith("<|fim_prefix|>")
        assert "<|fim_suffix|>" in t
        assert "<|fim_middle|>" in t
        assert t.endswith("<|endoftext|>")
        middle = t.split("<|fim_middle|>", 1)[1].replace("<|endoftext|>", "").lstrip()
        assert not middle.startswith("extends ")
        assert not middle.startswith("@warning_ignore")


def test_exercise3_balanced_reviews_schema() -> None:
    files = [
        {
            "repo": f"r{i}",
            "path": f"player_{i}.gd",
            "content": (
                "extends CharacterBody2D\n"
                "@export var speed: float = 200.0\n"
                "@onready var sprite: Sprite2D = $Sprite2D\n"
                "func _physics_process(_delta: float) -> void:\n"
                "\tvelocity = Vector2.RIGHT * speed\n"
                "\tmove_and_slide()\n"
            ),
        }
        for i in range(12)
    ]
    rows = build_exercise3_reviews(files, limit=10, seed=42)
    assert len(rows) == 10
    clean = sum(1 for r in rows if r["exercise"] == "ex3_review_clean")
    buggy = sum(1 for r in rows if r["exercise"] == "ex3_review_buggy")
    assert clean == 5 and buggy == 5
    for r in rows:
        parsed = json.loads(r["messages"][2]["content"])
        ReviewVerdict.model_validate(parsed)


def test_exercise4_mcp_tool_use_schema() -> None:
    tr, va = build_exercise4_mcp_tool_use(seed=42)
    assert len(tr) >= 600
    assert len(va) >= 80
    for r in tr[:60] + va[:20]:
        parsed = json.loads(r["messages"][2]["content"])
        ArchitecturePlan.model_validate(parsed)


def test_loss_masking_and_trainer_cli() -> None:
    ids = [10, 11, 12, 99, 100, 13, 14, 15]
    marker = [99, 100]
    masked = mask_labels_after_marker(ids, marker)
    assert masked == [-100, -100, -100, -100, -100, 13, 14, 15]
    assert mask_labels_after_marker(ids, [77, 88]) == [-100] * len(ids)

    args = parse_args(
        [
            "--mode", "sft",
            "--preset", "local-1.5b",
            "--init-adapter", "ml/artifacts/stage1",
            "--train-file", "t.jsonl",
            "--val-file", "v.jsonl",
            "--output-dir", "out",
            "--fim-middle-only-loss",
        ]
    )
    assert args.mode == "sft"
    assert args.preset == "local-1.5b"
    assert args.init_adapter == "ml/artifacts/stage1"
    assert args.fim_middle_only_loss is True


def test_built_curriculum_stats_zero_leakage() -> None:
    stats_path = Path("ml/data/curriculum/curriculum_stats.json")
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        assert stats["repo_overlap_count"] == 0
        assert stats["exercises"]["ex1_smart_fim"]["train_rows"] > 1000
        assert stats["exercises"]["ex3_review"]["train_clean_count"] == stats["exercises"]["ex3_review"]["train_buggy_count"]
