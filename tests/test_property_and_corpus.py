"""Tests for Godot 4.7.2 Property Retriever, Cleaning Gates, MinHash LSH, Repair Pairs, and Corpus Harvester."""

from __future__ import annotations

import json
from pathlib import Path

from agents.schemas import ArchitecturePlan
from mcp_server.static_validator import check_script_static
from ml.benchmark_godot4 import run_property_benchmark
from ml.collect_godot4_corpus import (
    generate_architect_plan_sft_pairs,
    generate_gd3_repair_pair,
    is_godot4_project,
    is_license_allowed,
    make_fim_examples,
)
from ml.data_cleaning import (
    MinHashDeduplicator,
    compute_godot4_quality_score,
    is_boilerplate_or_stub,
    is_comment_or_noise_heavy,
    is_data_table_dump,
    is_generated_dto_or_schema,
    is_test_or_harness_file,
)
from ml.property_retriever import GodotPropertyRetriever


def test_property_retriever_casual_phrases() -> None:
    retriever = GodotPropertyRetriever.load()
    report = run_property_benchmark(retriever)
    assert report["num_queries"] == 20
    assert report["recall_at_3"] >= 0.85, f"Recall@3 too low: {report}"


def test_license_whitelist() -> None:
    assert is_license_allowed("MIT") is True
    assert is_license_allowed("Apache-2.0") is True
    assert is_license_allowed("CC0-1.0") is True
    assert is_license_allowed("GPL-3.0") is False
    assert is_license_allowed("AGPL-3.0") is False
    assert is_license_allowed("NOASSERTION") is False
    assert is_license_allowed(None) is False


def test_config_version_5_godot4_filter(tmp_path: Path) -> None:
    gd4_dir = tmp_path / "proj_v4"
    gd4_sub = gd4_dir / "scripts"
    gd4_sub.mkdir(parents=True)
    (gd4_dir / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    gd4_file = gd4_sub / "player.gd"
    gd4_file.write_text("extends CharacterBody2D\n", encoding="utf-8")
    assert is_godot4_project(gd4_file, tmp_path) is True

    gd3_dir = tmp_path / "proj_v3"
    gd3_sub = gd3_dir / "scripts"
    gd3_sub.mkdir(parents=True)
    (gd3_dir / "project.godot").write_text("config_version=4\n", encoding="utf-8")
    gd3_file = gd3_sub / "old_player.gd"
    gd3_file.write_text("extends KinematicBody2D\n", encoding="utf-8")
    assert is_godot4_project(gd3_file, tmp_path) is False


def test_cleaning_gates_and_quality_scorer() -> None:
    stub = "extends Node\nfunc _ready():\n\tpass\nfunc _process(_d):\n\tpass\n"
    assert is_boilerplate_or_stub(stub) is True
    assert is_test_or_harness_file("test/unit/test_player.gd", "extends Node\n") is True
    assert is_test_or_harness_file("scripts/check.gd", "extends BlastTest\nfunc foo(): pass\n") is True
    assert is_test_or_harness_file("scripts/check.gd", "extends GdUnitTestSuite\n") is True
    assert is_test_or_harness_file("scripts/player.gd", "extends CharacterBody2D\n") is False
    assert is_generated_dto_or_schema("generated/user.gd", "extends RefCounted\n") is True
    assert is_generated_dto_or_schema("api/user.gd", "extends TwitchData\n") is True
    dto_code = "extends RefCounted\nstatic func from_json(d):\n\treturn null\nfunc to_dict():\n\treturn {}\n"
    assert is_generated_dto_or_schema("models/user.gd", dto_code) is True
    assert is_generated_dto_or_schema("scripts/player.gd", "extends CharacterBody2D\nfunc _physics_process(_d):\n\tpass\n") is False

    table = "extends Node\nconst DATA = [\n" + "\n".join(f"\t{i}," for i in range(30)) + "\n]\n"
    assert is_data_table_dump(table) is True

    auto_gen = "# This file is auto-generated. Do not edit.\nextends Node\n" + "var x = 1\n" * 15
    assert is_comment_or_noise_heavy(auto_gen) is True

    idiomatic = """## Typed Godot 4 character controller.
class_name HeroBody
extends CharacterBody2D

signal damaged(amount: int)
@export var speed: float = 220.0
@onready var sprite: Sprite2D = $Sprite2D

func _physics_process(_delta: float) -> void:
\tvar dir: Vector2 = Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = dir * speed
\tawait get_tree().process_frame
\tmove_and_slide()
"""
    score, tier = compute_godot4_quality_score(idiomatic)
    assert score >= 0.50
    assert tier == "gold"


def test_minhash_near_duplicate_detection() -> None:
    base = """extends CharacterBody2D

@export var speed: float = 240.0
@export var jump_velocity: float = -400.0
var gravity: float = 980.0

func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity.y += gravity * delta
\tif Input.is_action_just_pressed("ui_accept") and is_on_floor():
\t\tvelocity.y = jump_velocity
\tvar direction: float = Input.get_axis("ui_left", "ui_right")
\tif direction:
\t\tvelocity.x = direction * speed
\telse:
\t\tvelocity.x = move_toward(velocity.x, 0.0, speed)
\tmove_and_slide()
"""
    # Slightly tweaked comment/whitespace/number clone
    near_clone = base.replace("240.0", "260.0").replace("gravity: float = 980.0", "gravity: float = 980.0 # custom")
    different = """extends CanvasLayer

signal menu_closed
@onready var label: Label = $Label
@onready var close_btn: Button = $CloseButton

func _ready() -> void:
\tclose_btn.pressed.connect(_on_close_pressed)
\tlabel.text = "Paused"

func _on_close_pressed() -> void:
\tvisible = false
\tmenu_closed.emit()
"""
    dedup = MinHashDeduplicator(num_perm=64, bands=16, threshold=0.80, seed=42)
    is_dup1, _ = dedup.check_and_add(base)
    is_dup2, _ = dedup.check_and_add(near_clone)
    is_dup3, _ = dedup.check_and_add(different)
    assert is_dup1 is False
    assert is_dup2 is True
    assert is_dup3 is False


def test_qwen_fim_span_generation() -> None:
    sample = """extends CharacterBody2D

@export var speed: float = 240.0


func _physics_process(_delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = direction * speed
\tif direction.x != 0.0:
\t\trotation = direction.angle()
\tmove_and_slide()
"""
    fim_rows = make_fim_examples(sample, "scripts/player.gd", "demo", "MIT", max_spans=2, seed=7)
    assert len(fim_rows) >= 1
    text = fim_rows[0]["text"]
    assert text.startswith("<|fim_prefix|>")
    assert "<|fim_suffix|>" in text
    assert "<|fim_middle|>" in text
    assert text.endswith("<|endoftext|>")


def test_programmatic_gd3_repair_and_architect_sft_pairs() -> None:
    clean = """extends CharacterBody2D

@export var speed: float = 240.0
@onready var sprite: Sprite2D = $Sprite2D


func _physics_process(_delta: float) -> void:
\tvar direction := Input.get_vector("ui_left", "ui_right", "ui_up", "ui_down")
\tvelocity = direction * speed
\tmove_and_slide()
"""
    assert check_script_static(clean, "res://scripts/player.gd").valid is True
    pair = generate_gd3_repair_pair(clean, "scripts/player.gd", max_bugs=3, seed=42)
    assert pair is not None
    assert "Detected errors:" in pair["messages"][1]["content"]
    assert clean.strip() in pair["messages"][2]["content"]

    arch_pairs = generate_architect_plan_sft_pairs()
    assert len(arch_pairs) >= 12
    for row in arch_pairs:
        parsed = json.loads(row["messages"][2]["content"])
        ArchitecturePlan.model_validate(parsed)
