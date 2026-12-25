"""Unit tests for Round-3 cleaning gates and quarantined Batch-4 expansion vault invariants."""

from __future__ import annotations

import json
from pathlib import Path

from ml.data_cleaning import (
    has_misplaced_file_annotation,
    is_editor_plugin_plumbing,
    is_heavy_preload_or_asset_manifest,
    is_standalone_checkable,
)
from ml.farm_clean_expansion import (
    BASE_SPLIT_PATH,
    EXP_AUDIT_PATH,
    EXP_SPLIT_PATH,
    EXP_TRAIN_JSONL,
    EXP_VAL_JSONL,
)
from ml.veteran_scorer import score_veteran_idioms


def test_misplaced_file_annotation_gate() -> None:
    good = "@tool\nextends Node2D\nfunc _ready() -> void:\n\tpass\n"
    bad_after = "extends CanvasLayer\n@tool\nfunc _ready() -> void:\n\tpass\n"
    bad_icon = "extends Node2D\n@icon('res://icon.svg')\n"
    bad_fake = "extends Node\n@tool_node\nvar x := 1\n"
    bad_fake2 = "extends Resource\n@export_string var title: String\n"
    assert has_misplaced_file_annotation(good) is False
    assert has_misplaced_file_annotation(bad_after) is True
    assert has_misplaced_file_annotation(bad_icon) is True
    assert has_misplaced_file_annotation(bad_fake) is True
    assert has_misplaced_file_annotation(bad_fake2) is True


def test_editor_plugin_plumbing_gate() -> None:
    assert is_editor_plugin_plumbing("addons/foo/plugin.gd", "extends EditorPlugin\n") is True
    assert is_editor_plugin_plumbing("addons/foo/insp.gd", "extends EditorInspectorPlugin\n") is True
    assert is_editor_plugin_plumbing("scripts/player.gd", "extends CharacterBody2D\n") is False


def test_heavy_preload_manifest_gate() -> None:
    many = "\n".join(f'const S{i} = preload("res://a{i}.tscn")' for i in range(6)) + "\nextends Node\n"
    light = 'extends Node\nconst X = preload("res://x.tscn")\n' + "\n".join(f"var v{i} := {i}" for i in range(12))
    assert is_heavy_preload_or_asset_manifest(many) is True
    assert is_heavy_preload_or_asset_manifest(light) is False


def test_standalone_checkable_gate() -> None:
    ok = "extends CharacterBody2D\n@export var speed: float = 200.0\nfunc _physics_process(_d: float) -> void:\n\tmove_and_slide()\n"
    has_preload = 'extends Node2D\nconst X = preload("res://x.tscn")\n'
    custom_base = "extends MyCustomBaseClass\nfunc foo() -> void:\n\tpass\n"
    assert is_standalone_checkable(ok) is True
    assert is_standalone_checkable(has_preload) is False
    assert is_standalone_checkable(custom_base) is False


def test_expansion_vault_hygiene_and_isolation() -> None:
    assert EXP_AUDIT_PATH.is_file(), "Run `python -m ml.farm_clean_expansion` first."
    audit = json.loads(EXP_AUDIT_PATH.read_text(encoding="utf-8"))
    exp_split = json.loads(EXP_SPLIT_PATH.read_text(encoding="utf-8"))
    base_split = json.loads(BASE_SPLIT_PATH.read_text(encoding="utf-8"))

    assert audit["overlap_internal_count"] == 0
    assert audit["overlap_with_base_vault_count"] == 0
    assert audit["accepted_total_files"] > 0

    base_repos = set(base_split["train_repos"]) | set(base_split["val_repos"])
    exp_train_repos = set(exp_split["train_repos"])
    exp_val_repos = set(exp_split["val_repos"])
    assert len(exp_train_repos & exp_val_repos) == 0
    assert len((exp_train_repos | exp_val_repos) & base_repos) == 0

    # Spot-check zero anti-patterns & zero misplaced annotations in exported JSONL
    for p in (EXP_TRAIN_JSONL, EXP_VAL_JSONL):
        lines = [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for row in lines[:200]:
            code = row["content"]
            assert has_misplaced_file_annotation(code) is False
            assert not score_veteran_idioms(code).anti_patterns
