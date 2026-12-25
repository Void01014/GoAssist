"""Regression tests for headless_sim.py false-negative fixes on real Godot 4.7.2."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.headless_sim import DEFAULT_GODOT_BIN, _discover_child_specs, simulate_script_headless

HAS_GODOT = Path(DEFAULT_GODOT_BIN).is_file()


def test_discover_child_specs_handles_unique_names_casts_and_suffixes() -> None:
    code = (
        "extends CanvasLayer\n"
        "@onready var lbl: Label = %ScoreLabel\n"
        "var _spawn_timer: Timer = null\n"
        "func _ready() -> void:\n"
        '\t_spawn_timer = get_node_or_null("SpawnTimer") as Timer\n'
        '\tvar sfx = $FootstepSFX\n'
        "\tvar btn := %StartButton\n"
    )
    specs = _discover_child_specs(code, "CanvasLayer")
    assert specs["ScoreLabel"] == "Label"
    assert specs["SpawnTimer"] == "Timer"
    assert specs["FootstepSFX"] == "AudioStreamPlayer2D"
    assert specs["StartButton"] == "Button"


@pytest.mark.skipif(not HAS_GODOT, reason="Local Godot 4.7.2 binary required")
def test_headless_sim_unique_name_nodes_pass() -> None:
    code = (
        "extends Control\n"
        "@onready var score: Label = %ScoreLabel\n"
        "@onready var btn: Button = %StartButton\n"
        "func _ready() -> void:\n"
        '\tscore.text = "0"\n'
        "\tbtn.disabled = false\n"
    )
    sim = simulate_script_headless(code, godot_bin=DEFAULT_GODOT_BIN, frames=10)
    assert sim.passed, f"Expected pass, got: {sim.runtime_errors}"


@pytest.mark.skipif(not HAS_GODOT, reason="Local Godot 4.7.2 binary required")
def test_headless_sim_typed_timer_child_passes() -> None:
    code = (
        "extends Node2D\n"
        "var _spawn_timer: Timer = null\n"
        "func _ready() -> void:\n"
        '\t_spawn_timer = get_node_or_null("SpawnTimer") as Timer\n'
        "\tif _spawn_timer != null:\n"
        "\t\t_spawn_timer.start()\n"
    )
    sim = simulate_script_headless(code, godot_bin=DEFAULT_GODOT_BIN, frames=10)
    assert sim.passed, f"Expected pass, got: {sim.runtime_errors}"


@pytest.mark.skipif(not HAS_GODOT, reason="Local Godot 4.7.2 binary required")
def test_headless_sim_refcounted_required_init_arg_passes() -> None:
    code = (
        "extends RefCounted\n"
        "var _step: float = 0.0\n"
        "func _init(fixed_step: float) -> void:\n"
        "\t_step = fixed_step\n"
    )
    sim = simulate_script_headless(code, godot_bin=DEFAULT_GODOT_BIN, frames=6)
    assert sim.passed, f"Expected pass, got: {sim.runtime_errors}"
