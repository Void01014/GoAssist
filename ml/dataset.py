"""Reproducible Godot 4 Intent & Complexity dataset generator (>=1,500 EN/FR examples)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

ML_DATA_DIR = Path(__file__).resolve().parent / "data"

INTENT_CLASSES: list[str] = [
    "scene_node_creation",
    "physics_movement_script",
    "signals_and_ui",
    "debugging_error_fix",
    "architecture_question",
]

# Curated non-synthetic canonical prompts (EN + FR) per class
_CURATED_REAL_PATTERNS: list[tuple[str, str, str]] = [
    ("Add a Sprite2D and Camera2D under the Player node with smoothing enabled", "scene_node_creation", "low"),
    ("Create a Timer node named SpawnTimer with wait_time 2.0 and autostart true", "scene_node_creation", "low"),
    ("Ajoute un noeud Area2D avec un CollisionShape2D pour une zone de dégâts", "scene_node_creation", "low"),
    ("Build a scene hierarchy with Node2D root, TileMapLayer, and AudioStreamPlayer2D", "scene_node_creation", "medium"),
    ("Créer un AnimationPlayer et un AnimatedSprite2D sous mon ennemi dans la scène", "scene_node_creation", "medium"),
    ("Create a 2D player CharacterBody2D with CollisionShape2D and WASD movement script", "physics_movement_script", "medium"),
    ("Write a Godot 4 platformer script with gravity, coyote time, jump, and move_and_slide()", "physics_movement_script", "high"),
    ("Écris un script GDScript 4 de déplacement ZQSD et dash sur CharacterBody2D", "physics_movement_script", "medium"),
    ("Configure a RigidBody2D projectile that applies central impulse on spawn", "physics_movement_script", "medium"),
    ("Ajoute la physique de saut et gravité 3D avec CharacterBody3D et input directionnel", "physics_movement_script", "high"),
    ("Add a CanvasLayer HUD with ScoreLabel and StartButton connected via pressed signal", "signals_and_ui", "medium"),
    ("Connect Area2D body_entered signal to update health bar ProgressBar in UI", "signals_and_ui", "medium"),
    ("Créer un menu pause avec VBoxContainer, Bouton Reprendre et signal pressed en Godot 4", "signals_and_ui", "medium"),
    ("Create a dialogue RichTextLabel with BBCode enabled and meta_clicked signal handler", "signals_and_ui", "high"),
    ("Émettre un signal personnalisé health_changed(new_hp: int) vers mon interface HUD", "signals_and_ui", "low"),
    ("Fix my Godot 3 script using yield() and onready var so it compiles cleanly in Godot 4", "debugging_error_fix", "medium"),
    ("Why does move_and_slide(velocity, Vector2.UP) throw Too many arguments in Godot 4?", "debugging_error_fix", "low"),
    ("Corrige cette erreur: Invalid call. Nonexistent function 'instance' in base PackedScene", "debugging_error_fix", "low"),
    ("My Player script crashes with Attempt to call function 'play' in base 'null instance'", "debugging_error_fix", "medium"),
    ("Mon signal .connect(\"timeout\", self, \"_on_timer\") ne fonctionne plus sur Godot 4.3", "debugging_error_fix", "medium"),
    ("What is the recommended pattern for an EventBus autoload vs local signals in Godot 4?", "architecture_question", "medium"),
    ("How should I structure a finite state machine for a CharacterBody2D enemy in Godot 4?", "architecture_question", "high"),
    ("Quelle est la différence entre CharacterBody2D, RigidBody2D et Area2D ?", "architecture_question", "low"),
    ("Why is editing .tscn files directly risky compared to SceneTree API mutations?", "architecture_question", "low"),
    ("Comment organiser un projet Godot 4 modulaire avec Composition et Resources personnalisées ?", "architecture_question", "high"),
]

_TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "scene_node_creation": [
        ("Create a {node} named {name} under {parent} with {prop}", "low"),
        ("Add a {node} child to {parent} and configure {prop}", "low"),
        ("Instantiate {node} '{name}' inside {parent} alongside a {child}", "medium"),
        ("Set up a Godot 4 scene tree with {parent} containing {node} and {child}", "medium"),
        ("Build a reusable {node} hierarchy '{name}' with {child} and {prop}", "high"),
        ("Ajoute un nœud {node} nommé {name} sous {parent} avec {prop}", "low"),
        ("Créer une scène avec {parent}, un {node} '{name}' et un {child}", "medium"),
        ("Place un {node} dans la scène courante et configure {prop}", "low"),
    ],
    "physics_movement_script": [
        ("Write a Godot 4 {body} movement script using {input_fn} and move_and_slide()", "medium"),
        ("Create a {body} controller with {mechanic}, @export speed, and smooth acceleration", "medium"),
        ("Implement top-down {input_fn} movement and {mechanic} for {body} in GDScript 4", "medium"),
        ("Build a 2D platformer {body} with {mechanic}, coyote time, and jump buffering", "high"),
        ("Add {mechanic} physics logic to {body} using velocity and delta", "low"),
        ("Écris un script GDScript 4 pour {body} avec {mechanic} et {input_fn}", "medium"),
        ("Code un déplacement fluide {mechanic} sur {body} avec move_and_slide()", "medium"),
        ("Ajoute un système de {mechanic} et gravité pour mon {body} en Godot 4", "high"),
    ],
    "signals_and_ui": [
        ("Create a {ui_root} UI with {ui_child} and connect {sig} to {handler}", "medium"),
        ("Add a {ui_child} inside {ui_root} that updates when {sig} is emitted", "low"),
        ("Wire {sig} signal using Godot 4 Callable .connect() to update {ui_child}", "medium"),
        ("Build an interactive {ui_root} menu with {ui_child}, theme styling, and {sig}", "high"),
        ("Emit custom signal {sig} from Player and display it in {ui_child}", "medium"),
        ("Créer une interface {ui_root} avec {ui_child} connectée au signal {sig}", "medium"),
        ("Connecte le signal {sig} vers {handler} pour rafraîchir mon {ui_child}", "low"),
        ("Construis un HUD {ui_root} réactif avec {ui_child} et signal {sig}", "high"),
    ],
    "debugging_error_fix": [
        ("Fix Godot 4 error '{err}' in {script_ctx}", "medium"),
        ("Debug why {gd3_api} fails in Godot 4.3 inside {script_ctx}", "low"),
        ("Migrate legacy Godot 3 code using {gd3_api} to valid GDScript 4 in {script_ctx}", "medium"),
        ("My game crashes on {err} when accessing {script_ctx}; how do I repair it?", "high"),
        ("Resolve static check failure '{err}' caused by {gd3_api}", "low"),
        ("Corrige l'erreur '{err}' dans mon script {script_ctx} sous Godot 4", "medium"),
        ("Pourquoi {gd3_api} provoque '{err}' dans {script_ctx} ?", "low"),
        ("Répare ce bug Godot 4 : '{err}' lors de l'appel à {script_ctx}", "high"),
    ],
    "architecture_question": [
        ("What is the best practice in Godot 4 for {topic}?", "medium"),
        ("How should I structure {topic} in a scalable Godot 4 project?", "high"),
        ("Explain the difference between {pair} in Godot 4 architecture", "low"),
        ("Why does Godot 4 recommend {topic} instead of {pair}?", "medium"),
        ("When should I choose {pair} for {topic}?", "low"),
        ("Quelle est la meilleure architecture Godot 4 pour gérer {topic} ?", "medium"),
        ("Comment structurer proprement {topic} plutôt que {pair} en Godot 4 ?", "high"),
        ("Explique la différence entre {pair} dans Godot 4", "low"),
    ],
}

_SLOTS: dict[str, list[str]] = {
    "node": ["Sprite2D", "Camera2D", "Timer", "Area2D", "AudioStreamPlayer2D", "PointLight2D", "AnimationPlayer", "Marker2D", "RayCast2D"],
    "name": ["Hero", "EnemySpawner", "Hitbox", "MainCam", "RespawnTimer", "CoinPickup", "FootstepSFX", "MuzzlePoint"],
    "parent": [".", "Player", "LevelRoot", "Enemies", "World2D"],
    "child": ["CollisionShape2D", "Sprite2D", "Timer", "AnimationPlayer", "AudioStreamPlayer2D"],
    "prop": ["position Vector2(100, 50)", "wait_time = 1.5", "zoom = Vector2(2, 2)", "position_smoothing_enabled = true", "one_shot = true"],
    "body": ["CharacterBody2D", "CharacterBody3D", "RigidBody2D"],
    "input_fn": ["Input.get_vector()", "Input.get_axis()", "WASD actions", "ZQSD controls"],
    "mechanic": ["8-directional movement", "double jump and gravity", "dash cooldown", "knockback impulse", "wall slide"],
    "ui_root": ["CanvasLayer", "Control", "PanelContainer", "VBoxContainer"],
    "ui_child": ["Button", "Label", "RichTextLabel", "ProgressBar", "HBoxContainer"],
    "sig": ["pressed", "timeout", "body_entered", "health_changed", "animation_finished", "score_updated"],
    "handler": ["_on_start_pressed", "_on_score_changed", "_on_body_entered", "_on_timer_timeout"],
    "err": [
        "Too many arguments for move_and_slide()",
        "Identifier 'yield' not declared",
        "Invalid get index on null instance",
        "Unexpected 'export' in class body",
        "Nonexistent function 'instance' in base PackedScene",
        "Node not found: $Sprite",
    ],
    "gd3_api": ["yield()", "KinematicBody2D", "export var", "onready var", ".instance()", ".connect('sig', self, 'fn')", "Spatial"],
    "script_ctx": ["player.gd", "enemy_ai.gd", "spawner.gd", "_physics_process()", "_ready() callback"],
    "topic": [
        "state machines for enemies",
        "autoload EventBus vs direct signals",
        "custom Resource inventory data",
        "component-based entity composition",
        "scene switching and async loading",
    ],
    "pair": [
        "Area2D vs CharacterBody2D",
        "Resource vs Node composition",
        "Callable signals vs direct method calls",
        "@onready vs _ready() get_node()",
        "TileMapLayer vs StaticBody2D",
    ],
}


def generate_dataset(total_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a stratified, bilingual (EN/FR) labeled dataset of >=1,200 Godot 4 prompts."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    for text, intent, complexity in _CURATED_REAL_PATTERNS:
        records.append(
            {
                "text": text,
                "intent": intent,
                "complexity": complexity,
                "language": "fr" if any(w in text.lower() for w in ("ajoute", "écris", "créer", "corrige", "quelle", "comment", "mon ")) else "en",
                "is_synthetic": False,
            }
        )

    per_class = total_samples // len(INTENT_CLASSES)
    seen_texts = {r["text"] for r in records}

    for intent in INTENT_CLASSES:
        existing_for_class = sum(1 for r in records if r["intent"] == intent)
        needed = per_class - existing_for_class
        templates = _TEMPLATES[intent]
        attempts = 0
        while needed > 0 and attempts < per_class * 20:
            attempts += 1
            tpl, base_complexity = rng.choice(templates)
            filled = tpl.format(**{k: rng.choice(v) for k, v in _SLOTS.items()})
            # Add realistic phrasing variation so synthetic samples cover diverse surface forms
            suffix = rng.choice(["", " in Godot 4.3", " please", " with type hints", " (GDScript 4)"])
            text = f"{filled}{suffix}".strip()
            if text in seen_texts:
                continue
            seen_texts.add(text)
            lang = "fr" if any(w in text.lower() for w in ("ajoute", "créer", "écris", "corrige", "pourquoi", "quelle", "comment", "connecte", "construis", "explique", "répare", "code un")) else "en"
            records.append(
                {
                    "text": text,
                    "intent": intent,
                    "complexity": base_complexity,
                    "language": lang,
                    "is_synthetic": True,
                }
            )
            needed -= 1

    df = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["sample_id"] = [f"go_{i:04d}" for i in range(len(df))]
    return df


def split_and_save_dataset(
    df: pd.DataFrame,
    out_dir: Path | str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified 70/15/15 train/val/test split saved as Parquet and CSV."""
    target_dir = Path(out_dir) if out_dir else ML_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["intent"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["intent"], random_state=seed
    )

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, split_df in splits.items():
        clean = split_df.reset_index(drop=True)
        clean.to_parquet(target_dir / f"{name}.parquet", index=False)
        clean.to_csv(target_dir / f"{name}.csv", index=False)

    return {
        "total_rows": len(df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "out_dir": str(target_dir),
        "class_counts": df["intent"].value_counts().to_dict(),
    }


if __name__ == "__main__":
    generated = generate_dataset(total_samples=1500)
    info = split_and_save_dataset(generated)
    print("Dataset generated:", info)
