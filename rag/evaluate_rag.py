"""20-Question Godot 4 RAG Evaluation Benchmark computing Recall@k and MRR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag.retriever import GodotRAGRetriever, get_default_retriever

BENCHMARK_QUERIES: list[tuple[str, str]] = [
    ("CharacterBody2D move_and_slide velocity zero arguments", "CharacterBody2D"),
    ("How to check is_on_floor in 2D character controller", "CharacterBody2D"),
    ("RigidBody2D apply_impulse linear_velocity gravity_scale", "RigidBody2D"),
    ("Area2D body_entered signal pickup trigger", "Area2D"),
    ("Area2D get_overlapping_bodies", "Area2D"),
    ("CollisionShape2D disabled set_deferred Shape2D", "CollisionShape2D"),
    ("Sprite2D flip_h texture sprite sheet hframes", "Sprite2D"),
    ("AnimatedSprite2D play animation_finished sprite_frames", "AnimatedSprite2D"),
    ("Camera2D make_current position_smoothing_enabled zoom", "Camera2D"),
    ("Timer timeout wait_time one_shot autostart", "Timer"),
    ("Control set_anchors_preset custom_minimum_size gui_input", "Control"),
    ("CanvasLayer HUD draw layer independent Camera2D", "CanvasLayer"),
    ("RichTextLabel bbcode_enabled meta_clicked append_text", "RichTextLabel"),
    ("Button pressed signal toggle_mode text", "Button"),
    ("AnimationPlayer play animation_finished speed_scale", "AnimationPlayer"),
    ("AudioStreamPlayer2D positional audio max_distance play", "AudioStreamPlayer2D"),
    ("Node2D look_at global_position transform rotation", "Node2D"),
    ("Godot 4 Signal connect Callable emit await", "Signal"),
    ("Input get_vector normalized 8-directional movement is_action_just_pressed", "Input"),
    ("Godot 3 yield export onready KinematicBody2D migration to Godot 4", "GDScript_4_Migration_CheatSheet"),
]


def evaluate_rag(retriever: GodotRAGRetriever | None = None, top_k: int = 5) -> dict[str, Any]:
    ret = retriever or get_default_retriever()
    n = len(BENCHMARK_QUERIES)
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    rr_sum = 0.0
    details: list[dict[str, Any]] = []

    for query, expected_class in BENCHMARK_QUERIES:
        results = ret.search(query, top_k=top_k)
        ranked_classes = [r.class_name for r in results]
        rank: int | None = None
        for idx, cls_name in enumerate(ranked_classes, start=1):
            if cls_name == expected_class:
                rank = idx
                break
        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        if rank is not None and rank <= 5:
            hits_at_5 += 1
        if rank is not None:
            rr_sum += 1.0 / rank

        details.append(
            {
                "query": query,
                "expected": expected_class,
                "rank": rank,
                "top3": ranked_classes[:3],
            }
        )

    report = {
        "num_queries": n,
        "collection_chunks": ret.count(),
        "recall_at_1": round(hits_at_1 / n, 4),
        "recall_at_3": round(hits_at_3 / n, 4),
        "recall_at_5": round(hits_at_5 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "details": details,
    }
    return report


def main() -> None:
    report = evaluate_rag()
    out_path = Path(__file__).resolve().parent / "eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"RAG Eval (n={report['num_queries']}, chunks={report['collection_chunks']}): "
        f"Recall@1={report['recall_at_1']:.2%}, Recall@3={report['recall_at_3']:.2%}, "
        f"Recall@5={report['recall_at_5']:.2%}, MRR={report['mrr']:.4f}"
    )


if __name__ == "__main__":
    main()
