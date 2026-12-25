"""Unit tests for Data Milestone 2B: Context Windowing, Tail-NLL Math, and Curriculum v2.5 Invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ml.filter_surprise_v2_5 import (
    compute_tail_middle_nll_from_logits,
    filter_goldilocks_spans,
    select_stratified_pool,
    window_fim_span,
)


def test_window_fim_span_preserves_headers_and_middle() -> None:
    filler = "\n".join(f"\tvar filler_{i}: int = {i}" for i in range(180))
    raw = (
        "<|fim_prefix|># file: scripts/hero.gd\n"
        "extends CharacterBody2D\n"
        "class_name WindowHero\n"
        "@export var speed: float = 240.0\n"
        f"{filler}\n"
        "func _physics_process(delta: float) -> void:\n"
        "\tvar dir := Input.get_vector('ui_left', 'ui_right', 'ui_up', 'ui_down')\n"
        "<|fim_suffix|>\tmove_and_slide()\n"
        f"{filler}\n"
        "<|fim_middle|>\tvelocity = dir * speed\n\tvelocity = velocity.normalized() * speed<|endoftext|>"
    )
    win = window_fim_span(raw, max_prefix_chars=1350, max_suffix_chars=700, max_middle_chars=850)
    assert win is not None
    assert len(win) < len(raw) // 2
    assert "extends CharacterBody2D" in win
    assert "class_name WindowHero" in win
    assert "func _physics_process" in win
    assert "<|fim_middle|>\tvelocity = dir * speed" in win

    # Oversized middle should be dropped cleanly
    too_big_mid = "<|fim_prefix|>extends Node\n<|fim_suffix|>\n<|fim_middle|>" + ("x" * 1000) + "<|endoftext|>"
    assert window_fim_span(too_big_mid, max_middle_chars=850) is None


def test_compute_tail_middle_nll_matches_full_sequence_exactly() -> None:
    torch.manual_seed(42)
    vocab = 32
    pad_id = 0
    marker = [28, 29]
    # Left-padded batch of 3 variable-length sequences (L=12)
    seqs = [
        [0, 0, 0, 0, 5, 6, 7, 28, 29, 10, 11, 12],
        [0, 0, 2, 3, 4, 28, 29, 13, 14, 15, 16, 17],
        [1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 20, 21],
    ]
    input_ids = torch.tensor(seqs, dtype=torch.long)
    full_logits = torch.randn(3, 12, vocab)

    # Full-sequence reference NLL per row
    expected: list[float] = []
    for b, s in enumerate(seqs):
        # Find marker end
        m_end = next(i + 2 for i in range(len(s) - 1) if s[i : i + 2] == marker)
        ref_nll = F.cross_entropy(full_logits[b, m_end - 1 : -1, :], input_ids[b, m_end:], reduction="mean")
        expected.append(float(ref_nll.item()))

    # Tail slice K=7 (covers indices [5..11], enough for longest target tail 5 + 1)
    tail_logits = full_logits[:, -7:, :]
    got = compute_tail_middle_nll_from_logits(tail_logits, input_ids, marker, pad_id)
    for g, e in zip(got, expected, strict=True):
        assert g is not None
        assert abs(g - e) < 1e-5


def test_select_stratified_pool_and_goldilocks_filter() -> None:
    rows = [
        {
            "repo": f"r{i % 4}",
            "path": f"s{i}.gd",
            "span_kind": "decl_block" if i % 5 == 0 else "func_body",
            "text": "<|fim_prefix|>extends Node\n<|fim_suffix|>\n<|fim_middle|>var x: int = 1234567890<|endoftext|>",
        }
        for i in range(40)
    ]
    pool, meta = select_stratified_pool(rows, limit=20, seed=7)
    assert len(pool) == 20
    assert meta["pool_body_spans"] >= 15

    scored = [{"text": "t", "middle_nll": float(i)} for i in range(1, 21)]
    kept, easy, noisy, q = filter_goldilocks_spans(scored, low_q=0.35, high_q=0.90)
    assert len(easy) > 0 and len(noisy) > 0 and len(kept) > 0
    assert all(q["low_thresh"] <= r["middle_nll"] <= q["high_thresh"] for r in kept)


def test_curriculum_v2_5_invariants_if_built() -> None:
    stats_path = Path("ml/data/curriculum_v2_5/curriculum_stats.json")
    if not stats_path.is_file():
        pytest.skip("curriculum_v2_5 not built yet")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["repo_overlap_count"] == 0
    ex1 = stats["exercises"]["ex1_smart_fim"]
    assert ex1["fim_middle_retention_at_1024"] == 1.0
    assert ex1["train_rows"] >= 1500
    assert ex1["val_rows"] >= 150
    v1_split = json.loads(Path("ml/data/curriculum/repo_split.json").read_text(encoding="utf-8"))
    v25_split = json.loads(Path("ml/data/curriculum_v2_5/repo_split.json").read_text(encoding="utf-8"))
    assert v1_split["train_repos"] == v25_split["train_repos"]
    assert v1_split["val_repos"] == v25_split["val_repos"]
