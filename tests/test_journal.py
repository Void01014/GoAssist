"""Tests for the living Microsoft Word engineering journal (`ml/engineering_journal.py`)."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from ml.engineering_journal import (
    DEFAULT_DOCX_PATH,
    DEFAULT_LEDGER_PATH,
    FailedItem,
    append_entry,
    load_entries,
    render_journal_docx,
)


def test_default_journal_docx_contains_all_seed_entries() -> None:
    entries = load_entries(DEFAULT_LEDGER_PATH)
    assert len(entries) >= 8
    saved = render_journal_docx(entries, DEFAULT_DOCX_PATH)
    assert saved.is_file()

    doc = Document(str(saved))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    for i in range(1, 9):
        assert f"ENTRY-{i:02d}" in full_text
    # Expect milestone table + index table + failure tables
    assert len(doc.tables) >= 10


def test_append_entry_preserves_history_and_rerenders(tmp_path: Path) -> None:
    ledger = tmp_path / "journal.json"
    out_docx = tmp_path / "journal.docx"
    seed = load_entries(ledger)
    assert len(seed) == 8

    new_entry, saved = append_entry(
        title="Test Milestone Entry",
        phase="Data Milestone 2",
        tag="Experiment",
        context="Running automated append verification.",
        thoughts=["First thought", "Second thought"],
        failed_items=[FailedItem(experiment_or_bug="Smoke bug", what_went_wrong="OOM", lesson_or_fix="Lower batch")],
        succeeded=["Appended cleanly"],
        next_decision="Proceed to ablation",
        ledger_path=ledger,
        docx_path=out_docx,
    )
    assert new_entry.entry_id == "ENTRY-09"
    assert saved == out_docx
    reloaded = load_entries(ledger)
    assert len(reloaded) == 9
    assert reloaded[0].entry_id == "ENTRY-01"

    doc = Document(str(out_docx))
    joined = "\n".join(p.text for p in doc.paragraphs)
    assert "ENTRY-09" in joined
    assert "Test Milestone Entry" in joined
