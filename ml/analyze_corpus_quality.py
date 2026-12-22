"""Empirical Noise Profiler for Godot 4 GDScript corpora.

Scans cloned repos (or checks exported JSONL datasets) to quantify boilerplate,
data-table dumps, comment-heavy files, near-duplicates, and Godot 4 idiom quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ml.data_cleaning import (
    MinHashDeduplicator,
    code_metrics,
    compute_godot4_quality_score,
    is_boilerplate_or_stub,
    is_comment_or_noise_heavy,
    is_data_table_dump,
)

DEFAULT_REPOS_DIR = Path(__file__).resolve().parent / "data" / "corpus" / "repos"
DEFAULT_AUDIT_OUT = Path(__file__).resolve().parent / "data" / "corpus" / "quality_audit.json"
DEFAULT_DEMO_DIR = Path(r"c:\Users\ycode\Desktop\Youcode\godot-demo-projects")
_SKIP_PARTS = {".godot", ".git", "gut", "gdUnit4", "gdUnit3", "goassist_bridge"}


def profile_repos(repos_dirs: list[Path], out_path: Path = DEFAULT_AUDIT_OUT) -> dict[str, Any]:
    total_files = 0
    exact_hashes: Counter[str] = Counter()
    hash_to_sample: dict[str, str] = {}
    minhash = MinHashDeduplicator(num_perm=64, bands=16, threshold=0.80)

    counts = {
        "boilerplate_or_stub": 0,
        "data_table_dump": 0,
        "comment_or_noise_heavy": 0,
        "near_duplicate": 0,
        "gold_tier": 0,
        "silver_tier": 0,
    }
    samples: dict[str, list[str]] = {
        "boilerplate_or_stub": [],
        "data_table_dump": [],
        "comment_or_noise_heavy": [],
    }
    scores: list[float] = []
    code_line_counts: list[int] = []

    for root in repos_dirs:
        if not root.is_dir():
            continue
        for gd_file in sorted(root.rglob("*.gd")):
            if not gd_file.is_file() or any(p in gd_file.parts for p in _SKIP_PARTS):
                continue
            try:
                content = gd_file.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue
            total_files += 1
            rel = str(gd_file.relative_to(root)).replace("\\", "/")

            h = hashlib.sha1(" ".join(content.split()).encode("utf-8")).hexdigest()
            exact_hashes[h] += 1
            hash_to_sample.setdefault(h, rel)

            m = code_metrics(content)
            code_line_counts.append(int(m["code_lines"]))
            score, tier = compute_godot4_quality_score(content)
            scores.append(score)
            counts["gold_tier" if tier == "gold" else "silver_tier"] += 1

            if is_boilerplate_or_stub(content):
                counts["boilerplate_or_stub"] += 1
                if len(samples["boilerplate_or_stub"]) < 5:
                    samples["boilerplate_or_stub"].append(rel)
            if is_data_table_dump(content):
                counts["data_table_dump"] += 1
                if len(samples["data_table_dump"]) < 5:
                    samples["data_table_dump"].append(rel)
            if is_comment_or_noise_heavy(content):
                counts["comment_or_noise_heavy"] += 1
                if len(samples["comment_or_noise_heavy"]) < 5:
                    samples["comment_or_noise_heavy"].append(rel)

            is_dup, _ = minhash.check_and_add(content)
            if is_dup:
                counts["near_duplicate"] += 1

    top_dups = [
        {"sample_path": hash_to_sample[h], "occurrences": c}
        for h, c in exact_hashes.most_common(10)
        if c > 1
    ]
    scores.sort()
    code_line_counts.sort()
    n = max(1, total_files)
    audit = {
        "total_gd_files_scanned": total_files,
        "noise_counts": counts,
        "noise_rates": {k: round(v / n, 4) for k, v in counts.items()},
        "quality_score_p50": scores[len(scores) // 2] if scores else 0.0,
        "quality_score_p90": scores[min(len(scores) - 1, int(len(scores) * 0.9))] if scores else 0.0,
        "code_lines_p50": code_line_counts[len(code_line_counts) // 2] if code_line_counts else 0,
        "code_lines_p90": code_line_counts[min(len(code_line_counts) - 1, int(len(code_line_counts) * 0.9))] if code_line_counts else 0,
        "top_exact_duplicates": top_dups,
        "low_value_samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def check_exported_dataset(jsonl_path: Path) -> dict[str, Any]:
    """Sanity-check exported CPT/FIM JSONL for residual boilerplate or data dumps."""
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bad_boilerplate = 0
    bad_data_table = 0
    gold_count = 0
    for r in rows:
        txt = str(r.get("text", ""))
        if r.get("repo") == "godot-4.7.2-classdb":
            continue
        if is_boilerplate_or_stub(txt, min_code_lines=10):
            bad_boilerplate += 1
        if is_data_table_dump(txt):
            bad_data_table += 1
        _, tier = compute_godot4_quality_score(txt)
        if tier == "gold":
            gold_count += 1
    return {
        "file": str(jsonl_path),
        "rows_checked": len(rows),
        "residual_boilerplate": bad_boilerplate,
        "residual_data_tables": bad_data_table,
        "gold_tier_rows": gold_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Godot 4 GDScript corpus quality and noise.")
    parser.add_argument("--repos-dir", default=str(DEFAULT_REPOS_DIR))
    parser.add_argument("--demo-dir", default=str(DEFAULT_DEMO_DIR))
    parser.add_argument("--check-output", action="store_true")
    args = parser.parse_args()

    if args.check_output:
        report = {
            "cpt_raw_train": check_exported_dataset(Path("ml/data/corpus/cpt_raw_train.jsonl")),
            "cpt_fim_gold_train": check_exported_dataset(Path("ml/data/corpus/cpt_fim_gold_train.jsonl")),
        }
        print(json.dumps(report, indent=2))
        return

    dirs = [Path(args.repos_dir)]
    if Path(args.demo_dir).is_dir():
        dirs.append(Path(args.demo_dir))
    audit = profile_repos(dirs)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
