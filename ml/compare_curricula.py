"""Side-by-Side Automated Audit comparing Curriculum v1 vs. Curriculum v2."""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

V1_DIR = Path(__file__).resolve().parent / "data" / "curriculum"
V2_DIR = Path(__file__).resolve().parent / "data" / "curriculum_v2"
AUDIT_OUT = Path(__file__).resolve().parent / "artifacts" / "curriculum_v1_vs_v2_audit.json"

_ORPHAN_CONT_RE = re.compile(r"^\s*(?:elif\b|else\s*:)")


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _count_nodes(tree: Any) -> int:
    if not isinstance(tree, dict):
        return 0
    if "children" in tree and isinstance(tree["children"], list):
        return 1 + sum(_count_nodes(c) for c in tree["children"])
    # v1 flat context dicts
    return 2 if "target_existing_node" in tree else 1


def _audit_dir(cur_dir: Path) -> dict[str, Any]:
    stats = json.loads((cur_dir / "curriculum_stats.json").read_text(encoding="utf-8"))

    # 1. Ex 1: FIM orphaned `elif`/`else:` suffixes (sample up to 4000 rows for speed)
    ex1_rows = _iter_jsonl(cur_dir / "ex1_smart_fim_train.jsonl")
    orphan_fim = 0
    for r in ex1_rows[:4000]:
        text = str(r.get("text", ""))
        if "<|fim_suffix|>" in text and "<|fim_middle|>" in text:
            suf = text.split("<|fim_suffix|>", 1)[1].split("<|fim_middle|>", 1)[0]
            first_nb = next((ln for ln in suf.splitlines() if ln.strip()), "")
            if _ORPHAN_CONT_RE.match(first_nb):
                orphan_fim += 1

    # 2. Ex 2: Median assistant line count (dense focused scripts vs bloated copy-paste)
    ex2_rows = _iter_jsonl(cur_dir / "ex2_repair_train.jsonl")
    ex2_lines = [len(str(r["messages"][2]["content"]).splitlines()) for r in ex2_rows if "messages" in r]
    ex2_refactors = sum(1 for r in ex2_rows if "refactor" in str(r.get("exercise", "")))

    # 3. Ex 3: Architectural smell review rows
    ex3_rows = _iter_jsonl(cur_dir / "ex3_review_train.jsonl")
    ex3_arch = sum(1 for r in ex3_rows if "arch_smell" in str(r.get("exercise", "")))

    # 4. Ex 4: Contradictory identical prompts + average SceneTree size
    ex4_rows = _iter_jsonl(cur_dir / "ex4_mcp_tools_train.jsonl")
    prompt_to_answers: dict[str, set[str]] = defaultdict(set)
    tree_sizes: list[int] = []
    for r in ex4_rows:
        u = str(r["messages"][1]["content"])
        a = str(r["messages"][2]["content"])
        # Compare by core Request line to catch semantic contradictions
        req_line = next((ln for ln in u.splitlines() if ln.startswith("Request:")), u)
        prompt_to_answers[req_line].add(a)
        if "node_count" in r:
            tree_sizes.append(int(r["node_count"]))
        else:
            st_line = next((ln for ln in u.splitlines() if ln.startswith("SceneTree:")), "")
            if st_line:
                try:
                    tree_obj = json.loads(st_line.split("SceneTree:", 1)[1].strip())
                    tree_sizes.append(_count_nodes(tree_obj))
                except Exception:
                    tree_sizes.append(1)

    contradictory_reqs = sum(1 for ans_set in prompt_to_answers.values() if len(ans_set) > 1)

    # 5. Ex 5: Veteran style preference share
    ex5_rows = _iter_jsonl(cur_dir / "ex5_dpo_bootstrap_train.jsonl")
    ex5_vet = sum(1 for r in ex5_rows if "veteran_style" in str(r.get("exercise", "")))

    return {
        "repo_overlap_count": stats.get("repo_overlap_count", -1),
        "ex1_train_rows": len(ex1_rows),
        "ex1_orphan_suffix_in_first_4k": orphan_fim,
        "ex2_train_rows": len(ex2_rows),
        "ex2_median_lines": round(float(statistics.median(ex2_lines)), 1) if ex2_lines else 0.0,
        "ex2_veteran_refactors": ex2_refactors,
        "ex3_train_rows": len(ex3_rows),
        "ex3_arch_smell_rows": ex3_arch,
        "ex4_train_rows": len(ex4_rows),
        "ex4_contradictory_request_lines": contradictory_reqs,
        "ex4_avg_scene_tree_nodes": round(sum(tree_sizes) / max(1, len(tree_sizes)), 2),
        "ex5_train_rows": len(ex5_rows),
        "ex5_veteran_style_pairs": ex5_vet,
    }


def main() -> None:
    report = {
        "v1": _audit_dir(V1_DIR),
        "v2": _audit_dir(V2_DIR),
    }
    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Curriculum v1 vs. v2 Automated Audit ===")
    for k in report["v1"]:
        print(f"  {k:<34}  v1={report['v1'][k]!s:<10}  v2={report['v2'][k]!s}")
    print(f"Saved audit report to {AUDIT_OUT}")


if __name__ == "__main__":
    main()
