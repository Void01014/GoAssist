"""Pure-CPU Full Balanced Overnight Curriculum Builder (`ml/data/curriculum_overnight/`).

Constructs a complete, non-truncated, leak-free 3-stage curriculum designed for
an overnight RTX 2000 Ada (8 GB) laptop training run ($0.00 cloud/API spend):

1. Stage 1 (`ex1_smart_fim_{train,val}.jsonl`): All 2,745 train + 346 val Goldilocks
   windowed Smart-FIM spans from `curriculum_v2_5/` (100% retention at 1,024 tokens).
2. Stage 2 (`sft_curriculum_{train,val}.jsonl`, ~5,500 train / ~450 val):
   - Upsampled verified Flagship Pack (49 scripts x 10 = 490 rows), alternating
     `_SYSTEM_CODER` and `_SYSTEM_BENCH_CODER` for GDScript rows and preserving
     `_SYSTEM_ARCHITECT` for Architect JSON rows.
   - Mined clean Veteran full-script generation cards (up to 800 train / 80 val)
     strictly partitioned by `repo_split.json` (0 repo overlap, regex-valid,
     veteran score >= 0.55, 0 anti-patterns, guaranteed `extends <NodeType>` header).
   - Non-truncated core exercises from `curriculum_v2_5/` (`sys+user <= 2500` chars
     and `sys+user+asst <= 3700` chars): up to 1,800 `ex2_*`, 1,600 `ex3_*`, and
     2x-upsampled `ex4_*` (up to 850 rows) so `ArchitecturePlan` JSON gets strong weight.
3. Stage 3 (`dpo_conversational_{train,val}.jsonl`, ~1,000 train / ~120 val):
   - Native `trl` conversational chat format (`prompt`, `chosen`, `rejected` message lists):
     * Verified flagship rescue pairs (`dpo_distilled.jsonl`, 9 x 8 = 72 train pairs).
     * Explicit `extends`-header contrast pairs (150 train / 20 val) directly penalizing
       `MISSING_EXTENDS` drops.
     * Compact `ex5_dpo_bootstrap` pairs (up to 780 train / 100 val) <= 3,400 chars.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any

from mcp_server.static_validator import check_script_static
from ml.benchmark_godot4 import ARCHITECT_BENCHMARK, GDSCRIPT_BENCHMARK
from ml.build_curriculum import (
    _SYSTEM_ARCHITECT,
    _SYSTEM_CODER,
    _load_corpus_files,
    _write_jsonl,
)
from ml.veteran_scorer import score_veteran_idioms

ML_DIR = Path(__file__).resolve().parent
DATA_ROOT = ML_DIR / "data"
CORPUS_DIR = DATA_ROOT / "corpus"
SPLIT_PATH = DATA_ROOT / "curriculum" / "repo_split.json"
V2_5_DIR = DATA_ROOT / "curriculum_v2_5"
DISTILLED_DIR = DATA_ROOT / "distilled_v3"
OUT_DIR = DATA_ROOT / "curriculum_overnight"
MANIFEST_PATH = ML_DIR / "artifacts" / "overnight_curriculum_manifest.json"

_SYSTEM_BENCH_CODER = (
    "You are a Godot 4.3+ GDScript veteran expert. Output ONLY valid, idiomatic GDScript 4 code."
)

_EXTENDS_RE = re.compile(r"^\s*extends\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_CLASS_NAME_RE = re.compile(r"^\s*class_name\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_EXPORT_VAR_RE = re.compile(r"^\s*@export(?:_[a-z]+)?(?:\([^)]*\))?\s+var\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_SIGNAL_RE = re.compile(r"^\s*signal\s+([A-Za-z_][A-Za-z0-9_]*)\b", re.M)
_FUNC_RE = re.compile(r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.M)
_STRIP_HEADER_LINE_RE = re.compile(r"^\s*(?:extends|class_name)\b[^\n]*\n?", re.M)

_MAX_SFT_PROMPT_CHARS = 2500
_MAX_SFT_TOTAL_CHARS = 3700
_MAX_DPO_TOTAL_CHARS = 3400


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _extract_benchmark_prompts() -> set[str]:
    return {t["prompt"].strip().lower() for t in GDSCRIPT_BENCHMARK} | {
        t["prompt"].strip().lower() for t in ARCHITECT_BENCHMARK
    }


def _sft_row_fits_budget(
    row: dict[str, Any],
    max_prompt_chars: int = _MAX_SFT_PROMPT_CHARS,
    max_total_chars: int = _MAX_SFT_TOTAL_CHARS,
) -> bool:
    msgs = row.get("messages") or []
    sys_chars = sum(len(str(m.get("content", ""))) for m in msgs if m.get("role") == "system")
    user_chars = sum(len(str(m.get("content", ""))) for m in msgs if m.get("role") == "user")
    asst_chars = sum(len(str(m.get("content", ""))) for m in msgs if m.get("role") == "assistant")
    if asst_chars == 0:
        return False
    return (sys_chars + user_chars <= max_prompt_chars) and (sys_chars + user_chars + asst_chars <= max_total_chars)


def synthesize_script_prompt(code: str, node_type: str) -> str:
    """Build a grounded, factual user request from real identifiers in a Godot 4 script."""
    cls_match = _CLASS_NAME_RE.search(code)
    class_clause = f" (`class_name {cls_match.group(1)}`)" if cls_match else ""

    exports = _EXPORT_VAR_RE.findall(code)[:3]
    signals = _SIGNAL_RE.findall(code)[:2]
    funcs = _FUNC_RE.findall(code)[:4]

    parts: list[str] = []
    if exports:
        parts.append("exported properties " + ", ".join(f"`{e}`" for e in exports))
    if signals:
        parts.append("signals " + ", ".join(f"`{s}`" for s in signals))
    if funcs:
        parts.append("methods " + ", ".join(f"`{fn}()`" for fn in funcs))

    features_clause = "; ".join(parts) if parts else "clean lifecycle and gameplay logic"
    return (
        f"Write a clean, idiomatic Godot 4.3+ `{node_type}` script{class_clause} "
        f"implementing {features_clause}. Return ONLY valid GDScript 4 code."
    )


def strip_extends_and_class_header(code: str) -> str:
    """Remove top-level `extends` and `class_name` declarations to create MISSING_EXTENDS negatives."""
    stripped = _STRIP_HEADER_LINE_RE.sub("", code).lstrip("\n")
    return stripped


def make_conversational_dpo_row(
    exercise: str,
    repo: str,
    system_prompt: str,
    user_prompt: str,
    chosen_text: str,
    rejected_text: str,
) -> dict[str, Any]:
    return {
        "exercise": exercise,
        "repo": repo,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "chosen": [{"role": "assistant", "content": chosen_text}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
    }


def _build_upsampled_flagship_sft(
    distilled_sft_path: Path,
    repeats: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Repeat verified flagship scripts `repeats` times, alternating coder system prompts."""
    raw_rows = _read_jsonl(distilled_sft_path)
    sft_rows: list[dict[str, Any]] = []
    gd_scripts: list[dict[str, str]] = []

    for row in raw_rows:
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        orig_sys = str(msgs[0].get("content", ""))
        user_msg = str(msgs[1].get("content", ""))
        asst_msg = str(msgs[2].get("content", ""))
        is_architect = "ArchitecturePlan" in orig_sys or orig_sys.strip() == _SYSTEM_ARCHITECT.strip()

        if not is_architect and "extends " in asst_msg:
            gd_scripts.append(
                {
                    "repo": str(row.get("repo", "cascade_flagship")),
                    "prompt": user_msg,
                    "chosen": asst_msg,
                }
            )

        for rep_idx in range(repeats):
            if is_architect:
                sys_msg = _SYSTEM_ARCHITECT
            else:
                sys_msg = _SYSTEM_CODER if rep_idx % 2 == 0 else _SYSTEM_BENCH_CODER
            sft_rows.append(
                {
                    "exercise": "overnight_flagship_upsampled",
                    "repo": str(row.get("repo", "cascade_flagship")),
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": asst_msg},
                    ],
                }
            )
    return sft_rows, gd_scripts


def _mine_veteran_full_scripts(
    files: list[dict[str, Any]],
    bench_prompts: set[str],
    max_count: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Mine clean, short, high-scoring Godot 4 scripts with mandatory `extends` headers."""
    candidates: list[dict[str, Any]] = []
    for f in files:
        code = str(f.get("content", "")).strip()
        if not code or len(code) > 2300:
            continue
        line_count = code.count("\n") + 1
        if line_count < 14 or line_count > 52:
            continue
        ext_match = _EXTENDS_RE.search(code)
        if not ext_match:
            continue
        node_type = ext_match.group(1)
        if node_type in ("Node", "Object") and "@export" not in code and "signal " not in code:
            continue
        candidates.append({**f, "content": code, "node_type": node_type})

    rng = random.Random(seed)
    rng.shuffle(candidates)

    sft_rows: list[dict[str, Any]] = []
    raw_scripts: list[dict[str, str]] = []
    seen_prompts: set[str] = set()

    for idx, cand in enumerate(candidates):
        if len(sft_rows) >= max_count:
            break
        code = cand["content"]
        rel_path = str(cand.get("path", "script.gd")).replace("\\", "/").lstrip("/")
        res_path = rel_path if rel_path.startswith("res://") else f"res://{rel_path}"
        check = check_script_static(code, res_path, godot_bin=None)
        if not check.valid:
            continue
        vet = score_veteran_idioms(code)
        if vet.anti_patterns or vet.score < 0.55:
            continue

        prompt = synthesize_script_prompt(code, cand["node_type"])
        plower = prompt.strip().lower()
        if plower in bench_prompts or plower in seen_prompts:
            continue
        seen_prompts.add(plower)

        asst = f"```gdscript\n{code}\n```"
        sys_msg = _SYSTEM_CODER if idx % 2 == 0 else _SYSTEM_BENCH_CODER
        if len(sys_msg) + len(prompt) + len(asst) > _MAX_SFT_TOTAL_CHARS:
            continue

        sft_rows.append(
            {
                "exercise": "overnight_veteran_gen",
                "repo": str(cand.get("repo", "unknown")),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": asst},
                ],
            }
        )
        raw_scripts.append(
            {
                "repo": str(cand.get("repo", "unknown")),
                "prompt": prompt,
                "chosen": asst,
            }
        )
    return sft_rows, raw_scripts


def _sample_core_v2_5_sft(
    rows: list[dict[str, Any]],
    ex2_cap: int,
    ex3_cap: int,
    ex4_upsample: int,
    ex4_cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    ex2: list[dict[str, Any]] = []
    ex3: list[dict[str, Any]] = []
    ex4: list[dict[str, Any]] = []
    dropped_trunc = 0

    for row in rows:
        if not _sft_row_fits_budget(row):
            dropped_trunc += 1
            continue
        ex_name = str(row.get("exercise", ""))
        if ex_name.startswith("ex2_"):
            ex2.append(row)
        elif ex_name.startswith("ex3_"):
            ex3.append(row)
        elif ex_name.startswith("ex4_"):
            ex4.append(row)

    rng.shuffle(ex2)
    rng.shuffle(ex3)
    rng.shuffle(ex4)

    kept_ex2 = ex2[:ex2_cap]
    kept_ex3 = ex3[:ex3_cap]
    upsampled_ex4: list[dict[str, Any]] = []
    for _ in range(ex4_upsample):
        upsampled_ex4.extend(ex4)
    rng.shuffle(upsampled_ex4)
    kept_ex4 = upsampled_ex4[:ex4_cap]

    stats = {
        "dropped_for_length_budget": dropped_trunc,
        "ex2_kept": len(kept_ex2),
        "ex3_kept": len(kept_ex3),
        "ex4_kept_after_upsample": len(kept_ex4),
        "ex4_unique_fitting": len(ex4),
    }
    return kept_ex2 + kept_ex3 + kept_ex4, stats


def _build_extends_contrast_dpo(
    flagship_scripts: list[dict[str, str]],
    vet_scripts: list[dict[str, str]],
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pool = list(flagship_scripts) + list(vet_scripts)
    rng.shuffle(pool)
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(pool):
        if len(out) >= target_count:
            break
        chosen_full = item["chosen"]
        inner = chosen_full
        if inner.startswith("```gdscript\n") and inner.endswith("\n```"):
            inner = inner[len("```gdscript\n") : -len("\n```")]
        stripped = strip_extends_and_class_header(inner)
        if not stripped or stripped.strip() == inner.strip():
            continue
        rejected_full = f"```gdscript\n{stripped}\n```"
        sys_msg = _SYSTEM_CODER if idx % 2 == 0 else _SYSTEM_BENCH_CODER
        if len(sys_msg) + len(item["prompt"]) + max(len(chosen_full), len(rejected_full)) > _MAX_DPO_TOTAL_CHARS:
            continue
        out.append(
            make_conversational_dpo_row(
                exercise="dpo_extends_header_contrast",
                repo=item["repo"],
                system_prompt=sys_msg,
                user_prompt=item["prompt"],
                chosen_text=chosen_full,
                rejected_text=rejected_full,
            )
        )
    return out


def _convert_ex5_dpo_rows(
    rows: list[dict[str, Any]],
    cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen", ""))
        rejected = str(row.get("rejected", ""))
        if not prompt or not chosen or not rejected or chosen == rejected:
            continue
        if len(_SYSTEM_CODER) + len(prompt) + max(len(chosen), len(rejected)) > _MAX_DPO_TOTAL_CHARS:
            dropped += 1
            continue
        candidates.append(
            make_conversational_dpo_row(
                exercise=str(row.get("exercise", "ex5_dpo_bootstrap")),
                repo=str(row.get("repo", "unknown")),
                system_prompt=_SYSTEM_CODER,
                user_prompt=prompt,
                chosen_text=chosen,
                rejected_text=rejected,
            )
        )
    rng.shuffle(candidates)
    return candidates[:cap], dropped


def _build_flagship_dpo_rows(dpo_distilled_path: Path, repeats: int = 8) -> list[dict[str, Any]]:
    raw = _read_jsonl(dpo_distilled_path)
    out: list[dict[str, Any]] = []
    for row in raw:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen", ""))
        rejected = str(row.get("rejected", ""))
        if not prompt or not chosen or not rejected:
            continue
        is_json = chosen.lstrip().startswith("{")
        for rep_idx in range(repeats):
            sys_msg = _SYSTEM_ARCHITECT if is_json else (_SYSTEM_CODER if rep_idx % 2 == 0 else _SYSTEM_BENCH_CODER)
            out.append(
                make_conversational_dpo_row(
                    exercise=str(row.get("exercise", "dpo_cascade_flagship")),
                    repo=str(row.get("repo", "cascade_flagship")),
                    system_prompt=sys_msg,
                    user_prompt=prompt,
                    chosen_text=chosen,
                    rejected_text=rejected,
                )
            )
    return out


def build_overnight_curriculum(
    corpus_dir: Path = CORPUS_DIR,
    split_path: Path = SPLIT_PATH,
    v2_5_dir: Path = V2_5_DIR,
    distilled_dir: Path = DISTILLED_DIR,
    out_dir: Path = OUT_DIR,
    manifest_path: Path = MANIFEST_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_repos = set(split["train_repos"])
    val_repos = set(split["val_repos"])
    overlap = train_repos & val_repos
    if overlap:
        raise ValueError(f"Repo leakage detected in split file: {sorted(overlap)[:5]}")

    bench_prompts = _extract_benchmark_prompts()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1 FIM: copy verbatim from curriculum_v2_5
    fim_train_src = v2_5_dir / "ex1_smart_fim_train.jsonl"
    fim_val_src = v2_5_dir / "ex1_smart_fim_val.jsonl"
    shutil.copy2(fim_train_src, out_dir / "ex1_smart_fim_train.jsonl")
    shutil.copy2(fim_val_src, out_dir / "ex1_smart_fim_val.jsonl")
    fim_train_count = len(_read_jsonl(out_dir / "ex1_smart_fim_train.jsonl"))
    fim_val_count = len(_read_jsonl(out_dir / "ex1_smart_fim_val.jsonl"))

    # 2. Stage 2 SFT
    flagship_sft, flagship_gd_scripts = _build_upsampled_flagship_sft(
        distilled_dir / "sft_distilled.jsonl", repeats=10
    )

    corpus_files = _load_corpus_files(corpus_dir)
    train_files = [f for f in corpus_files if f["repo"] in train_repos]
    val_files = [f for f in corpus_files if f["repo"] in val_repos]

    vet_sft_train, vet_raw_train = _mine_veteran_full_scripts(
        train_files, bench_prompts, max_count=800, seed=seed
    )
    vet_sft_val, vet_raw_val = _mine_veteran_full_scripts(
        val_files, bench_prompts, max_count=80, seed=seed + 1
    )

    core_sft_train, core_train_stats = _sample_core_v2_5_sft(
        _read_jsonl(v2_5_dir / "sft_curriculum_train.jsonl"),
        ex2_cap=1800,
        ex3_cap=1600,
        ex4_upsample=2,
        ex4_cap=850,
        seed=seed,
    )
    core_sft_val, core_val_stats = _sample_core_v2_5_sft(
        _read_jsonl(v2_5_dir / "sft_curriculum_val.jsonl"),
        ex2_cap=160,
        ex3_cap=150,
        ex4_upsample=2,
        ex4_cap=68,
        seed=seed + 1,
    )

    rng = random.Random(seed)
    sft_train_all = flagship_sft + vet_sft_train + core_sft_train
    sft_val_all = vet_sft_val + core_sft_val
    rng.shuffle(sft_train_all)
    rng.shuffle(sft_val_all)

    _write_jsonl(out_dir / "sft_curriculum_train.jsonl", sft_train_all)
    _write_jsonl(out_dir / "sft_curriculum_val.jsonl", sft_val_all)

    # 3. Stage 3 Conversational DPO
    dpo_flagship_train = _build_flagship_dpo_rows(distilled_dir / "dpo_distilled.jsonl", repeats=8)
    dpo_extends_train = _build_extends_contrast_dpo(
        flagship_gd_scripts, vet_raw_train, target_count=150, seed=seed
    )
    dpo_extends_val = _build_extends_contrast_dpo([], vet_raw_val, target_count=20, seed=seed + 1)
    dpo_ex5_train, dpo_ex5_train_dropped = _convert_ex5_dpo_rows(
        _read_jsonl(v2_5_dir / "ex5_dpo_bootstrap_train.jsonl"), cap=780, seed=seed
    )
    dpo_ex5_val, dpo_ex5_val_dropped = _convert_ex5_dpo_rows(
        _read_jsonl(v2_5_dir / "ex5_dpo_bootstrap_val.jsonl"), cap=100, seed=seed + 1
    )

    dpo_train_all = dpo_flagship_train + dpo_extends_train + dpo_ex5_train
    dpo_val_all = dpo_extends_val + dpo_ex5_val
    rng.shuffle(dpo_train_all)
    rng.shuffle(dpo_val_all)

    _write_jsonl(out_dir / "dpo_conversational_train.jsonl", dpo_train_all)
    _write_jsonl(out_dir / "dpo_conversational_val.jsonl", dpo_val_all)

    manifest: dict[str, Any] = {
        "out_dir": str(out_dir),
        "repo_overlap_count": len(overlap),
        "train_repos_total": len(train_repos),
        "val_repos_total": len(val_repos),
        "stage1_fim": {"train_rows": fim_train_count, "val_rows": fim_val_count},
        "stage2_sft": {
            "train_rows": len(sft_train_all),
            "val_rows": len(sft_val_all),
            "flagship_upsampled_rows": len(flagship_sft),
            "flagship_gd_scripts": len(flagship_gd_scripts),
            "mined_veteran_train_rows": len(vet_sft_train),
            "mined_veteran_val_rows": len(vet_sft_val),
            "core_v2_5_train": core_train_stats,
            "core_v2_5_val": core_val_stats,
        },
        "stage3_dpo": {
            "train_rows": len(dpo_train_all),
            "val_rows": len(dpo_val_all),
            "flagship_dpo_train_rows": len(dpo_flagship_train),
            "extends_contrast_train_rows": len(dpo_extends_train),
            "extends_contrast_val_rows": len(dpo_extends_val),
            "ex5_compact_train_rows": len(dpo_ex5_train),
            "ex5_compact_train_dropped": dpo_ex5_train_dropped,
            "ex5_compact_val_rows": len(dpo_ex5_val),
            "ex5_compact_val_dropped": dpo_ex5_val_dropped,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build full balanced overnight curriculum on CPU.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_overnight_curriculum(seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
