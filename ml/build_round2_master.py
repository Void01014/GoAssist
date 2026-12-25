"""Round-2 Master Curriculum Builder (`ml/data/curriculum_round2_master/`).

Pure-CPU builder that merges all frozen GoAssist vaults (opened strictly read-only!)
into the complete Round-2 Master dataset for `Qwen2.5-Coder-7B-Instruct`:
- Original `20,992`-script vault (`ml/data/corpus/` + `curriculum/repo_split.json`)
- Batch-4 ultra-clean expansion vault (`ml/data/corpus_expansion/` + `expansion_repo_split.json`)
- `curriculum_v2_5/` windowed Goldilocks Smart-FIM + core exercises
- Original `49` verified flagship scripts (`ml/data/distilled_v3/`)
- NEW Round-2 targeted flagship tutoring rescues (`ml/data/distilled_round2/`)
- `16` real-Godot-verified `7B` blind-spot gold scripts (`build_7b_blindspot_gold_bank`)
- Cleaned real `7B` night-shift cards (`ml/data/nightshift_errors/`)

Strictly guarantees zero repo overlap inside and across splits, zero prompt overlap
with the 35 locked benchmark tasks, and zero mutation of any frozen vault.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from ml.benchmark_godot4 import ARCHITECT_BENCHMARK, GDSCRIPT_BENCHMARK
from ml.build_curriculum import _SYSTEM_ARCHITECT, _SYSTEM_CODER, _load_corpus_files, _write_jsonl
from ml.build_curriculum_v2 import extract_structural_fim_spans
from ml.build_overnight_curriculum import (
    _SYSTEM_BENCH_CODER,
    _build_extends_contrast_dpo,
    _mine_veteran_full_scripts,
    _sft_row_fits_budget,
    make_conversational_dpo_row,
)
from ml.filter_surprise_v2_5 import window_fim_span
from ml.mine_nightshift_errors import build_7b_blindspot_gold_bank

ML_DIR = Path(__file__).resolve().parent
DATA_ROOT = ML_DIR / "data"
CORPUS_DIR = DATA_ROOT / "corpus"
ORIG_SPLIT_PATH = DATA_ROOT / "curriculum" / "repo_split.json"
EXP_DIR = DATA_ROOT / "corpus_expansion"
EXP_SPLIT_PATH = EXP_DIR / "expansion_repo_split.json"
V2_5_DIR = DATA_ROOT / "curriculum_v2_5"
DISTILLED_V3_DIR = DATA_ROOT / "distilled_v3"
DISTILLED_R2_DIR = DATA_ROOT / "distilled_round2"
NIGHTSHIFT_DIR = DATA_ROOT / "nightshift_errors"
OUT_DIR = DATA_ROOT / "curriculum_round2_master"
MANIFEST_PATH = ML_DIR / "artifacts" / "round2_master_manifest.json"

_MAX_SFT_PROMPT_CHARS = 3600
_MAX_SFT_TOTAL_CHARS = 5400
_MAX_DPO_TOTAL_CHARS = 4200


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


def _dpo_msg_len(msgs: Any) -> int:
    if isinstance(msgs, list):
        return sum(len(str(m.get("content", ""))) for m in msgs if isinstance(m, dict))
    return len(str(msgs or ""))


def _dpo_fits_budget(row: dict[str, Any], max_total_chars: int = _MAX_DPO_TOTAL_CHARS) -> bool:
    p_len = _dpo_msg_len(row.get("prompt"))
    c_len = _dpo_msg_len(row.get("chosen"))
    r_len = _dpo_msg_len(row.get("rejected"))
    if p_len == 0 or c_len == 0 or r_len == 0:
        return False
    return (p_len + max(c_len, r_len)) <= max_total_chars


def _dpo_user_prompt_lower(row: dict[str, Any]) -> str:
    p = row.get("prompt")
    if isinstance(p, list):
        for m in p:
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content", "")).strip().lower()
        return ""
    return str(p or "").strip().lower()


def _sft_user_prompt_lower(row: dict[str, Any]) -> str:
    for m in row.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content", "")).strip().lower()
    return ""


def _build_expansion_fim_spans(
    files: list[dict[str, Any]],
    cap: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)
    out: list[dict[str, Any]] = []
    for f in shuffled:
        if len(out) >= cap:
            break
        content = str(f.get("content", ""))
        if not content.strip():
            continue
        raw_spans = extract_structural_fim_spans(
            content=content,
            rel_path=str(f.get("path", "script.gd")),
            repo=str(f.get("repo", "expansion")),
            license_name=str(f.get("license", "MIT")),
            veteran_score=float(f.get("veteran_score", 0.65)),
            max_spans=2,
            seed=seed,
        )
        for sp in raw_spans:
            windowed = window_fim_span(
                str(sp.get("text", "")),
                max_prefix_chars=1350,
                max_suffix_chars=700,
                max_middle_chars=850,
            )
            if not windowed:
                continue
            out.append({**sp, "text": windowed, "source_vault": "corpus_expansion"})
            if len(out) >= cap:
                break
    rng.shuffle(out)
    return out


def _upsample_sft_alternating(
    rows: list[dict[str, Any]],
    repeats: int,
    exercise_label: str,
    bench_prompts: set[str],
    preserve_system: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    out: list[dict[str, Any]] = []
    gd_scripts: list[dict[str, str]] = []
    for row in rows:
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        orig_sys = str(msgs[0].get("content", ""))
        user_msg = str(msgs[1].get("content", ""))
        asst_msg = str(msgs[2].get("content", ""))
        if user_msg.strip().lower() in bench_prompts:
            continue
        is_arch = "ArchitecturePlan" in orig_sys or orig_sys.strip() == _SYSTEM_ARCHITECT.strip()
        if not is_arch and not preserve_system and "extends " in asst_msg:
            gd_scripts.append(
                {
                    "repo": str(row.get("repo") or row.get("solved_by") or exercise_label),
                    "prompt": user_msg,
                    "chosen": asst_msg,
                }
            )
        for rep in range(repeats):
            if preserve_system:
                sys_msg = orig_sys
            elif is_arch:
                sys_msg = _SYSTEM_ARCHITECT
            else:
                sys_msg = _SYSTEM_CODER if rep % 2 == 0 else _SYSTEM_BENCH_CODER
            cand = {
                "exercise": exercise_label,
                "repo": str(row.get("repo") or row.get("solved_by") or exercise_label),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
            if _sft_row_fits_budget(cand, _MAX_SFT_PROMPT_CHARS, _MAX_SFT_TOTAL_CHARS):
                out.append(cand)
    return out, gd_scripts


def _build_blindspot_gold_sft(
    bench_prompts: set[str],
    repeats: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    bank = build_7b_blindspot_gold_bank()
    out: list[dict[str, Any]] = []
    gd_scripts: list[dict[str, str]] = []
    for item in bank:
        prompt = str(item["prompt"]).strip()
        if prompt.lower() in bench_prompts:
            continue
        code = str(item["code"]).strip()
        asst = f"```gdscript\n{code}\n```"
        gd_scripts.append({"repo": "7b_blindspot_gold", "prompt": prompt, "chosen": asst})
        for rep in range(repeats):
            sys_msg = _SYSTEM_CODER if rep % 2 == 0 else _SYSTEM_BENCH_CODER
            cand = {
                "exercise": "round2_7b_blindspot_gold",
                "repo": "7b_blindspot_gold",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": asst},
                ],
            }
            if _sft_row_fits_budget(cand, _MAX_SFT_PROMPT_CHARS, _MAX_SFT_TOTAL_CHARS):
                out.append(cand)
    return out, gd_scripts


def _is_buggy_reviewer_row(row: dict[str, Any]) -> bool:
    msgs = row.get("messages") or []
    asst = str(msgs[2].get("content", "")) if len(msgs) >= 3 else ""
    try:
        parsed = json.loads(asst)
        status = str(parsed.get("status", "")).upper()
        if status:
            return status != "APPROVED"
        if "issues" in parsed:
            return bool(parsed.get("issues"))
        return not bool(parsed.get("passed", True))
    except Exception:
        return "NEEDS_REVISION" in asst.upper() or '"passed": false' in asst.lower()


def _sample_balanced_reviewer(
    rows: list[dict[str, Any]],
    bench_prompts: set[str],
    cap: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buggy: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    for row in rows:
        if _sft_user_prompt_lower(row) in bench_prompts:
            continue
        if not _sft_row_fits_budget(row, _MAX_SFT_PROMPT_CHARS, _MAX_SFT_TOTAL_CHARS):
            continue
        if _is_buggy_reviewer_row(row):
            buggy.append(row)
        else:
            clean.append(row)
    rng.shuffle(buggy)
    rng.shuffle(clean)
    half = cap // 2
    take_buggy = min(len(buggy), half)
    take_clean = min(len(clean), half)
    # Keep strict 50/50 balance when possible
    pair_n = min(take_buggy, take_clean)
    out = buggy[:pair_n] + clean[:pair_n]
    rng.shuffle(out)
    return out


def _sample_core_v2_5_r2(
    rows: list[dict[str, Any]],
    bench_prompts: set[str],
    ex2_cap: int,
    ex3_cap: int,
    ex4_multiplier: float,
    ex4_cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    ex2: list[dict[str, Any]] = []
    ex3: list[dict[str, Any]] = []
    ex4: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        if _sft_user_prompt_lower(row) in bench_prompts:
            continue
        if not _sft_row_fits_budget(row, _MAX_SFT_PROMPT_CHARS, _MAX_SFT_TOTAL_CHARS):
            dropped += 1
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
    full_reps = int(ex4_multiplier)
    frac = ex4_multiplier - full_reps
    upsampled_ex4: list[dict[str, Any]] = []
    for _ in range(full_reps):
        upsampled_ex4.extend(ex4)
    if frac > 0 and ex4:
        extra_n = round(len(ex4) * frac)
        copy_ex4 = list(ex4)
        rng.shuffle(copy_ex4)
        upsampled_ex4.extend(copy_ex4[:extra_n])
    rng.shuffle(upsampled_ex4)
    kept_ex4 = upsampled_ex4[:ex4_cap]
    return kept_ex2 + kept_ex3 + kept_ex4, {
        "dropped_for_length_budget": dropped,
        "ex2_kept": len(kept_ex2),
        "ex3_kept": len(kept_ex3),
        "ex4_kept_after_upsample": len(kept_ex4),
        "ex4_unique_fitting": len(ex4),
    }


def _upsample_dpo_rows(
    rows: list[dict[str, Any]],
    repeats: int,
    bench_prompts: set[str],
    alternate_coder_sys: bool = True,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if _dpo_user_prompt_lower(row) in bench_prompts:
            continue
        if not _dpo_fits_budget(row, _MAX_DPO_TOTAL_CHARS):
            continue
        prompt = row["prompt"]
        chosen = row["chosen"]
        rejected = row["rejected"]
        for rep in range(repeats):
            if alternate_coder_sys and isinstance(prompt, list) and len(prompt) >= 2:
                sys_msg = _SYSTEM_CODER if rep % 2 == 0 else _SYSTEM_BENCH_CODER
                new_prompt = [{"role": "system", "content": sys_msg}, *prompt[1:]]
            else:
                new_prompt = prompt
            out.append(
                {
                    "exercise": str(row.get("exercise", "dpo_round2_flagship_vs_7b")),
                    "repo": str(row.get("repo", "tutor_flagship")),
                    "prompt": new_prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
    return out


def _convert_ex5_dpo_r2(
    rows: list[dict[str, Any]],
    bench_prompts: set[str],
    cap: int,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    rng = random.Random(seed)
    cands: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen", ""))
        rejected = str(row.get("rejected", ""))
        if not prompt or not chosen or not rejected or chosen == rejected:
            continue
        if prompt.strip().lower() in bench_prompts:
            continue
        conv = make_conversational_dpo_row(
            exercise=str(row.get("exercise", "ex5_dpo_bootstrap")),
            repo=str(row.get("repo", "unknown")),
            system_prompt=_SYSTEM_CODER,
            user_prompt=prompt,
            chosen_text=chosen,
            rejected_text=rejected,
        )
        if not _dpo_fits_budget(conv, _MAX_DPO_TOTAL_CHARS):
            dropped += 1
            continue
        cands.append(conv)
    rng.shuffle(cands)
    return cands[:cap], dropped


def build_round2_master(
    out_dir: Path = OUT_DIR,
    manifest_path: Path = MANIFEST_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    # 0. Strict split & overlap checks across BOTH frozen vaults
    orig_split = json.loads(ORIG_SPLIT_PATH.read_text(encoding="utf-8"))
    exp_split = json.loads(EXP_SPLIT_PATH.read_text(encoding="utf-8"))

    orig_train = set(orig_split["train_repos"])
    orig_val = set(orig_split["val_repos"])
    exp_train = set(exp_split["train_repos"])
    exp_val = set(exp_split["val_repos"])

    all_train_repos = orig_train | exp_train
    all_val_repos = orig_val | exp_val
    cross_overlap = all_train_repos & all_val_repos
    if cross_overlap:
        raise ValueError(f"Repo leakage across vaults detected: {sorted(cross_overlap)[:5]}")

    bench_prompts = _extract_benchmark_prompts()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Load Batch-4 expansion vault (read-only)
    exp_train_files = [r for r in _read_jsonl(EXP_DIR / "expansion_clean_train.jsonl") if r.get("repo") not in all_val_repos]
    exp_val_files = [r for r in _read_jsonl(EXP_DIR / "expansion_clean_val.jsonl") if r.get("repo") in exp_val]

    # 1. Stage 1 FIM: v2.5 Goldilocks + Batch-4 expansion windowed spans
    v25_fim_train = _read_jsonl(V2_5_DIR / "ex1_smart_fim_train.jsonl")
    v25_fim_val = _read_jsonl(V2_5_DIR / "ex1_smart_fim_val.jsonl")
    exp_fim_train = _build_expansion_fim_spans(exp_train_files, cap=2100, seed=seed)
    exp_fim_val = _build_expansion_fim_spans(exp_val_files, cap=180, seed=seed + 1)

    fim_train_all = v25_fim_train + exp_fim_train
    fim_val_all = v25_fim_val + exp_fim_val
    rng.shuffle(fim_train_all)
    rng.shuffle(fim_val_all)
    _write_jsonl(out_dir / "ex1_smart_fim_train.jsonl", fim_train_all)
    _write_jsonl(out_dir / "ex1_smart_fim_val.jsonl", fim_val_all)

    # 2. Stage 2 SFT
    orig_flagship_sft, orig_flagship_gd = _upsample_sft_alternating(
        _read_jsonl(DISTILLED_V3_DIR / "sft_distilled.jsonl"),
        repeats=8,
        exercise_label="r2_orig_flagship_upsampled",
        bench_prompts=bench_prompts,
    )
    r2_flagship_scratch, r2_flagship_gd = _upsample_sft_alternating(
        _read_jsonl(DISTILLED_R2_DIR / "sft_flagship_from_scratch.jsonl"),
        repeats=8,
        exercise_label="r2_tutor_flagship_scratch",
        bench_prompts=bench_prompts,
    )
    r2_flagship_repairs, _ = _upsample_sft_alternating(
        _read_jsonl(DISTILLED_R2_DIR / "sft_flagship_repairs.jsonl"),
        repeats=4,
        exercise_label="r2_tutor_flagship_repair",
        bench_prompts=bench_prompts,
        preserve_system=True,
    )
    blindspot_sft, blindspot_gd = _build_blindspot_gold_sft(bench_prompts, repeats=10)

    # Mined clean Veteran scripts from original 21k vault (read-only)
    orig_corpus_files = _load_corpus_files(CORPUS_DIR)
    orig_train_files = [f for f in orig_corpus_files if f["repo"] in orig_train and f["repo"] not in all_val_repos]
    orig_val_files = [f for f in orig_corpus_files if f["repo"] in orig_val]
    vet_orig_train, vet_orig_raw_train = _mine_veteran_full_scripts(orig_train_files, bench_prompts, max_count=800, seed=seed)
    vet_orig_val, vet_orig_raw_val = _mine_veteran_full_scripts(orig_val_files, bench_prompts, max_count=80, seed=seed + 1)

    # Mined clean Veteran scripts from Batch-4 expansion vault (read-only)
    vet_exp_train, vet_exp_raw_train = _mine_veteran_full_scripts(exp_train_files, bench_prompts, max_count=800, seed=seed + 2)
    vet_exp_val, vet_exp_raw_val = _mine_veteran_full_scripts(exp_val_files, bench_prompts, max_count=80, seed=seed + 3)

    # Real 7B night-shift repair & balanced reviewer cards
    ns_repairs_all = [
        r
        for r in _read_jsonl(NIGHTSHIFT_DIR / "sft_compiler_repairs.jsonl")
        if _sft_user_prompt_lower(r) not in bench_prompts
        and _sft_row_fits_budget(r, _MAX_SFT_PROMPT_CHARS, _MAX_SFT_TOTAL_CHARS)
    ]
    ns_reviewer_bal = _sample_balanced_reviewer(
        _read_jsonl(NIGHTSHIFT_DIR / "sft_reviewer_real_bugs.jsonl"),
        bench_prompts=bench_prompts,
        cap=1200,
        seed=seed,
    )

    # Compact v2.5 core exercises
    core_train, core_train_stats = _sample_core_v2_5_r2(
        _read_jsonl(V2_5_DIR / "sft_curriculum_train.jsonl"),
        bench_prompts=bench_prompts,
        ex2_cap=1800,
        ex3_cap=1000,
        ex4_multiplier=2.5,
        ex4_cap=1050,
        seed=seed,
    )
    core_val, core_val_stats = _sample_core_v2_5_r2(
        _read_jsonl(V2_5_DIR / "sft_curriculum_val.jsonl"),
        bench_prompts=bench_prompts,
        ex2_cap=160,
        ex3_cap=150,
        ex4_multiplier=2.0,
        ex4_cap=68,
        seed=seed + 1,
    )

    sft_train_all = (
        orig_flagship_sft
        + r2_flagship_scratch
        + r2_flagship_repairs
        + blindspot_sft
        + vet_orig_train
        + vet_exp_train
        + ns_repairs_all
        + ns_reviewer_bal
        + core_train
    )
    sft_val_all = vet_orig_val + vet_exp_val + core_val
    rng.shuffle(sft_train_all)
    rng.shuffle(sft_val_all)
    _write_jsonl(out_dir / "sft_curriculum_train.jsonl", sft_train_all)
    _write_jsonl(out_dir / "sft_curriculum_val.jsonl", sft_val_all)

    # 3. Stage 3 Conversational DPO
    dpo_r2_tutor = _upsample_dpo_rows(
        _read_jsonl(DISTILLED_R2_DIR / "dpo_flagship_vs_7b.jsonl"),
        repeats=5,
        bench_prompts=bench_prompts,
        alternate_coder_sys=True,
    )
    dpo_ns_compiler = [
        r
        for r in _read_jsonl(NIGHTSHIFT_DIR / "dpo_compiler_pairs.jsonl")
        if _dpo_user_prompt_lower(r) not in bench_prompts and _dpo_fits_budget(r, _MAX_DPO_TOTAL_CHARS)
    ]
    dpo_extends_train = _build_extends_contrast_dpo(
        orig_flagship_gd + r2_flagship_gd + blindspot_gd,
        vet_orig_raw_train + vet_exp_raw_train,
        target_count=150,
        seed=seed,
    )
    dpo_extends_val = _build_extends_contrast_dpo(
        [],
        vet_orig_raw_val + vet_exp_raw_val,
        target_count=20,
        seed=seed + 1,
    )
    dpo_ex5_train, dpo_ex5_train_dropped = _convert_ex5_dpo_r2(
        _read_jsonl(V2_5_DIR / "ex5_dpo_bootstrap_train.jsonl"),
        bench_prompts=bench_prompts,
        cap=300,
        seed=seed,
    )
    dpo_ex5_val, dpo_ex5_val_dropped = _convert_ex5_dpo_r2(
        _read_jsonl(V2_5_DIR / "ex5_dpo_bootstrap_val.jsonl"),
        bench_prompts=bench_prompts,
        cap=100,
        seed=seed + 1,
    )

    dpo_train_all = dpo_r2_tutor + dpo_ns_compiler + dpo_extends_train + dpo_ex5_train
    dpo_val_all = dpo_extends_val + dpo_ex5_val
    rng.shuffle(dpo_train_all)
    rng.shuffle(dpo_val_all)
    _write_jsonl(out_dir / "dpo_conversational_train.jsonl", dpo_train_all)
    _write_jsonl(out_dir / "dpo_conversational_val.jsonl", dpo_val_all)

    # 4. Verify ZERO benchmark prompt overlap across all final outputs
    bench_overlap_count = 0
    for r in sft_train_all + sft_val_all:
        if _sft_user_prompt_lower(r) in bench_prompts:
            bench_overlap_count += 1
    for r in dpo_train_all + dpo_val_all:
        if _dpo_user_prompt_lower(r) in bench_prompts:
            bench_overlap_count += 1

    # Also verify no val repo leaked into train SFT rows
    val_leak_count = sum(1 for r in sft_train_all if str(r.get("repo", "")) in all_val_repos)

    manifest: dict[str, Any] = {
        "out_dir": str(out_dir),
        "repo_overlap_count": len(cross_overlap),
        "val_repo_leak_in_sft_train": val_leak_count,
        "benchmark_prompt_overlap_count": bench_overlap_count,
        "train_repos_total": len(all_train_repos),
        "val_repos_total": len(all_val_repos),
        "stage1_fim": {
            "train_rows": len(fim_train_all),
            "val_rows": len(fim_val_all),
            "v2_5_train_rows": len(v25_fim_train),
            "expansion_train_rows": len(exp_fim_train),
            "v2_5_val_rows": len(v25_fim_val),
            "expansion_val_rows": len(exp_fim_val),
        },
        "stage2_sft": {
            "train_rows": len(sft_train_all),
            "val_rows": len(sft_val_all),
            "orig_flagship_rows": len(orig_flagship_sft),
            "r2_tutor_scratch_rows": len(r2_flagship_scratch),
            "r2_tutor_repair_rows": len(r2_flagship_repairs),
            "blindspot_gold_rows": len(blindspot_sft),
            "vet_orig_train_rows": len(vet_orig_train),
            "vet_orig_val_rows": len(vet_orig_val),
            "vet_exp_train_rows": len(vet_exp_train),
            "vet_exp_val_rows": len(vet_exp_val),
            "nightshift_repairs_rows": len(ns_repairs_all),
            "nightshift_reviewer_balanced_rows": len(ns_reviewer_bal),
            "core_v2_5_train": core_train_stats,
            "core_v2_5_val": core_val_stats,
            "exercise_counts_train": dict(Counter(str(r.get("exercise", "")) for r in sft_train_all)),
        },
        "stage3_dpo": {
            "train_rows": len(dpo_train_all),
            "val_rows": len(dpo_val_all),
            "r2_tutor_dpo_rows": len(dpo_r2_tutor),
            "nightshift_compiler_dpo_rows": len(dpo_ns_compiler),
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
    parser = argparse.ArgumentParser(description="Build Round-2 Master curriculum on CPU.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_round2_master(seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
