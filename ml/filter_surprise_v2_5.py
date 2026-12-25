"""Context-Windowed Model-Surprise Filter for Curriculum v2.5 (100% Local, $0 API Spend).

Solves two major data-efficiency bottlenecks discovered before Milestone 3:
1. **Fixes the 43.6% FIM truncation bug:** In `v2`, 43.6% of Smart FIM spans had
   >3,600 chars before `<|fim_middle|>`, so standard `max_seq_len=1024` right-truncation
   chopped off the target blank completely. `window_fim_span()` preserves file headers
   (`extends`, `class_name`, key `@export`/`signal` lines) plus the immediate lines above
   and below the gap so **0.0%** of `v2.5` spans truncate at `max_seq_len=1024`.
2. **Goldilocks Model-Surprise Filtering:** Scores each `<|fim_middle|>` blank using
   the local `Qwen2.5-Coder-1.5B-Instruct` base model (`bf16`, left-padded, length-sorted,
   `logits_to_keep` tail projection) and drops:
   - **Too easy (`< p35`):** boilerplate/idioms Qwen already predicts effortlessly.
   - **Too noisy (`> p90`):** unguessable project-specific magic names/strings.
   Keeping the **middle-high Goldilocks zone (`[p35, p90]`)** maximizes learning per GPU step.

Never modifies `ml/data/curriculum/` (v1) or `ml/data/curriculum_v2/` (v2).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

V2_DIR = Path(__file__).resolve().parent / "data" / "curriculum_v2"
V2_5_DIR = Path(__file__).resolve().parent / "data" / "curriculum_v2_5"
REPORT_PATH = Path(__file__).resolve().parent / "artifacts" / "surprise_filter_v2_5_report.json"

_FIM_PREFIX = "<|fim_prefix|>"
_FIM_SUFFIX = "<|fim_suffix|>"
_FIM_MIDDLE = "<|fim_middle|>"
_EOS = "<|endoftext|>"

_HEADER_KEEP_PREFIXES = ("# file:", "@tool", "class_name ", "extends ")
_DECL_KEEP_PREFIXES = ("signal ", "@export", "@onready")

_COPY_FROM_V2_FILES = (
    "repo_split.json",
    "ex2_repair_train.jsonl",
    "ex2_repair_val.jsonl",
    "ex3_review_train.jsonl",
    "ex3_review_val.jsonl",
    "ex4_mcp_tools_train.jsonl",
    "ex4_mcp_tools_val.jsonl",
    "sft_curriculum_train.jsonl",
    "sft_curriculum_val.jsonl",
    "ex5_dpo_bootstrap_train.jsonl",
    "ex5_dpo_bootstrap_val.jsonl",
)


def window_fim_span(
    raw_text: str,
    max_prefix_chars: int = 1350,
    max_suffix_chars: int = 700,
    max_middle_chars: int = 850,
) -> str | None:
    """Trim oversized prefix/suffix around the blank while preserving headers and local context."""
    if _FIM_PREFIX not in raw_text or _FIM_SUFFIX not in raw_text or _FIM_MIDDLE not in raw_text:
        return None
    after_p = raw_text.split(_FIM_PREFIX, 1)[1]
    prefix, after_s = after_p.split(_FIM_SUFFIX, 1)
    suffix, middle_full = after_s.split(_FIM_MIDDLE, 1)
    middle = middle_full.replace(_EOS, "")

    if len(middle.strip()) < 16 or len(middle) > max_middle_chars:
        return None

    # Window prefix: keep header + key decls at top, then trailing lines right above the blank
    if len(prefix) > max_prefix_chars:
        p_lines = prefix.splitlines()
        header_lines: list[str] = []
        decl_count = 0
        header_chars = 0
        for ln in p_lines[:40]:
            st = ln.strip()
            keep_hdr = any(st.startswith(p) for p in _HEADER_KEEP_PREFIXES)
            keep_decl = (not keep_hdr) and decl_count < 4 and any(st.startswith(p) for p in _DECL_KEEP_PREFIXES)
            if keep_hdr or keep_decl:
                if header_chars + len(ln) + 1 > 350:
                    continue
                header_lines.append(ln)
                header_chars += len(ln) + 1
                if keep_decl:
                    decl_count += 1
        header_block = ("\n".join(header_lines) + "\n# ...\n") if header_lines else "# ...\n"
        tail_budget = max(200, max_prefix_chars - len(header_block))
        tail_lines: list[str] = []
        used = 0
        for ln in reversed(p_lines):
            need = len(ln) + 1
            if used + need > tail_budget and tail_lines:
                break
            tail_lines.append(ln)
            used += need
        tail_lines.reverse()
        prefix = header_block + "\n".join(tail_lines) + ("\n" if not tail_lines[-1:] or tail_lines[-1] != "" else "")

    # Window suffix: keep leading lines right below the blank
    if len(suffix) > max_suffix_chars:
        s_lines = suffix.splitlines()
        kept_s: list[str] = []
        used_s = 0
        for ln in s_lines:
            need = len(ln) + 1
            if used_s + need > max_suffix_chars and kept_s:
                break
            kept_s.append(ln)
            used_s += need
        suffix = "\n".join(kept_s)

    return f"{_FIM_PREFIX}{prefix}{_FIM_SUFFIX}{suffix}{_FIM_MIDDLE}{middle}{_EOS}"


def _round_robin_by_repo(rows: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_repo[str(r.get("repo", "unknown"))].append(r)
    for bucket in by_repo.values():
        rng.shuffle(bucket)
    repos = list(by_repo.keys())
    rng.shuffle(repos)

    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < limit and repos:
        next_repos: list[str] = []
        for repo in repos:
            if len(out) >= limit:
                break
            bucket = by_repo[repo]
            if idx < len(bucket):
                out.append(bucket[idx])
                if idx + 1 < len(bucket):
                    next_repos.append(repo)
        repos = next_repos
        idx += 1
    return out


def select_stratified_pool(
    rows: list[dict[str, Any]],
    limit: int,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Window all rows and pick a repo-diverse pool weighted 85% structural body / 15% decl."""
    rng = random.Random(seed)
    body_rows: list[dict[str, Any]] = []
    decl_rows: list[dict[str, Any]] = []
    dropped_len = 0
    windowed_count = 0

    for r in rows:
        orig_text = str(r.get("text", ""))
        w_text = window_fim_span(orig_text)
        if w_text is None:
            dropped_len += 1
            continue
        if len(w_text) < len(orig_text):
            windowed_count += 1
        item = dict(r)
        item["text"] = w_text
        if str(r.get("span_kind", "")) == "decl_block":
            decl_rows.append(item)
        else:
            body_rows.append(item)

    target_decl = int(limit * 0.15)
    target_body = limit - target_decl
    picked_body = _round_robin_by_repo(body_rows, target_body, rng)
    picked_decl = _round_robin_by_repo(decl_rows, max(target_decl, limit - len(picked_body)), rng)
    pool = picked_body + picked_decl
    if len(pool) < limit and len(picked_body) < len(body_rows):
        used = {id(x) for x in picked_body}
        extra = [x for x in body_rows if id(x) not in used]
        pool.extend(_round_robin_by_repo(extra, limit - len(pool), rng))

    meta = {
        "input_rows": len(rows),
        "dropped_middle_too_long_or_short": dropped_len,
        "windowed_rows_in_source": windowed_count,
        "pool_selected": len(pool),
        "pool_body_spans": len(picked_body),
        "pool_decl_spans": len(picked_decl),
    }
    return pool, meta


def compute_tail_middle_nll_from_logits(
    logits: Any,
    input_ids: Any,
    marker_ids: list[int],
    pad_id: int,
) -> list[float | None]:
    """Compute exact mean cross-entropy NLL over `<|fim_middle|>` tokens from tail-sliced logits.

    Assumes `input_ids` is shape `(B, L)` (left-padded) and `logits` is shape `(B, K, V)`
    covering the last `K` sequence positions `[L - K .. L - 1]`.
    """
    import torch.nn.functional as F

    bsz, seq_len = input_ids.shape
    tail_k = logits.shape[1]
    tail_offset = seq_len - tail_k
    m_len = len(marker_ids)
    results: list[float | None] = []

    for b in range(bsz):
        seq = input_ids[b].tolist()
        match_end = -1
        for pos in range(seq_len - m_len, -1, -1):
            if seq[pos : pos + m_len] == marker_ids:
                match_end = pos + m_len
                break
        if match_end == -1 or match_end >= seq_len:
            results.append(None)
            continue
        start_logit_seq_pos = match_end - 1
        if start_logit_seq_pos < tail_offset:
            results.append(None)
            continue

        rel_start = start_logit_seq_pos - tail_offset
        # Positions [match_end .. seq_len-1] are predicted by logits [rel_start .. tail_k-2]
        row_targets = input_ids[b, match_end:seq_len]
        row_logits = logits[b, rel_start : tail_k - 1, :].float()
        if row_logits.shape[0] != row_targets.shape[0] or row_targets.shape[0] == 0:
            results.append(None)
            continue

        valid_mask = row_targets != pad_id
        if not bool(valid_mask.any()):
            results.append(None)
            continue
        nll = F.cross_entropy(row_logits[valid_mask], row_targets[valid_mask], reduction="mean")
        val = float(nll.item())
        results.append(val if np.isfinite(val) else None)

    return results


def score_pool_surprise(
    rows: list[dict[str, Any]],
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    batch_size: int = 8,
    max_seq_len: int = 768,
) -> tuple[list[dict[str, Any]], float]:
    """Run local bf16 forward passes with `logits_to_keep` to score middle-token NLL."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    marker_ids = tok.encode(_FIM_MIDDLE, add_special_tokens=False)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
        use_kernels=False,
    )
    model.eval()

    # Pre-tokenize texts & find exact middle start distance from end for minimal logits_to_keep
    encoded_rows: list[tuple[int, list[int], int]] = []
    skipped_trunc = 0
    m_len = len(marker_ids)
    for orig_idx, row in enumerate(rows):
        ids = tok.encode(str(row["text"]), add_special_tokens=False, truncation=True, max_length=max_seq_len)
        match_end = -1
        for pos in range(len(ids) - m_len, -1, -1):
            if ids[pos : pos + m_len] == marker_ids:
                match_end = pos + m_len
                break
        if match_end == -1 or match_end >= len(ids):
            skipped_trunc += 1
            continue
        tail_need = (len(ids) - match_end) + 2
        encoded_rows.append((orig_idx, ids, tail_need))

    # Sort by sequence length to minimize left-padding overhead
    encoded_rows.sort(key=lambda x: len(x[1]))

    scores_by_idx: dict[int, float] = {}
    total_batches = (len(encoded_rows) + batch_size - 1) // batch_size
    for b_idx in range(total_batches):
        chunk = encoded_rows[b_idx * batch_size : (b_idx + 1) * batch_size]
        max_len = max(len(x[1]) for x in chunk)
        max_tail = max(x[2] for x in chunk)
        logits_k = min(max_len, max_tail)

        batch_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
        batch_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
        for r_i, (_, ids, _) in enumerate(chunk):
            slen = len(ids)
            batch_ids[r_i, max_len - slen :] = torch.tensor(ids, dtype=torch.long, device="cuda")
            batch_mask[r_i, max_len - slen :] = 1

        with torch.no_grad():
            out = model(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                use_cache=False,
                logits_to_keep=logits_k,
            )
            batch_nlls = compute_tail_middle_nll_from_logits(out.logits, batch_ids, marker_ids, pad_id)

        for (orig_idx, _, _), nll in zip(chunk, batch_nlls, strict=True):
            if nll is not None:
                scores_by_idx[orig_idx] = round(nll, 5)

        if (b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches:
            elapsed = time.perf_counter() - t0
            done_n = min(len(encoded_rows), (b_idx + 1) * batch_size)
            print(
                f"  scored {done_n}/{len(encoded_rows)} spans ({done_n / max(1e-3, elapsed):.1f} spans/s, "
                f"elapsed={elapsed:.1f}s)",
                flush=True,
            )

    scored_out: list[dict[str, Any]] = []
    for orig_idx, row in enumerate(rows):
        if orig_idx in scores_by_idx:
            item = dict(row)
            item["middle_nll"] = scores_by_idx[orig_idx]
            scored_out.append(item)

    elapsed_total = round(time.perf_counter() - t0, 2)
    print(f"Finished scoring {len(scored_out)}/{len(rows)} spans (skipped_trunc={skipped_trunc}) in {elapsed_total}s", flush=True)
    return scored_out, elapsed_total


def filter_goldilocks_spans(
    scored_rows: list[dict[str, Any]],
    low_q: float = 0.35,
    high_q: float = 0.90,
    thresholds: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    """Keep `[low_thresh, high_thresh]` Goldilocks spans, separating too-easy & too-noisy tails."""
    nlls = np.array([float(r["middle_nll"]) for r in scored_rows], dtype=np.float64)
    if thresholds is not None:
        low_t, high_t = thresholds
    else:
        low_t = float(np.quantile(nlls, low_q))
        high_t = float(np.quantile(nlls, high_q))

    too_easy: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    too_noisy: list[dict[str, Any]] = []
    for r in scored_rows:
        v = float(r["middle_nll"])
        if v < low_t:
            too_easy.append(r)
        elif v > high_t:
            too_noisy.append(r)
        else:
            kept.append(r)

    q_info = {
        "p10": round(float(np.quantile(nlls, 0.10)), 4),
        "p35": round(float(np.quantile(nlls, 0.35)), 4),
        "p50": round(float(np.quantile(nlls, 0.50)), 4),
        "p75": round(float(np.quantile(nlls, 0.75)), 4),
        "p90": round(float(np.quantile(nlls, 0.90)), 4),
        "low_thresh": round(low_t, 4),
        "high_thresh": round(high_t, 4),
    }
    return kept, too_easy, too_noisy, q_info


def _preview_row(row: dict[str, Any]) -> dict[str, Any]:
    txt = str(row.get("text", ""))
    mid = txt.split(_FIM_MIDDLE, 1)[1].replace(_EOS, "").strip() if _FIM_MIDDLE in txt else ""
    return {
        "repo": row.get("repo", ""),
        "path": row.get("path", ""),
        "span_kind": row.get("span_kind", ""),
        "middle_nll": row.get("middle_nll", None),
        "middle_preview": mid[:220],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _check_fim_retention_rate(rows: list[dict[str, Any]], model_name: str, max_length: int = 1024) -> float:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    marker_ids = tok.encode(_FIM_MIDDLE, add_special_tokens=False)
    m_len = len(marker_ids)
    kept = 0
    for r in rows:
        ids = tok.encode(str(r["text"]), add_special_tokens=False, truncation=True, max_length=max_length)
        if any(ids[i : i + m_len] == marker_ids for i in range(max(0, len(ids) - m_len + 1))):
            kept += 1
    return round(kept / max(1, len(rows)), 4)


def run_surprise_filter(
    v2_dir: Path = V2_DIR,
    out_dir: Path = V2_5_DIR,
    report_path: Path = REPORT_PATH,
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    pool_train: int = 5000,
    pool_val: int = 600,
    batch_size: int = 8,
    max_seq_len: int = 768,
    low_q: float = 0.35,
    high_q: float = 0.90,
    seed: int = 42,
) -> dict[str, Any]:
    if out_dir.resolve() in (v2_dir.resolve(), (v2_dir.parent / "curriculum").resolve()):
        raise ValueError("Refusing to overwrite frozen v1 or v2 curriculum directories.")

    raw_train = _read_jsonl(v2_dir / "ex1_smart_fim_train.jsonl")
    raw_val = _read_jsonl(v2_dir / "ex1_smart_fim_val.jsonl")

    tr_pool, tr_meta = select_stratified_pool(raw_train, limit=pool_train, seed=seed)
    va_pool, va_meta = select_stratified_pool(raw_val, limit=pool_val, seed=seed + 1)

    combined = tr_pool + va_pool
    print(f"Scoring combined pool: {len(tr_pool)} train + {len(va_pool)} val = {len(combined)} spans...", flush=True)
    scored_all, elapsed_sec = score_pool_surprise(
        combined,
        model_name=model_name,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
    )
    # Partition back cleanly using repo_split.json so zero leakage is guaranteed
    split_data = json.loads((v2_dir / "repo_split.json").read_text(encoding="utf-8"))
    val_repos = set(split_data["val_repos"])
    scored_tr = [r for r in scored_all if str(r.get("repo", "")) not in val_repos]
    scored_va = [r for r in scored_all if str(r.get("repo", "")) in val_repos]

    kept_tr, easy_tr, noisy_tr, tr_q = filter_goldilocks_spans(scored_tr, low_q=low_q, high_q=high_q)
    kept_va, easy_va, noisy_va, va_q = filter_goldilocks_spans(
        scored_va,
        thresholds=(tr_q["low_thresh"], tr_q["high_thresh"]),
    )
    if len(kept_va) < min(200, len(scored_va)):
        kept_va, easy_va, noisy_va, va_q = filter_goldilocks_spans(scored_va, low_q=low_q, high_q=high_q)

    # Save v2.5 directory & copy unchanged SFT/DPO/split files
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in _COPY_FROM_V2_FILES:
        src = v2_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    _write_jsonl(out_dir / "ex1_smart_fim_train.jsonl", kept_tr)
    _write_jsonl(out_dir / "ex1_smart_fim_val.jsonl", kept_va)

    retention_1024 = _check_fim_retention_rate(kept_tr, model_name=model_name, max_length=1024)
    v2_est_trunc = round(
        sum(1 for r in raw_train if len(str(r["text"]).split(_FIM_MIDDLE, 1)[0]) > 3600) / max(1, len(raw_train)),
        4,
    )

    v2_stats = json.loads((v2_dir / "curriculum_stats.json").read_text(encoding="utf-8"))
    est_tokens = sum(len(str(r["text"])) for r in kept_tr) // 4
    v2_5_stats = dict(v2_stats)
    v2_5_stats["version"] = "v2.5"
    v2_5_stats["out_dir"] = str(out_dir)
    v2_5_stats["exercises"] = dict(v2_stats["exercises"])
    v2_5_stats["exercises"]["ex1_smart_fim"] = {
        "train_rows": len(kept_tr),
        "val_rows": len(kept_va),
        "pool_train_scored": len(scored_tr),
        "pool_val_scored": len(scored_va),
        "dropped_too_easy_train": len(easy_tr),
        "dropped_too_noisy_train": len(noisy_tr),
        "fim_middle_retention_at_1024": retention_1024,
        "est_train_tokens": est_tokens,
        "unique_train_repos": len({r["repo"] for r in kept_tr}),
        "unique_val_repos": len({r["repo"] for r in kept_va}),
    }
    (out_dir / "curriculum_stats.json").write_text(json.dumps(v2_5_stats, indent=2), encoding="utf-8")

    easy_sorted = sorted(easy_tr, key=lambda r: float(r["middle_nll"]))
    mid_target = (tr_q["low_thresh"] + tr_q["high_thresh"]) / 2.0
    kept_sorted = sorted(kept_tr, key=lambda r: abs(float(r["middle_nll"]) - mid_target))
    noisy_sorted = sorted(noisy_tr, key=lambda r: float(r["middle_nll"]), reverse=True)

    report = {
        "model_name": model_name,
        "elapsed_seconds": elapsed_sec,
        "api_cost_usd": 0.0,
        "v2_before_mid_over_3600_chars_rate": v2_est_trunc,
        "v2_5_fim_middle_retention_at_1024": retention_1024,
        "train_pool_meta": tr_meta,
        "val_pool_meta": va_meta,
        "train_quantiles": tr_q,
        "val_quantiles": va_q,
        "train_kept": len(kept_tr),
        "train_dropped_easy": len(easy_tr),
        "train_dropped_noisy": len(noisy_tr),
        "val_kept": len(kept_va),
        "unique_train_repos": len({r["repo"] for r in kept_tr}),
        "unique_val_repos": len({r["repo"] for r in kept_va}),
        "samples": {
            "dropped_too_easy": [_preview_row(r) for r in easy_sorted[:2]],
            "kept_goldilocks": [_preview_row(r) for r in kept_sorted[:2]],
            "dropped_unpredictable_noise": [_preview_row(r) for r in noisy_sorted[:2]],
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Surprise-Filtered Curriculum v2.5 locally ($0 API spend).")
    parser.add_argument("--pool-train", type=int, default=5000)
    parser.add_argument("--pool-val", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--low-q", type=float, default=0.35)
    parser.add_argument("--high-q", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rep = run_surprise_filter(
        pool_train=args.pool_train,
        pool_val=args.pool_val,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        low_q=args.low_q,
        high_q=args.high_q,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=2))
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
