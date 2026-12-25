"""Quarantined Batch-4 Godot 4 Expansion Harvester & 11-Gate Ultra-Thorough Cleaner.

HARD GUARANTEE: Opens ALL existing corpus/curriculum files strictly READ-ONLY.
Writes ALL newly discovered repos, clones, split files, cleaned JSONL exports,
and quality audit reports strictly inside `ml/data/corpus_expansion/`.

11-Gate Cleaning Funnel (upgraded with Round-3 overnight-failure gates):
  1. `non_godot4_config`            : nearest `project.godot` must have `config_version=5`
  2. `size_or_line_bounds`          : `12 <= total_lines <= 450` and `max_line_len <= 320`
  3. `test_or_harness`              : unit-test suites, mocks, specs, `*TestSuite`
  4. `generated_dto_or_schema`      : generated API DTOs / pure JSON wrapper classes
  5. `editor_plugin_plumbing`       : `EditorPlugin` / Inspector / Importer scripts (`@tool` bleed!)
  6. `misplaced_annotation`         : `@tool` / `@icon` after `extends`, or fake `@tool_node`/`@export_string`
  7. `heavy_preload_manifest`       : scripts overloaded with hardcoded `preload("res://...")` paths
  8. `boilerplate_noise_or_table`   : editor templates, `pass` stubs, data dumps, comment-heavy noise
  9. `static_validator_fail`        : regex GDScript 4 static validation (zero GD3 regressions)
 10. `anti_pattern_or_low_idiom`    : zero veteran anti-patterns; idiom or veteran score >= 0.40
 11. `exact_or_minhash_dup_vs_21k`  : pre-seeded with ALL 20,992 existing vault scripts!
 Plus per-repo cap (`max_files_per_repo=80`, ranked by `veteran_score + quality_score`)
 and parallel real `Godot_v4.7.2 --headless --check-only` verification on standalone scripts!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from mcp_server.static_validator import check_script_static
from ml.build_curriculum import _load_corpus_files
from ml.collect_godot4_corpus import (
    DISCOVERY_CACHE as BASE_DISCOVERY_CACHE,
)
from ml.collect_godot4_corpus import (
    EXCLUDED_DIRS,
    _normalize_for_dedup,
    _parallel_sparse_clone,
    find_project_config_version,
    is_license_allowed,
)
from ml.data_cleaning import (
    MinHashDeduplicator,
    code_metrics,
    compute_godot4_quality_score,
    has_misplaced_file_annotation,
    is_boilerplate_or_stub,
    is_comment_or_noise_heavy,
    is_data_table_dump,
    is_editor_plugin_plumbing,
    is_generated_dto_or_schema,
    is_heavy_preload_or_asset_manifest,
    is_standalone_checkable,
    is_test_or_harness_file,
)
from ml.veteran_scorer import score_veteran_idioms

DATA_ROOT = Path(__file__).resolve().parent / "data"
BASE_CORPUS_DIR = DATA_ROOT / "corpus"
BASE_CLONE_CKPT = BASE_CORPUS_DIR / "clone_checkpoint.json"
BASE_SPLIT_PATH = DATA_ROOT / "curriculum" / "repo_split.json"

EXP_DIR = DATA_ROOT / "corpus_expansion"
EXP_REPOS_DIR = EXP_DIR / "repos"
EXP_DISCOVERY_PATH = EXP_DIR / "discovered_expansion_repos.json"
EXP_CLONE_CKPT = EXP_DIR / "clone_checkpoint.json"
EXP_SPLIT_PATH = EXP_DIR / "expansion_repo_split.json"
EXP_TRAIN_JSONL = EXP_DIR / "expansion_clean_train.jsonl"
EXP_VAL_JSONL = EXP_DIR / "expansion_clean_val.jsonl"
EXP_STANDALONE_JSONL = EXP_DIR / "expansion_standalone_verified.jsonl"
EXP_AUDIT_PATH = EXP_DIR / "expansion_quality_audit.json"

DEFAULT_GODOT_BIN = r"C:\Users\ycode\Downloads\Godot_v4.7.2-stable_win64.exe"

# Untouched GitHub Search pages for brand-new repos beyond the 1,251 already discovered
EXPANSION_QUERIES: list[tuple[str, list[int]]] = [
    ("stars:50..99", [4, 5, 6, 7, 8]),
    ("stars:25..49", [4, 5, 6, 7, 8]),
    ("stars:15..24", [4, 5, 6, 7, 8]),
    ("stars:10..14", [3, 4, 5, 6, 7, 8]),
    ("stars:5..9", [1, 2, 3, 4, 5]),
]

_MISSING_SCOPE_RE = re.compile(
    r"(not declared in the current scope|Could not find type|Could not find base class|"
    r"Could not preload resource|Cannot infer the type|does not exist)",
    re.I,
)


def _sha1_norm(content: str) -> str:
    return hashlib.sha1(_normalize_for_dedup(content).encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_existing_vault_baseline() -> tuple[set[str], set[str], MinHashDeduplicator, int]:
    """Load existing repo names, SHA-1 hashes, and MinHash signatures strictly READ-ONLY."""
    existing_repos: set[str] = set()
    if BASE_CLONE_CKPT.is_file():
        ck = json.loads(BASE_CLONE_CKPT.read_text(encoding="utf-8"))
        existing_repos.update(ck.get("ok", []))
        existing_repos.update(ck.get("failed", []))
    if BASE_SPLIT_PATH.is_file():
        sp = json.loads(BASE_SPLIT_PATH.read_text(encoding="utf-8"))
        existing_repos.update(sp.get("train_repos", []))
        existing_repos.update(sp.get("val_repos", []))
    existing_repos.add("godotengine__godot-demo-projects")

    existing_sha1: set[str] = set()
    minhash = MinHashDeduplicator(num_perm=64, bands=16, threshold=0.80, seed=42)
    base_files = _load_corpus_files(BASE_CORPUS_DIR)
    for f in base_files:
        existing_repos.add(f["repo"])
        txt = str(f["content"])
        existing_sha1.add(_sha1_norm(txt))
        minhash.check_and_add(txt)
    return existing_repos, existing_sha1, minhash, len(base_files)


def discover_new_expansion_repos(
    existing_repos: set[str],
    target_new_repos: int = 300,
    out_path: Path = EXP_DISCOVERY_PATH,
) -> list[dict[str, Any]]:
    """Collect brand-new permissive repos from uncloned cache first, then untouched GitHub pages."""
    found: dict[str, dict[str, Any]] = {}

    if out_path.is_file():
        for row in json.loads(out_path.read_text(encoding="utf-8")):
            if row["name"] not in existing_repos:
                found[row["name"]] = row

    # 1. Free reuse: uncloned permissive repos already listed in base discovered_repos.json
    if BASE_DISCOVERY_CACHE.is_file():
        for row in json.loads(BASE_DISCOVERY_CACHE.read_text(encoding="utf-8")):
            name = str(row.get("name", ""))
            if name and name not in existing_repos and name not in found and is_license_allowed(row.get("license")):
                found[name] = row

    print(f"[discover] Starting with {len(found)} uncloned cached/prior expansion candidates (target={target_new_repos}).", flush=True)

    # 2. Query untouched GitHub Search API pages
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    rate_stopped = False
    for shard, pages in EXPANSION_QUERIES:
        if len(found) >= target_new_repos or rate_stopped:
            break
        for page in pages:
            if len(found) >= target_new_repos:
                break
            q = f"language:GDScript {shard} pushed:>2023-06-01"
            try:
                resp = httpx.get(
                    "https://api.github.com/search/repositories",
                    params={"q": q, "sort": "stars", "per_page": 100, "page": page},
                    headers=headers,
                    timeout=20.0,
                )
                if resp.status_code in (403, 429):
                    reset_ts = int(resp.headers.get("x-ratelimit-reset", "0"))
                    wait_s = max(5, min(65, reset_ts - int(time.time()) + 2)) if reset_ts > 0 else 25
                    if reset_ts > 0 and (reset_ts - int(time.time())) > 65:
                        print(f"[discover] Rate limit reset too far away; proceeding with {len(found)} repos.", flush=True)
                        rate_stopped = True
                        break
                    print(f"[discover] Rate limit ({resp.status_code}); sleeping {wait_s}s ({len(found)} found)...", flush=True)
                    time.sleep(wait_s)
                    resp = httpx.get(
                        "https://api.github.com/search/repositories",
                        params={"q": q, "sort": "stars", "per_page": 100, "page": page},
                        headers=headers,
                        timeout=20.0,
                    )
                    if resp.status_code != 200:
                        print(f"[discover] Still rate-limited ({resp.status_code}); proceeding with {len(found)} repos.", flush=True)
                        rate_stopped = True
                        break
                if resp.status_code != 200:
                    print(f"[discover] HTTP {resp.status_code} on {shard} p{page}; skipping shard.", flush=True)
                    break

                items = resp.json().get("items", [])
                if not items:
                    break
                added_here = 0
                for item in items:
                    spdx = (item.get("license") or {}).get("spdx_id")
                    if not is_license_allowed(spdx) or item.get("archived") or item.get("disabled"):
                        continue
                    full_name = str(item.get("full_name", ""))
                    safe_name = full_name.replace("/", "__")
                    if safe_name in existing_repos or safe_name in found:
                        continue
                    found[safe_name] = {
                        "name": safe_name,
                        "full_name": full_name,
                        "url": str(item.get("clone_url", "")),
                        "stars": int(item.get("stargazers_count", 0)),
                        "license": str(spdx),
                    }
                    added_here += 1
                print(f"[discover] {shard} p{page}: +{added_here} new permissive repos (total={len(found)})", flush=True)
                time.sleep(0.4 if token else 2.2)
                if len(items) < 100:
                    break
            except httpx.HTTPError as exc:
                print(f"[discover] Network error on {shard} p{page}: {exc}", flush=True)
                break

    ordered = sorted(found.values(), key=lambda r: int(r.get("stars", 0)), reverse=True)[:target_new_repos]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    return ordered


def _classify_cli_failure(errors: list[str]) -> bool:
    """Return True if CLI failure appears to be a real syntax/parse bug (not missing autoload/external type)."""
    joined = " ".join(errors)
    if _MISSING_SCOPE_RE.search(joined):
        return False
    return "Parse Error" in joined or "ERROR:" in joined


def _verify_one_cli(item: dict[str, Any], godot_bin: str) -> tuple[dict[str, Any], bool, bool]:
    """Run real Godot 4.7.2 --check-only on one standalone script. Returns (item, passed, real_syntax_err)."""
    res = check_script_static(item["content"], f"res://{item['path']}", godot_bin=godot_bin)
    if res.valid:
        return item, True, False
    msgs = [e.message for e in res.errors]
    return item, False, _classify_cli_failure(msgs)


def farm_clean_expansion(
    target_new_repos: int = 300,
    max_workers: int = 8,
    max_files_per_repo: int = 80,
    cli_verify_limit: int = 500,
    godot_bin: str = DEFAULT_GODOT_BIN,
    seed: int = 42,
) -> dict[str, Any]:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("[1/5] Loading existing 21k vault baseline (READ-ONLY) for cross-vault dedup...", flush=True)
    existing_repos, existing_sha1, minhash, base_file_count = load_existing_vault_baseline()
    print(f"      Baseline loaded: {len(existing_repos)} excluded repos, {base_file_count} existing scripts.", flush=True)

    print("[2/5] Discovering brand-new permissive Godot 4 repos...", flush=True)
    candidates = discover_new_expansion_repos(existing_repos, target_new_repos=target_new_repos)
    print(f"      Ready to clone: {len(candidates)} candidate repos.", flush=True)

    print("[3/5] Cloning *.gd + project.godot into quarantined corpus_expansion/repos/...", flush=True)
    ok_repos, failed_repos = _parallel_sparse_clone(
        candidates,
        cache_dir=EXP_REPOS_DIR,
        checkpoint_path=EXP_CLONE_CKPT,
        max_workers=max_workers,
    )
    meta_by_name = {c["name"]: c for c in candidates}

    print("[4/5] Running 11-gate ultra-thorough cleaning & cross-vault MinHash dedup...", flush=True)
    reject_counts: dict[str, int] = {
        "non_godot4_config": 0,
        "size_or_line_bounds": 0,
        "test_or_harness": 0,
        "generated_dto_or_schema": 0,
        "editor_plugin_plumbing": 0,
        "misplaced_annotation": 0,
        "heavy_preload_manifest": 0,
        "boilerplate_noise_or_table": 0,
        "static_validator_fail": 0,
        "anti_pattern_or_low_idiom": 0,
        "per_repo_cap": 0,
        "exact_or_minhash_dup_vs_21k": 0,
        "cli_real_syntax_error": 0,
    }
    total_scanned = 0
    seen_sha1: set[str] = set(existing_sha1)
    accepted_all: list[dict[str, Any]] = []

    for repo_name in sorted(set(ok_repos)):
        if repo_name in existing_repos:
            continue
        repo_dir = EXP_REPOS_DIR / repo_name
        if not repo_dir.is_dir():
            continue
        lic = str((meta_by_name.get(repo_name) or {}).get("license", "MIT"))
        repo_candidates: list[dict[str, Any]] = []

        for root, dirs, files in os.walk(repo_dir):
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
            for fname in files:
                if not fname.endswith(".gd"):
                    continue
                gd_path = Path(root) / fname
                total_scanned += 1
                rel_path = str(gd_path.relative_to(repo_dir)).replace("\\", "/")

                # Gate 1: Strict Godot 4 config_version=5
                if find_project_config_version(gd_path, repo_dir) != 5:
                    reject_counts["non_godot4_config"] += 1
                    continue

                try:
                    content = gd_path.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    continue

                # Gate 2: Size / line bounds
                m = code_metrics(content)
                if not (12 <= m["total_lines"] <= 450) or m["max_line_len"] > 320:
                    reject_counts["size_or_line_bounds"] += 1
                    continue

                # Gate 3: Test / harness
                if is_test_or_harness_file(rel_path, content):
                    reject_counts["test_or_harness"] += 1
                    continue

                # Gate 4: Generated DTO / schema
                if is_generated_dto_or_schema(rel_path, content):
                    reject_counts["generated_dto_or_schema"] += 1
                    continue

                # Gate 5: EditorPlugin / Inspector plumbing
                if is_editor_plugin_plumbing(rel_path, content):
                    reject_counts["editor_plugin_plumbing"] += 1
                    continue

                # Gate 6: Misplaced @tool/@icon or hallucinated annotations
                if has_misplaced_file_annotation(content):
                    reject_counts["misplaced_annotation"] += 1
                    continue

                # Gate 7: Heavy preload("res://...") asset manifests
                if is_heavy_preload_or_asset_manifest(content):
                    reject_counts["heavy_preload_manifest"] += 1
                    continue

                # Gate 8: Boilerplate / stub / data table / comment noise
                if is_boilerplate_or_stub(content) or is_data_table_dump(content) or is_comment_or_noise_heavy(content):
                    reject_counts["boilerplate_noise_or_table"] += 1
                    continue

                # Gate 9: Regex GDScript 4 static check
                if not check_script_static(content, f"res://{rel_path}", godot_bin=None).valid:
                    reject_counts["static_validator_fail"] += 1
                    continue

                # Gate 10: Veteran anti-patterns + quality floor
                vet = score_veteran_idioms(content)
                q_score, q_tier = compute_godot4_quality_score(content)
                if vet.anti_patterns or (q_score < 0.40 and vet.score < 0.40):
                    reject_counts["anti_pattern_or_low_idiom"] += 1
                    continue

                repo_candidates.append(
                    {
                        "repo": repo_name,
                        "path": rel_path,
                        "license": lic,
                        "quality_score": q_score,
                        "quality_tier": q_tier,
                        "veteran_score": vet.score,
                        "veteran_tier": vet.tier,
                        "standalone_checkable": is_standalone_checkable(content),
                        "godot_cli_verified": False,
                        "content": content,
                    }
                )

        # Per-repo cap ranked by veteran_score + quality_score
        repo_candidates.sort(key=lambda r: (r["veteran_score"] + r["quality_score"]), reverse=True)
        if len(repo_candidates) > max_files_per_repo:
            reject_counts["per_repo_cap"] += len(repo_candidates) - max_files_per_repo
            repo_candidates = repo_candidates[:max_files_per_repo]

        # Gate 11: Exact SHA-1 + MinHash LSH dedup against ALL 20,992 existing vault files + earlier expansion files
        for item in repo_candidates:
            h = _sha1_norm(item["content"])
            if h in seen_sha1:
                reject_counts["exact_or_minhash_dup_vs_21k"] += 1
                continue
            is_dup, _ = minhash.check_and_add(item["content"])
            if is_dup:
                reject_counts["exact_or_minhash_dup_vs_21k"] += 1
                continue
            seen_sha1.add(h)
            accepted_all.append(item)

    print(
        f"      Scanned={total_scanned}, pre-CLI accepted={len(accepted_all)} across "
        f"{len({r['repo'] for r in accepted_all})} repos.",
        flush=True,
    )

    # Step 5: Real Godot 4.7.2 --check-only verification on standalone candidates
    cli_checked = 0
    cli_passed = 0
    cli_dropped_syntax = 0
    standalone_pool = [r for r in accepted_all if r["standalone_checkable"]]
    standalone_pool.sort(key=lambda r: (r["veteran_score"] + r["quality_score"]), reverse=True)
    to_verify = standalone_pool[:cli_verify_limit]
    drop_keys: set[tuple[str, str]] = set()

    if to_verify and Path(godot_bin).is_file():
        print(f"[5/5] Verifying {len(to_verify)} standalone scripts with real Godot 4.7.2 --check-only...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_verify_one_cli, item, godot_bin) for item in to_verify]
            for idx, fut in enumerate(as_completed(futs), start=1):
                cli_checked += 1
                item, passed, real_err = fut.result()
                if passed:
                    item["godot_cli_verified"] = True
                    cli_passed += 1
                elif real_err:
                    drop_keys.add((item["repo"], item["path"]))
                    cli_dropped_syntax += 1
                if idx % 100 == 0 or idx == len(to_verify):
                    print(f"      CLI progress {idx}/{len(to_verify)} (verified_pass={cli_passed}, dropped_syntax={cli_dropped_syntax})", flush=True)
    else:
        print("[5/5] Skipping CLI verification (godot_bin missing or 0 standalone candidates).", flush=True)

    reject_counts["cli_real_syntax_error"] = cli_dropped_syntax
    final_accepted = [r for r in accepted_all if (r["repo"], r["path"]) not in drop_keys]
    standalone_verified = [r for r in final_accepted if r["godot_cli_verified"]]

    # Strict 90/10 repo-level split (0 overlap with itself AND 0 overlap with existing 795 repos)
    exp_repos = sorted({r["repo"] for r in final_accepted})
    rng = random.Random(seed)
    rng.shuffle(exp_repos)
    val_count = max(1, int(len(exp_repos) * 0.10)) if len(exp_repos) >= 2 else 0
    val_repos = sorted(exp_repos[:val_count])
    train_repos = sorted(exp_repos[val_count:])
    val_set = set(val_repos)

    train_rows = [r for r in final_accepted if r["repo"] not in val_set]
    val_rows = [r for r in final_accepted if r["repo"] in val_set]

    overlap_with_base = sorted(set(exp_repos) & existing_repos)
    overlap_internal = sorted(set(train_repos) & set(val_repos))
    assert not overlap_with_base, f"Leakage with existing vault: {overlap_with_base[:5]}"
    assert not overlap_internal, f"Internal train/val overlap: {overlap_internal[:5]}"

    _write_jsonl(EXP_TRAIN_JSONL, train_rows)
    _write_jsonl(EXP_VAL_JSONL, val_rows)
    _write_jsonl(EXP_STANDALONE_JSONL, standalone_verified)

    split_obj = {
        "train_repos": train_repos,
        "val_repos": val_repos,
        "overlap_internal_count": len(overlap_internal),
        "overlap_with_base_vault_count": len(overlap_with_base),
    }
    EXP_SPLIT_PATH.write_text(json.dumps(split_obj, indent=2), encoding="utf-8")

    # Compute summary quality stats
    gold_count = sum(1 for r in final_accepted if r["quality_tier"] == "gold")
    vet_tier_count = sum(1 for r in final_accepted if r["veteran_tier"] == "veteran")
    mean_vet = round(sum(r["veteran_score"] for r in final_accepted) / max(1, len(final_accepted)), 4)

    audit: dict[str, Any] = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base_vault_files_excluded": base_file_count,
        "base_vault_repos_excluded": len(existing_repos),
        "new_candidate_repos_discovered": len(candidates),
        "new_repos_cloned_ok": len(ok_repos),
        "new_repos_clone_failed": len(failed_repos),
        "total_gd_files_scanned": total_scanned,
        "rejection_funnel": reject_counts,
        "accepted_total_files": len(final_accepted),
        "accepted_unique_repos": len(exp_repos),
        "accepted_train_files": len(train_rows),
        "accepted_val_files": len(val_rows),
        "accepted_train_repos": len(train_repos),
        "accepted_val_repos": len(val_repos),
        "gold_tier_files": gold_count,
        "veteran_tier_files": vet_tier_count,
        "mean_veteran_score": mean_vet,
        "standalone_checkable_candidates": len(standalone_pool),
        "godot_cli_checked": cli_checked,
        "godot_cli_verified_pass": cli_passed,
        "overlap_internal_count": len(overlap_internal),
        "overlap_with_base_vault_count": len(overlap_with_base),
    }
    EXP_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Quarantined Batch-4 Godot 4 Expansion Harvester & 11-Gate Cleaner.")
    parser.add_argument("--target-new-repos", type=int, default=300)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-files-per-repo", type=int, default=80)
    parser.add_argument("--cli-verify-limit", type=int, default=500)
    parser.add_argument("--godot-bin", default=DEFAULT_GODOT_BIN)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    audit = farm_clean_expansion(
        target_new_repos=args.target_new_repos,
        max_workers=args.max_workers,
        max_files_per_repo=args.max_files_per_repo,
        cli_verify_limit=args.cli_verify_limit,
        godot_bin=args.godot_bin,
        seed=args.seed,
    )
    print("\n=== EXPANSION AUDIT ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
