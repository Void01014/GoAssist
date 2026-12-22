"""Industrial-grade Legal Open-Source Godot 4 (config_version=5) Corpus Harvester.

StarCoder / FineWeb-Code style pipeline:
1. Star-sharded GitHub discovery across 8 buckets (`>=500` down to `5..9`) with caching & rate-limit handling.
2. Strict permissive SPDX license whitelist (MIT, Apache-2.0, BSD, CC0, ISC, Unlicense, Zlib).
3. 8-worker parallel blobless sparse checkout (`*.gd` + `project.godot` ONLY) + resumable checkpoint.
4. Evidence-backed 5-gate cleaning (`ml/data_cleaning.py`):
   - Strict `config_version=5` (Godot 4 only)
   - Boilerplate / stub filter
   - Data-table dump filter
   - Comment / noise / auto-generated filter
   - MinHash LSH near-deduplication (5-token shingles, threshold 0.80)
   - Static GDScript 4 validation (`check_script_static`, zero Godot 3 regressions)
5. Quality-tiered exports (`ml/data/corpus/`):
   - `cpt_raw_{train,val}.jsonl` (+ all Godot 4.7.2 ClassDB reference cards)
   - `cpt_fim_{train,val}.jsonl` (all clean Qwen2.5-Coder FIM spans)
   - `cpt_fim_gold_{train,val}.jsonl` (Gold-tier idiomatic Godot 4 FIM spans for quality ablation)
   - `sft_agent_{train,val}.jsonl` (scaled Godot 3->4 compiler-error repairs + JSON ArchitecturePlans)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from agents.schemas import ArchitecturePlan
from mcp_server.static_validator import check_script_static
from ml.data_cleaning import (
    MinHashDeduplicator,
    compute_godot4_quality_score,
    is_boilerplate_or_stub,
    is_comment_or_noise_heavy,
    is_data_table_dump,
    is_generated_dto_or_schema,
    is_test_or_harness_file,
)
from ml.prepare_lora_dataset import (
    _SYSTEM_ARCHITECT,
    _SYSTEM_GDSCRIPT,
    _architect_plan_pairs,
    _bugfix_migration_pairs,
)

CORPUS_DIR = Path(__file__).resolve().parent / "data" / "corpus"
REPOS_CACHE_DIR = CORPUS_DIR / "repos"
DISCOVERY_CACHE = CORPUS_DIR / "discovered_repos.json"
DISCOVERY_PROGRESS = CORPUS_DIR / "discovery_progress.json"
CLONE_CHECKPOINT = CORPUS_DIR / "clone_checkpoint.json"
CATALOG_PARQUET = Path(__file__).resolve().parent / "data" / "godot4_property_catalog.parquet"

PERMISSIVE_LICENSES: set[str] = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "ISC",
    "Unlicense",
    "Zlib",
}

EXCLUDED_DIRS: set[str] = {".godot", ".git", "gut", "gdUnit4", "gdUnit3", "goassist_bridge"}
STAR_SHARDS: list[str] = [
    "stars:>=500",
    "stars:200..499",
    "stars:100..199",
    "stars:50..99",
    "stars:25..49",
    "stars:15..24",
    "stars:10..14",
    "stars:5..9",
    "stars:3..4",
]

_CONFIG_VER_RE = re.compile(r"^\s*config_version\s*=\s*(\d+)", re.M)

_GD4_TO_GD3_CORRUPTIONS: list[tuple[str, re.Pattern[str], str]] = [
    ("export_annotation", re.compile(r"^(\s*)@export(?:\([^)]*\))?\s+var\b", re.M), r"\1export var"),
    ("onready_annotation", re.compile(r"^(\s*)@onready\s+var\b", re.M), r"\1onready var"),
    ("character_body_2d", re.compile(r"\bCharacterBody2D\b"), "KinematicBody2D"),
    ("character_body_3d", re.compile(r"\bCharacterBody3D\b"), "KinematicBody3D"),
    ("instantiate_call", re.compile(r"\.instantiate\s*\("), ".instance("),
    ("move_and_slide_args", re.compile(r"\bmove_and_slide\s*\(\s*\)"), "move_and_slide(velocity)"),
    ("tool_annotation", re.compile(r"^(\s*)@tool\s*$", re.M), r"\1tool"),
    ("node3d_spatial", re.compile(r"^(\s*extends\s+)Node3D\b", re.M), r"\1Spatial"),
]
_AWAIT_TIMER_RE = re.compile(r"""await\s+get_tree\(\)\.create_timer\(([^)]+)\)\.timeout""")


def is_license_allowed(spdx_id: str | None) -> bool:
    return bool(spdx_id) and spdx_id in PERMISSIVE_LICENSES


def discover_github_repos_sharded(
    target_count: int = 300,
    cache_path: Path = DISCOVERY_CACHE,
    progress_path: Path = DISCOVERY_PROGRESS,
) -> list[dict[str, Any]]:
    """Query GitHub Search API across non-overlapping star shards with persistent resume progress."""
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in json.loads(cache_path.read_text(encoding="utf-8")):
            cached[row["name"]] = row
    if len(cached) >= target_count:
        return sorted(cached.values(), key=lambda r: r.get("stars", 0), reverse=True)[:target_count]

    done_pages: set[str] = set()
    if progress_path.exists():
        done_pages = set(json.loads(progress_path.read_text(encoding="utf-8")).get("done_pages", []))
    elif len(cached) >= 700:
        # Skip already-covered high-star shards based on cached min_stars so we don't burn API quota
        min_cached = min(int(r.get("stars", 0)) for r in cached.values())
        for shard in STAR_SHARDS:
            low_match = re.search(r"stars:(?:>=)?(\d+)", shard)
            if low_match and int(low_match.group(1)) >= min_cached:
                for p in (1, 2, 3):
                    done_pages.add(f"{shard}:p{p}")

    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for shard in STAR_SHARDS:
        if len(cached) >= target_count:
            break
        for page in (1, 2, 3):
            if len(cached) >= target_count:
                break
            page_key = f"{shard}:p{page}"
            if page_key in done_pages:
                continue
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
                    wait_s = max(5, min(65, reset_ts - int(time.time()) + 2)) if reset_ts > 0 else 30
                    print(f"[warn] GitHub rate limit ({resp.status_code}) on '{shard}' p{page}; sleeping {wait_s}s ({len(cached)} cached)...")
                    if wait_s > 62:
                        break
                    time.sleep(wait_s)
                    resp = httpx.get(
                        "https://api.github.com/search/repositories",
                        params={"q": q, "sort": "stars", "per_page": 100, "page": page},
                        headers=headers,
                        timeout=20.0,
                    )
                    if resp.status_code != 200:
                        print(f"[warn] Still limited ({resp.status_code}) — stopping discovery with {len(cached)} repos.")
                        return sorted(cached.values(), key=lambda r: r.get("stars", 0), reverse=True)[:target_count]
                if resp.status_code != 200:
                    print(f"[warn] GitHub API {resp.status_code} on shard '{shard}' p{page}: {resp.text[:160]}")
                    break

                items = resp.json().get("items", [])
                done_pages.add(page_key)
                if not items:
                    progress_path.parent.mkdir(parents=True, exist_ok=True)
                    progress_path.write_text(json.dumps({"done_pages": sorted(done_pages)}, indent=2), encoding="utf-8")
                    break
                for item in items:
                    spdx = (item.get("license") or {}).get("spdx_id")
                    if not is_license_allowed(spdx):
                        continue
                    if item.get("archived") or item.get("disabled"):
                        continue
                    full_name = str(item.get("full_name", ""))
                    safe_name = full_name.replace("/", "__")
                    cached[safe_name] = {
                        "name": safe_name,
                        "full_name": full_name,
                        "url": str(item.get("clone_url", "")),
                        "stars": int(item.get("stargazers_count", 0)),
                        "license": str(spdx),
                    }

                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps(sorted(cached.values(), key=lambda r: r.get("stars", 0), reverse=True), indent=2),
                    encoding="utf-8",
                )
                progress_path.write_text(json.dumps({"done_pages": sorted(done_pages)}, indent=2), encoding="utf-8")

                remaining = int(resp.headers.get("x-ratelimit-remaining", "5"))
                if remaining <= 1 and len(cached) < target_count:
                    reset_ts = int(resp.headers.get("x-ratelimit-reset", "0"))
                    wait_s = max(5, min(65, reset_ts - int(time.time()) + 2)) if reset_ts > 0 else 25
                    print(f"[info] Rate limit low ({remaining} left); sleeping {wait_s}s ({len(cached)} cached)...")
                    time.sleep(wait_s)
                else:
                    time.sleep(0.5 if token else 2.0)

                if len(items) < 100:
                    break
            except httpx.HTTPError as exc:
                print(f"[warn] GitHub shard '{shard}' p{page} error: {exc}")
                break

    return sorted(cached.values(), key=lambda r: r.get("stars", 0), reverse=True)[:target_count]


def _run_git(args: list[str], timeout: int = 60) -> bool:
    try:
        proc = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _clone_gd_only(url: str, dest: Path) -> bool:
    if (dest / ".git").exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not _run_git(
        ["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(dest)],
        timeout=55,
    ):
        return False
    if not _run_git(["-C", str(dest), "sparse-checkout", "init", "--no-cone"], timeout=25):
        return False
    if not _run_git(
        ["-C", str(dest), "sparse-checkout", "set", "*.gd", "project.godot"],
        timeout=25,
    ):
        return False
    return _run_git(["-C", str(dest), "checkout"], timeout=55)


def _parallel_sparse_clone(
    candidates: list[dict[str, Any]],
    cache_dir: Path = REPOS_CACHE_DIR,
    checkpoint_path: Path = CLONE_CHECKPOINT,
    max_workers: int = 8,
) -> tuple[list[str], list[str]]:
    state: dict[str, list[str]] = {"ok": [], "failed": []}
    if checkpoint_path.exists():
        loaded = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        state["ok"] = list(loaded.get("ok", []))
        state["failed"] = list(loaded.get("failed", []))

    done_ok = set(state["ok"])
    done_failed = set(state["failed"])
    to_clone = [
        c
        for c in candidates
        if c["name"] not in done_ok
        and c["name"] not in done_failed
        and c["full_name"] != "godotengine/godot-demo-projects"
        and not (cache_dir / c["name"] / ".git").exists()
    ]

    if to_clone:
        print(f"[clone] Cloning {len(to_clone)} new repos with {max_workers} parallel workers...")
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_clone_gd_only, spec["url"], cache_dir / spec["name"]): spec
                for spec in to_clone
            }
            for idx, fut in enumerate(as_completed(futs), start=1):
                spec = futs[fut]
                ok = False
                try:
                    ok = fut.result()
                except Exception:
                    ok = False
                if ok:
                    state["ok"].append(spec["name"])
                else:
                    state["failed"].append(spec["name"])
                if idx % 20 == 0 or idx == len(to_clone):
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    checkpoint_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    print(f"[clone] Progress {idx}/{len(to_clone)} (ok={len(state['ok'])}, failed={len(state['failed'])})")
    return state["ok"], state["failed"]


def find_project_config_version(gd_file: Path, repo_root: Path) -> int | None:
    curr = gd_file.parent
    repo_resolved = repo_root.resolve()
    while True:
        proj = curr / "project.godot"
        if proj.is_file():
            text = proj.read_text(encoding="utf-8", errors="ignore")
            m = _CONFIG_VER_RE.search(text)
            return int(m.group(1)) if m else None
        if curr.resolve() == repo_resolved or curr.parent == curr:
            return None
        curr = curr.parent


def is_godot4_project(gd_file: Path, repo_root: Path) -> bool:
    return find_project_config_version(gd_file, repo_root) == 5


def _normalize_for_dedup(content: str) -> str:
    return re.sub(r"\s+", " ", content).strip()


def make_fim_examples(
    content: str,
    rel_path: str,
    repo_name: str,
    license_name: str,
    max_spans: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    lines = content.splitlines()
    if len(lines) < 10:
        return []
    rng = random.Random(f"{seed}:{rel_path}")
    examples: list[dict[str, Any]] = []
    candidate_starts = [i for i in range(2, max(3, len(lines) - 3)) if lines[i].strip()]
    rng.shuffle(candidate_starts)

    used_ranges: list[tuple[int, int]] = []
    for start in candidate_starts:
        if len(examples) >= max_spans:
            break
        span_len = rng.randint(2, min(10, len(lines) - start - 1))
        end = start + span_len
        if any(not (end <= s or start >= e) for s, e in used_ranges):
            continue
        middle = "\n".join(lines[start:end])
        if len(middle.strip()) < 16:
            continue
        prefix = f"# file: {rel_path}\n" + "\n".join(lines[:start]) + "\n"
        suffix = "\n" + "\n".join(lines[end:])
        fim_text = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|endoftext|>"
        examples.append({"text": fim_text, "repo": repo_name, "path": rel_path, "license": license_name})
        used_ranges.append((start, end))
    return examples


def generate_gd3_repair_pair(
    clean_code: str,
    rel_path: str,
    max_bugs: int = 3,
    seed: int = 42,
) -> dict[str, Any] | None:
    rng = random.Random(f"{seed}:{rel_path}")
    corrupted = clean_code
    applied: list[str] = []
    rules = list(_GD4_TO_GD3_CORRUPTIONS)
    rng.shuffle(rules)
    for name, pat, repl in rules:
        if len(applied) >= max_bugs:
            break
        updated, count = pat.subn(repl, corrupted, count=2)
        if count > 0:
            corrupted = updated
            applied.append(name)

    if len(applied) < max_bugs:
        updated, count = _AWAIT_TIMER_RE.subn(r'yield(get_tree().create_timer(\1), "timeout")', corrupted, count=1)
        if count > 0:
            corrupted = updated
            applied.append("yield_timer")

    if not applied or corrupted == clean_code:
        return None
    broken_check = check_script_static(corrupted, f"res://{rel_path}")
    if broken_check.valid or not broken_check.errors:
        return None

    error_lines = "\n".join(
        f"- Line {err.line} [{err.code}]: {err.message}" for err in broken_check.errors[:6]
    )
    user_prompt = (
        f"Fix the following Godot 4 GDScript (`{rel_path}`) so it passes static validation "
        f"with zero Godot 3 regressions.\n\nDetected errors:\n{error_lines}\n\n"
        f"```gdscript\n{corrupted}\n```\nReturn ONLY the corrected GDScript 4 code."
    )
    return {
        "task": "gd3_to_gd4_programmatic_repair",
        "bugs_injected": applied,
        "messages": [
            {"role": "system", "content": _SYSTEM_GDSCRIPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": f"```gdscript\n{clean_code}\n```"},
        ],
    }


def generate_architect_plan_sft_pairs() -> list[dict[str, Any]]:
    pairs = list(_architect_plan_pairs())
    scenarios: list[tuple[str, dict[str, Any]]] = [
        (
            "Make the Player/Sprite2D slightly see-through (50% opacity).",
            {
                "goal": "Set Player/Sprite2D modulate alpha to 0.5.",
                "intent": "signals_and_ui",
                "create_nodes": [],
                "modify_properties": [
                    {
                        "node_path": "Player/Sprite2D",
                        "property_name": "modulate",
                        "value": {"type": "Color", "r": 1.0, "g": 1.0, "b": 1.0, "a": 0.5},
                    }
                ],
                "connect_signals": [],
                "target_node_path": "Player/Sprite2D",
                "script_path": "",
                "godot4_apis": ["CanvasItem.modulate"],
                "step_plan": ["Set Player/Sprite2D.modulate alpha to 0.5"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Rends le Sprite2D du joueur retourné horizontalement (flip).",
            {
                "goal": "Flip Player/Sprite2D horizontally via flip_h=true.",
                "intent": "scene_node_creation",
                "create_nodes": [],
                "modify_properties": [{"node_path": "Player/Sprite2D", "property_name": "flip_h", "value": True}],
                "connect_signals": [],
                "target_node_path": "Player/Sprite2D",
                "script_path": "",
                "godot4_apis": ["Sprite2D.flip_h"],
                "step_plan": ["Set Player/Sprite2D.flip_h to true"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Add a smooth-following Camera2D to the existing Player node with zoom 2x.",
            {
                "goal": "Create Camera2D under Player with smoothing and 2x zoom.",
                "intent": "scene_node_creation",
                "create_nodes": [
                    {
                        "parent_path": "Player",
                        "node_type": "Camera2D",
                        "node_name": "Camera2D",
                        "properties": {
                            "position_smoothing_enabled": True,
                            "position_smoothing_speed": 6.0,
                            "zoom": {"type": "Vector2", "x": 2.0, "y": 2.0},
                        },
                    }
                ],
                "modify_properties": [],
                "connect_signals": [],
                "target_node_path": "Player/Camera2D",
                "script_path": "",
                "godot4_apis": ["Camera2D.position_smoothing_enabled", "Camera2D.zoom"],
                "step_plan": ["Create Camera2D under Player with smoothing and zoom Vector2(2, 2)"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Make the platform CollisionShape2D jump-through from below.",
            {
                "goal": "Enable one_way_collision on Platform/CollisionShape2D.",
                "intent": "physics_movement_script",
                "create_nodes": [],
                "modify_properties": [
                    {"node_path": "Platform/CollisionShape2D", "property_name": "one_way_collision", "value": True}
                ],
                "connect_signals": [],
                "target_node_path": "Platform/CollisionShape2D",
                "script_path": "",
                "godot4_apis": ["CollisionShape2D.one_way_collision"],
                "step_plan": ["Set Platform/CollisionShape2D.one_way_collision to true"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Stop the Crate RigidBody2D from falling due to gravity.",
            {
                "goal": "Set Crate.gravity_scale to 0.0.",
                "intent": "physics_movement_script",
                "create_nodes": [],
                "modify_properties": [{"node_path": "Crate", "property_name": "gravity_scale", "value": 0.0}],
                "connect_signals": [],
                "target_node_path": "Crate",
                "script_path": "",
                "godot4_apis": ["RigidBody2D.gravity_scale"],
                "step_plan": ["Set Crate.gravity_scale to 0.0"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Configure the existing Timer named DashTimer to fire only once every 0.4 seconds.",
            {
                "goal": "Configure DashTimer as one_shot with wait_time=0.4.",
                "intent": "signals_and_ui",
                "create_nodes": [],
                "modify_properties": [
                    {"node_path": "DashTimer", "property_name": "one_shot", "value": True},
                    {"node_path": "DashTimer", "property_name": "wait_time", "value": 0.4},
                ],
                "connect_signals": [],
                "target_node_path": "DashTimer",
                "script_path": "",
                "godot4_apis": ["Timer.one_shot", "Timer.wait_time"],
                "step_plan": ["Set DashTimer.one_shot=true", "Set DashTimer.wait_time=0.4"],
                "requires_scene_mutation": True,
                "requires_script": False,
            },
        ),
        (
            "Ajoute une zone Area2D nommée Hitbox avec un CircleShape2D et connecte body_entered au Player.",
            {
                "goal": "Create Hitbox Area2D with CircleShape2D and connect body_entered to Player.",
                "intent": "signals_and_ui",
                "create_nodes": [
                    {"parent_path": ".", "node_type": "Area2D", "node_name": "Hitbox"},
                    {
                        "parent_path": "Hitbox",
                        "node_type": "CollisionShape2D",
                        "node_name": "CollisionShape2D",
                        "properties": {"shape": {"type": "CircleShape2D", "radius": 20.0}},
                    },
                ],
                "modify_properties": [],
                "connect_signals": [
                    {
                        "source_path": "Hitbox",
                        "signal_name": "body_entered",
                        "target_path": "Player",
                        "method_name": "_on_hitbox_body_entered",
                    }
                ],
                "target_node_path": "Hitbox",
                "script_path": "res://scripts/hitbox.gd",
                "godot4_apis": ["Area2D.body_entered", "CircleShape2D"],
                "step_plan": [
                    "Create Hitbox Area2D and CircleShape2D collider",
                    "Connect Hitbox.body_entered to Player._on_hitbox_body_entered",
                ],
                "requires_scene_mutation": True,
                "requires_script": True,
            },
        ),
    ]
    for node_path, tex_path in [
        ("Player/Sprite2D", "res://assets/hero.png"),
        ("Enemy/Sprite2D", "res://assets/enemy.png"),
        ("Coin/Sprite2D", "res://sprites/coin.svg"),
        ("Boss/Sprite2D", "res://OC.png"),
        ("Background/Sprite2D", "res://icon.svg"),
    ]:
        label = node_path.split("/")[0]
        scenarios.append(
            (
                f"Assign {tex_path} as the texture of the existing {label} sprite.",
                {
                    "goal": f"Set {node_path}.texture to {tex_path}.",
                    "intent": "scene_node_creation",
                    "create_nodes": [],
                    "modify_properties": [{"node_path": node_path, "property_name": "texture", "value": tex_path}],
                    "connect_signals": [],
                    "target_node_path": node_path,
                    "script_path": "",
                    "godot4_apis": ["Sprite2D.texture"],
                    "step_plan": [f"Call set_node_property on {node_path}.texture = {tex_path}"],
                    "requires_scene_mutation": True,
                    "requires_script": False,
                },
            )
        )
    for prompt, plan_dict in scenarios:
        validated = ArchitecturePlan.model_validate(plan_dict)
        pairs.append(
            {
                "task": "architect_plan_json",
                "messages": [
                    {"role": "system", "content": _SYSTEM_ARCHITECT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": json.dumps(validated.model_dump())},
                ],
            }
        )
    return pairs


def _build_classdb_cpt_docs(catalog_path: Path = CATALOG_PARQUET) -> list[dict[str, Any]]:
    if not catalog_path.exists():
        return []
    df = pd.read_parquet(catalog_path)
    docs: list[dict[str, Any]] = []
    for cls_name, sub in df.groupby("class_name", sort=True):
        if len(sub) < 2:
            continue
        inherits = str(sub.iloc[0]["inherits"])
        version = str(sub.iloc[0]["godot_version"])
        lines = [f"# {version} Class Reference: {cls_name} (inherits {inherits})"]
        props = sub[sub["kind"] == "property"]
        if not props.empty:
            lines.append("## Properties")
            for _, row in props.head(35).iterrows():
                lines.append(f"- {row['symbol_name']}: {row['value_type']} — {str(row['description'])[:160]}")
        sigs = sub[sub["kind"] == "signal"]
        if not sigs.empty:
            lines.append("## Signals")
            for _, row in sigs.head(20).iterrows():
                lines.append(f"- signal {row['symbol_name']} — {str(row['description'])[:160]}")
        docs.append(
            {
                "text": "\n".join(lines) + "\n<|endoftext|>",
                "repo": "godot-4.7.2-classdb",
                "path": f"classdb/{cls_name}.md",
                "license": "CC-BY-3.0",
            }
        )
    return docs


def _estimate_tokens(rows: list[dict[str, Any]]) -> int:
    total = 0
    for r in rows:
        if "text" in r:
            total += len(str(r["text"]))
        elif "messages" in r:
            total += sum(len(str(m.get("content", ""))) for m in r["messages"])
    return total // 4


def _length_percentiles(rows: list[dict[str, Any]]) -> dict[str, int]:
    if not rows:
        return {"p50_tokens": 0, "p90_tokens": 0, "max_tokens": 0}
    lens = sorted(
        (len(str(r["text"])) if "text" in r else sum(len(str(m.get("content", ""))) for m in r["messages"])) // 4
        for r in rows
    )
    n = len(lens)
    return {
        "p50_tokens": lens[int(n * 0.5)],
        "p90_tokens": lens[min(n - 1, int(n * 0.9))],
        "max_tokens": lens[-1],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def collect_corpus(
    local_repos: list[dict[str, Any]],
    github_discover: int = 0,
    max_workers: int = 8,
    max_files_per_repo: int = 150,
    out_dir: Path = CORPUS_DIR,
    max_repair_pairs: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_by_name: dict[str, dict[str, Any]] = {}
    all_repos: list[dict[str, Any]] = list(local_repos)
    seen_repo_names = {r["name"] for r in all_repos}

    discovered_count = 0
    cloned_ok: list[str] = []
    cloned_failed: list[str] = []

    if github_discover > 0:
        candidates = discover_github_repos_sharded(target_count=github_discover)
        discovered_count = len(candidates)
        for c in candidates:
            meta_by_name[c["name"]] = c
        cloned_ok, cloned_failed = _parallel_sparse_clone(
            candidates, cache_dir=REPOS_CACHE_DIR, max_workers=max_workers
        )

    # Also load cached discovery metadata for accurate stars/licenses
    if DISCOVERY_CACHE.exists():
        for row in json.loads(DISCOVERY_CACHE.read_text(encoding="utf-8")):
            meta_by_name.setdefault(row["name"], row)

    if REPOS_CACHE_DIR.is_dir():
        for cached in sorted(REPOS_CACHE_DIR.iterdir()):
            if cached.is_dir() and cached.name not in seen_repo_names:
                meta = meta_by_name.get(cached.name, {})
                all_repos.append(
                    {
                        "name": cached.name,
                        "full_name": meta.get("full_name", cached.name.replace("__", "/")),
                        "url": meta.get("url", f"https://github.com/{cached.name.replace('__', '/')}"),
                        "stars": meta.get("stars", 0),
                        "license": meta.get("license", "PERMISSIVE-CACHED"),
                        "path": cached,
                    }
                )
                seen_repo_names.add(cached.name)

    seen_exact: set[str] = set()
    minhash = MinHashDeduplicator(num_perm=64, bands=16, threshold=0.80, seed=seed)

    accepted_files: list[dict[str, Any]] = []
    funnel = {
        "total_gd_seen": 0,
        "rejected_non_godot4": 0,
        "rejected_test_suite": 0,
        "rejected_generated_dto": 0,
        "rejected_boilerplate_or_stub": 0,
        "rejected_data_table_dump": 0,
        "rejected_comment_or_noise": 0,
        "rejected_size_gt_500_lines": 0,
        "rejected_exact_dup": 0,
        "rejected_near_dup_minhash": 0,
        "rejected_static_check": 0,
        "rejected_per_repo_cap": 0,
        "accepted_total": 0,
        "accepted_gold_tier": 0,
        "accepted_silver_tier": 0,
    }
    repo_accepted_counts: dict[str, int] = {}

    for spec in all_repos:
        repo_name = str(spec["name"])
        repo_path = Path(spec["path"])
        license_name = str(spec.get("license", "MIT"))
        if not repo_path.is_dir():
            continue
        repo_candidates: list[dict[str, Any]] = []
        for gd_file in sorted(repo_path.rglob("*.gd")):
            if not gd_file.is_file() or any(excl in gd_file.parts for excl in EXCLUDED_DIRS):
                continue
            funnel["total_gd_seen"] += 1

            if not is_godot4_project(gd_file, repo_path):
                funnel["rejected_non_godot4"] += 1
                continue
            try:
                content = gd_file.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                continue

            rel_path = str(gd_file.relative_to(repo_path)).replace("\\", "/")
            if is_test_or_harness_file(rel_path, content):
                funnel["rejected_test_suite"] += 1
                continue
            if is_generated_dto_or_schema(rel_path, content):
                funnel["rejected_generated_dto"] += 1
                continue
            if len(content.splitlines()) > 500:
                funnel["rejected_size_gt_500_lines"] += 1
                continue
            if is_comment_or_noise_heavy(content):
                funnel["rejected_comment_or_noise"] += 1
                continue
            if is_boilerplate_or_stub(content):
                funnel["rejected_boilerplate_or_stub"] += 1
                continue
            if is_data_table_dump(content):
                funnel["rejected_data_table_dump"] += 1
                continue

            exact_h = hashlib.sha1(_normalize_for_dedup(content).encode("utf-8")).hexdigest()
            if exact_h in seen_exact:
                funnel["rejected_exact_dup"] += 1
                continue
            seen_exact.add(exact_h)

            is_near_dup, _ = minhash.check_and_add(content)
            if is_near_dup:
                funnel["rejected_near_dup_minhash"] += 1
                continue

            check = check_script_static(content, "res://scripts/corpus_check.gd")
            if not check.valid:
                funnel["rejected_static_check"] += 1
                continue

            q_score, q_tier = compute_godot4_quality_score(content)
            rel_parts = rel_path.split("/")
            group_key = f"{repo_name}/{'/'.join(rel_parts[:2])}" if len(rel_parts) >= 2 else repo_name
            repo_candidates.append(
                {
                    "repo": repo_name,
                    "group": group_key,
                    "path": rel_path,
                    "license": license_name,
                    "quality_score": q_score,
                    "quality_tier": q_tier,
                    "content": content,
                }
            )

        # Keep top quality files per repo so one utility repo cannot dominate the corpus
        if max_files_per_repo > 0 and len(repo_candidates) > max_files_per_repo:
            repo_candidates.sort(
                key=lambda r: (1 if r["quality_tier"] == "gold" else 0, r["quality_score"]),
                reverse=True,
            )
            funnel["rejected_per_repo_cap"] += len(repo_candidates) - max_files_per_repo
            repo_candidates = repo_candidates[:max_files_per_repo]

        for item in repo_candidates:
            funnel["accepted_total"] += 1
            funnel["accepted_gold_tier" if item["quality_tier"] == "gold" else "accepted_silver_tier"] += 1
            accepted_files.append(item)
        repo_accepted_counts[repo_name] = len(repo_candidates)

    groups = sorted({f["group"] for f in accepted_files})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_group_count = max(1, int(len(groups) * 0.08)) if len(groups) >= 8 else 0
    val_groups = set(groups[:val_group_count])

    train_files = [f for f in accepted_files if f["group"] not in val_groups]
    val_files = [f for f in accepted_files if f["group"] in val_groups]

    # 1. Raw Next-Token CPT (+ ALL Godot 4.7.2 ClassDB reference cards)
    classdb_docs = _build_classdb_cpt_docs()
    cpt_raw_train = [
        {
            "text": f"# godot4_file: {f['path']}\n{f['content']}\n<|endoftext|>",
            "repo": f["repo"],
            "path": f["path"],
            "license": f["license"],
            "quality_tier": f["quality_tier"],
        }
        for f in train_files
    ] + classdb_docs
    cpt_raw_val = [
        {
            "text": f"# godot4_file: {f['path']}\n{f['content']}\n<|endoftext|>",
            "repo": f["repo"],
            "path": f["path"],
            "license": f["license"],
            "quality_tier": f["quality_tier"],
        }
        for f in val_files
    ]

    # 2. Qwen2.5-Coder FIM CPT (All Clean + Gold-Only Ablation Set)
    cpt_fim_train: list[dict[str, Any]] = []
    cpt_fim_gold_train: list[dict[str, Any]] = []
    for f in train_files:
        spans = make_fim_examples(f["content"], f["path"], f["repo"], f["license"], max_spans=3, seed=seed)
        cpt_fim_train.extend(spans)
        if f["quality_tier"] == "gold":
            cpt_fim_gold_train.extend(spans)

    cpt_fim_val: list[dict[str, Any]] = []
    cpt_fim_gold_val: list[dict[str, Any]] = []
    for f in val_files:
        spans = make_fim_examples(f["content"], f["path"], f["repo"], f["license"], max_spans=2, seed=seed)
        cpt_fim_val.extend(spans)
        if f["quality_tier"] == "gold":
            cpt_fim_gold_val.extend(spans)

    # 3. Stage 2 Surgical Agent SFT
    prog_repairs_train: list[dict[str, Any]] = []
    for f in train_files:
        if len(prog_repairs_train) >= max_repair_pairs:
            break
        pair = generate_gd3_repair_pair(f["content"], f["path"], seed=seed)
        if pair is not None:
            prog_repairs_train.append(pair)

    prog_repairs_val: list[dict[str, Any]] = []
    for f in val_files:
        if len(prog_repairs_val) >= max(20, max_repair_pairs // 10):
            break
        pair = generate_gd3_repair_pair(f["content"], f["path"], seed=seed)
        if pair is not None:
            prog_repairs_val.append(pair)

    arch_pairs = generate_architect_plan_sft_pairs()
    rng.shuffle(arch_pairs)
    arch_split = max(1, int(len(arch_pairs) * 0.85))
    sft_agent_train = _bugfix_migration_pairs() + prog_repairs_train + arch_pairs[:arch_split]
    sft_agent_val = prog_repairs_val + arch_pairs[arch_split:]
    rng.shuffle(sft_agent_train)
    rng.shuffle(sft_agent_val)

    _write_jsonl(out_dir / "cpt_raw_train.jsonl", cpt_raw_train)
    _write_jsonl(out_dir / "cpt_raw_val.jsonl", cpt_raw_val)
    _write_jsonl(out_dir / "cpt_fim_train.jsonl", cpt_fim_train)
    _write_jsonl(out_dir / "cpt_fim_val.jsonl", cpt_fim_val)
    _write_jsonl(out_dir / "cpt_fim_gold_train.jsonl", cpt_fim_gold_train)
    _write_jsonl(out_dir / "cpt_fim_gold_val.jsonl", cpt_fim_gold_val)
    _write_jsonl(out_dir / "sft_agent_train.jsonl", sft_agent_train)
    _write_jsonl(out_dir / "sft_agent_val.jsonl", sft_agent_val)

    provenance = [
        {
            "name": s["name"],
            "full_name": s.get("full_name", s["name"]),
            "url": s.get("url", str(s["path"])),
            "stars": s.get("stars", 0),
            "license": s.get("license", "MIT"),
            "accepted_gd_files": repo_accepted_counts.get(s["name"], 0),
        }
        for s in all_repos
        if repo_accepted_counts.get(s["name"], 0) > 0
    ]
    provenance.sort(key=lambda r: r["accepted_gd_files"], reverse=True)
    (out_dir / "provenance_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    stats = {
        "github_discovered": discovered_count,
        "cloned_ok_total": len(cloned_ok),
        "cloned_failed_total": len(cloned_failed),
        "repos_with_accepted_files": len(provenance),
        "cleaning_funnel": funnel,
        "train_files": len(train_files),
        "val_files": len(val_files),
        "classdb_docs_added": len(classdb_docs),
        "formats": {
            "cpt_raw_train_rows": len(cpt_raw_train),
            "cpt_raw_val_rows": len(cpt_raw_val),
            "cpt_raw_est_tokens": _estimate_tokens(cpt_raw_train),
            "cpt_raw_len_pct": _length_percentiles(cpt_raw_train),
            "cpt_fim_train_rows": len(cpt_fim_train),
            "cpt_fim_val_rows": len(cpt_fim_val),
            "cpt_fim_est_tokens": _estimate_tokens(cpt_fim_train),
            "cpt_fim_len_pct": _length_percentiles(cpt_fim_train),
            "cpt_fim_gold_train_rows": len(cpt_fim_gold_train),
            "cpt_fim_gold_val_rows": len(cpt_fim_gold_val),
            "cpt_fim_gold_est_tokens": _estimate_tokens(cpt_fim_gold_train),
            "sft_agent_train_rows": len(sft_agent_train),
            "sft_agent_val_rows": len(sft_agent_val),
            "sft_programmatic_repairs_train": len(prog_repairs_train),
            "sft_programmatic_repairs_val": len(prog_repairs_val),
            "sft_architect_plan_pairs": len(arch_pairs),
            "sft_agent_est_tokens": _estimate_tokens(sft_agent_train),
        },
        "top_repos": provenance[:15],
        "out_dir": str(out_dir),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale legal Godot 4 corpus & export ablation JSONLs.")
    parser.add_argument("--local-repo", action="append", default=[], help="Local Godot 4 repo path.")
    parser.add_argument("--github-discover", type=int, default=0, help="Target count of GitHub MIT/Apache Godot 4 repos.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-files-per-repo", type=int, default=150)
    parser.add_argument("--max-repair-pairs", type=int, default=2000)
    parser.add_argument("--out-dir", default=str(CORPUS_DIR))
    args = parser.parse_args()

    local_specs: list[dict[str, Any]] = []
    for raw_p in args.local_repo:
        p = Path(raw_p)
        local_specs.append({"name": p.name, "full_name": p.name, "path": p, "license": "MIT", "stars": 0})

    stats = collect_corpus(
        local_repos=local_specs,
        github_discover=args.github_discover,
        max_workers=args.max_workers,
        max_files_per_repo=args.max_files_per_repo,
        out_dir=Path(args.out_dir),
        max_repair_pairs=args.max_repair_pairs,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
