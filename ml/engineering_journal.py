"""Living Microsoft Word Engineering Progression Journal for GoAssist.

Maintains a structured JSON ledger (`ml/data/journal_entries.json`) and renders a
clean, formatted Word document (`GOASSIST_ENGINEERING_JOURNAL.docx`) tracking every
milestone, idea, thought chain, failed experiment, bug fix, and verified result.

Usage:
    .venv\\Scripts\\python.exe -m ml.engineering_journal render
    .venv\\Scripts\\python.exe -m ml.engineering_journal add \\
        --title "..." --phase "..." --tag "..." \\
        --context "..." --thought "..." --failed "name::wrong::fix" \\
        --succeeded "..." --next "..."
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = Path(__file__).resolve().parent / "data" / "journal_entries.json"
DEFAULT_DOCX_PATH = ROOT_DIR / "GOASSIST_ENGINEERING_JOURNAL.docx"


class FailedItem(BaseModel):
    experiment_or_bug: str
    what_went_wrong: str
    lesson_or_fix: str


class JournalEntry(BaseModel):
    entry_id: str
    timestamp_utc: str
    title: str
    milestone_or_phase: str
    status_tag: str
    context_and_trigger: str
    thought_chain: list[str] = Field(default_factory=list)
    failed_experiments_and_bugs: list[FailedItem] = Field(default_factory=list)
    what_succeeded: list[str] = Field(default_factory=list)
    next_decision: str


DEFAULT_ENTRIES: list[JournalEntry] = [
    JournalEntry(
        entry_id="ENTRY-01",
        timestamp_utc="2026-12-18",
        title="Genesis & The Core Bet — Why Generic LLMs Break Godot 4",
        milestone_or_phase="Milestones 1–6 (Core Architecture)",
        status_tag="Architecture",
        context_and_trigger=(
            "Starting GoAssist as a senior AI engineering capstone (Projet Fil Rouge). "
            "Generic coding LLMs consistently fail on Godot 4 for two fundamental reasons: "
            "(1) they mix deprecated Godot 3 syntax with Godot 4 APIs, and (2) they corrupt `.tscn` "
            "scene files whenever they try to edit them as raw text."
        ),
        thought_chain=[
            "Forbid the LLM from ever editing `.tscn` files as raw text — force every scene mutation through typed, undoable atomic tools inside a real Godot 4 EditorPlugin speaking local TCP JSON-RPC (`127.0.0.1:6543`) to a Python MCP server.",
            "Keep the MCP contract engine-agnostic so a future engine connector (e.g., Unreal Engine) can replace Godot without rewriting the AI core.",
            "Put a fast (<50 ms) supervised ML intent/complexity classifier *in front of* the LLM agents to guide routing, RAG retrieval, and Evidently AI drift tracking.",
            "Split AI reasoning across 4 specialized LangGraph agents (Architecte, Constructeur de scène, Codeur GDScript, Réviseur & Débogueur) with a bounded self-correction loop (`max_retries = 2`) backed by static validation.",
            "Build a swappable LLM adapter (`vllm`, `ollama`, `mock`) so local dev and CI run at zero GPU cost while production swaps cleanly to Vast.ai vLLM.",
            "Wrap the whole system in production MLOps: FastAPI + JWT/OAuth2 + Prometheus `/metrics`, React/Vite/Tailwind dark console, MLflow tracking, Grafana dashboard, Evidently AI drift reports, Docker Compose, and GitHub Actions CI.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="pandas 3.1.2 + evidently 0.7.23",
                what_went_wrong="`evidently` crashed on import with `cannot import name 'infer_dtype_from_object'`.",
                lesson_or_fix="Pinned `pandas>=2.2,<3.0` (`2.3.3` installed) in `pyproject.toml`.",
            ),
            FailedItem(
                experiment_or_bug="mcp 2.3.0 import path",
                what_went_wrong="API changed from `FastMCP` to `from mcp.server.mcpserver import MCPServer`.",
                lesson_or_fix="Updated `mcp_server/server.py` to use the official `MCPServer` class.",
            ),
            FailedItem(
                experiment_or_bug="mlflow 3.18.2 file store deprecation",
                what_went_wrong="Local `./mlruns` filesystem store emitted deprecation errors on newer MLflow.",
                lesson_or_fix="Switched default tracking URI to SQLite (`sqlite:///mlflow.db`).",
            ),
            FailedItem(
                experiment_or_bug="Frontend postcss peer conflict & Vite types",
                what_went_wrong="TypeScript/npm build choked on `postcss` version mismatch and missing `import.meta.env` types.",
                lesson_or_fix="Pinned `postcss` to `^8.4.49` and added `frontend/src/vite-env.d.ts`.",
            ),
        ],
        what_succeeded=[
            "Complete 6-layer monorepo built end-to-end with zero placeholder stubs.",
            "Initial test suite: `ruff check .` passed; `pytest` -> 13/13 passed in 47.62s.",
            "RAG baseline (18 seed docs, 78 chunks): Recall@1/3/5 = 100.00%, MRR = 1.0000.",
            "ML Intent Classifier: LogisticRegression winner -> test macro-F1 = 1.0, 5.421 ms CPU inference.",
            "React frontend built cleanly (`tsc && vite build` in 2.65s); Docker Compose config valid.",
        ],
        next_decision="Connect GoAssist to a REAL live Godot 4.7.2 project with a local Qwen model to see what breaks outside mock mode.",
    ),
    JournalEntry(
        entry_id="ENTRY-02",
        timestamp_utc="2026-12-18",
        title="First Contact With Real Godot 4.7.2 — The `\\0` Crash & The \"RandomTexture\" Incident",
        milestone_or_phase="Live Integration Testing",
        status_tag="Live Failure & Fix",
        context_and_trigger=(
            "Installed `addons/goassist_bridge` into a real Godot 4.7.2 project (`C:\\Users\\ycode\\Documents\\go-assist`) "
            "and switched `.env` from `mock` mode to local Ollama (`qwen2.5-coder:14b`) + live bridge."
        ),
        thought_chain=[
            "First test confirmed the live TCP JSON-RPC bridge connected cleanly (`ping` -> `Godot 4.7.2 | Scene: res://main.tscn`, `get_scene_tree` worked).",
            "When asking for a player texture/shape, the un-tuned model failed hilariously — first telling the user to drag `icon.svg` manually, then creating a useless child node literally named `RandomTexture`.",
            "Investigating why exposed TWO real connector/schema blind spots: (1) our bridge could not deserialize `res://` resource paths or instantiate `Shape2D` resources, and (2) `ArchitecturePlan` could only create *new* nodes — it had no `modify_properties` action to edit *existing* nodes.",
            "Upgraded `_deserialize_value()` in `goassist_bridge.gd` (with `ResourceLoader.load()` and `CircleShape2D`/`RectangleShape2D`/`CapsuleShape2D`) and added `PropertyUpdateSpec` + `modify_properties` to `agents/schemas.py` and `agents/graph.py`.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="goassist_bridge.gd line 328 null-byte check",
                what_went_wrong="Godot 4.7.2 refused to load the plugin because `path.contains(\"\\0\")` is an invalid escape sequence in GDScript 4.",
                lesson_or_fix="Replaced with `path.to_utf8_buffer().has(0)` and verified `EXIT:0` via Godot `--check-only`.",
            ),
            FailedItem(
                experiment_or_bug="Asking model to add a texture",
                what_went_wrong="`qwen2.5-coder:14b` created a literal empty node named `RandomTexture` instead of setting `Sprite2D.texture`.",
                lesson_or_fix="Added `modify_properties` to `ArchitecturePlan` and resource deserialization to the bridge.",
            ),
            FailedItem(
                experiment_or_bug="Unscaled ML complexity features",
                what_went_wrong="Casual phrasing like 'add a random texture so I can see him moving' got misclassified as `high` complexity.",
                lesson_or_fix="Wrapped `DomainFeatureExtractor` in `StandardScaler()` and expanded French/casual regex cues.",
            ),
        ],
        what_succeeded=[
            "Live bridge verified end-to-end inside Godot 4.7.2 with undoable editor actions.",
            "`\"give the player OC.png as texture\"` succeeded live in Godot 4.7.2 after adding `modify_properties` + `ResourceLoader.load()`.",
        ],
        next_decision="Keep testing real gameplay prompts (movement scripts) on un-tuned `qwen2.5-coder:14b` to gather concrete baseline failure logs before fine-tuning.",
    ),
    JournalEntry(
        entry_id="ENTRY-03",
        timestamp_utc="2026-12-18",
        title="Smoking-Gun Baseline Evidence — Un-Tuned `qwen2.5-coder:14b` Exhausts Retries",
        milestone_or_phase="Baseline Evidence Log",
        status_tag="Empirical Baseline",
        context_and_trigger=(
            "Ran real Godot 4.7.2 movement prompts through `qwen2.5-coder:14b` before any fine-tuning "
            "to measure how badly an un-tuned 14B code model actually fails in practice."
        ),
        thought_chain=[
            "Observed 4 logged live runs: 2 structural mistakes (`PlayerSprite` with no texture; literal `RandomTexture` node), 1 saved by Agent 4 retry (101.7s), and 1 total retry exhaustion (159.1s).",
            "In the exhausted run (`2026-12-18T17:17:13Z`), even after Agent 4 explicitly reported Godot 4 errors across 2 retries, `qwen2.5-coder:14b` STILL kept repeating Godot 3 `CharacterBody2D` hallucinations on all 3 attempts.",
            "This proved two capstone theses simultaneously: (1) static validation + bounded self-correction successfully *protected* the project from broken code (`UNCERTAIN`, `confidence: 0.3`), and (2) prompting alone cannot erase deep Godot 3 pretraining habits — we need real Godot 4 training data.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="Un-tuned qwen2.5-coder:14b on CharacterBody2D",
                what_went_wrong="Repeated `Member \"velocity\" redefined` and `Too many arguments for \"move_and_slide()\" call` on all 3 attempts (159.1s, `UNCERTAIN`).",
                lesson_or_fix="Logged exact Godot 4.7.2 CLI errors in PROGRESS.md as hard before-training evidence justifying QLoRA + Compiler-DPO.",
            ),
        ],
        what_succeeded=[
            "Agent 4 (Réviseur) caught every Godot 3 regression using real Godot 4.7.2 CLI errors and refused to corrupt `scripts/player.gd`.",
            "Gave us an honest, concrete real-world motivation for investing heavily in data engineering rather than chasing prompt tweaks.",
        ],
        next_decision="Stop tweaking boilerplate and pivot fully to the #1 lever: **building genuinely great Godot 4 training data**.",
    ),
    JournalEntry(
        entry_id="ENTRY-04",
        timestamp_utc="2026-12-21",
        title="First-Principles Data Pivot — Rejecting Synthetic Templates & Game Decompilation",
        milestone_or_phase="Data Strategy Rethink",
        status_tag="Strategic Pivot",
        context_and_trigger=(
            "Reviewing the initial 300-row `prepare_lora_dataset.py` synthetic `prompt -> code` dataset revealed it felt "
            "small, wacky, and unstable. Meanwhile, we confirmed laptop hardware (`RTX 2000 Ada 8 GB VRAM`, `32 GB RAM`) "
            "and a `$25` Vast.ai budget."
        ),
        thought_chain=[
            "Realized a core truth about fine-tuning: you cannot beat big labs at general coding logic with a solo budget, so teach the model two focused things instead — (1) the real **Godot 4 coding language**, and (2) **meta-awareness of engine nodes, properties, and signals**.",
            "Considered downloading/decompiling commercial games to gather real GDScript, but rejected it on EULA, copyright, and capstone jury provenance grounds. Permissively licensed open-source Godot 4 repos (`MIT`, `Apache-2.0`, `BSD`, `CC0`, `ISC`, `Unlicense`, `Zlib`) give massive legal volume.",
            "To teach engine meta-awareness directly from the source of truth, dumped `extension_api.json` (1,036 classes) and 1,036 official XML docs straight out of `Godot_v4.7.2-stable_win64.exe`.",
            "Built `ml/property_retriever.py` indexing 4,665 exact Godot 4.7.2 symbols (4,162 properties + 503 signals across 649 classes) with casual EN/FR gameplay synonyms.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="Small synthetic `prompt -> code` SFT format (300 rows)",
                what_went_wrong="Low diversity makes the model memorize prompt templates instead of genuinely learning Godot 4 APIs.",
                lesson_or_fix="Abandoned naive template SFT in favor of a large, strictly cleaned open-source corpus + staged targeted exercises.",
            ),
            FailedItem(
                experiment_or_bug="Decompiling commercial games idea",
                what_went_wrong="Legal/EULA risk and un-defensible provenance for an academic capstone.",
                lesson_or_fix="Adopted a strict SPDX permissive license whitelist with full `provenance_manifest.json` tracking.",
            ),
        ],
        what_succeeded=[
            "Dumped exact Godot 4.7.2 API (`1,036` classes, `1,036` XML docs) locally from the real engine binary.",
            "`GodotPropertyRetriever` (4,665 exact symbols) scored **Recall@1 = 80%, Recall@3 = 95%, Recall@5 = 100%, MRR = 0.8875** on 20 casual human phrases (e.g., 'make it bouncy' -> `PhysicsMaterial.bounce`).",
            "Confirmed local RTX 2000 Ada (8 GB VRAM, bf16 capable) can run fast `1.5B` ablations free before spending Vast.ai credits on `7B`.",
        ],
        next_decision="Scale up legal open-source Godot 4 repo harvesting in batches, auditing garbage between every batch and tightening the cleaning script.",
    ),
    JournalEntry(
        entry_id="ENTRY-05",
        timestamp_utc="2026-12-21 to 2026-12-22",
        title="Industrial 1,200-Repo Harvest & Iterative Garbage Hunting",
        milestone_or_phase="Corpus Batches 1–3",
        status_tag="Scale & Data Hygiene",
        context_and_trigger=(
            "Scaled iteratively from 5 repos -> 44 -> 300 -> 700 -> 1,200 permissively licensed GitHub repos, "
            "auditing what junk crept in after every batch instead of blindly trusting repo counts."
        ),
        thought_chain=[
            "Used GitHub API star-sharded discovery + 8-worker blobless sparse checkout downloading ONLY `*.gd` and `project.godot` — keeping 1,203 repos at just **1,177.1 MB** total disk usage.",
            "Batch 1 (300 repos) audit exposed boilerplate templates, `pass`-only stubs, minified files, and tutorial clones -> built `ml/data_cleaning.py` with editor boilerplate filters and pure-NumPy MinHash LSH near-deduplication (5-token shingles, >= 0.80 similarity).",
            "Batch 2 (700 repos) audit exposed sneaky garbage: huge unit-test suites (`BlastTest`, `GdUnitTestSuite`, `GutTest`) and generated API DTO wrappers (`TwitchData`, `DataRequestHandler`, pure `from_json`/`to_dict`) -> added `is_test_or_harness_file`, `is_generated_dto_or_schema`, and `max_files_per_repo=150`.",
            "Batch 3 (1,200 repos) deep audit caught one last subtle test base (`GSGameCheckSuite`) -> patched into both `data_cleaning.py` and `build_curriculum.py`, leaving **20,992** clean unique Godot 4 files across 795 repos.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="`foxssake/netfox` directory named `nohub.gd`",
                what_went_wrong="`collect_godot4_corpus.py` crashed with `PermissionError` trying to read a directory ending in `.gd` as a file.",
                lesson_or_fix="Added `if not gd_file.is_file(): continue` guard in the harvester.",
            ),
            FailedItem(
                experiment_or_bug="Hidden junk in 300- and 700-repo scans",
                what_went_wrong="Out of 72,385 scanned `.gd` files, over 70% were non-Godot-4 (`19,084`), unit tests (`8,907`), over-cap mega-repos (`6,263`), stubs (`6,153`), >500-line files (`3,001`), exact dups (`2,360`), noise (`2,014`), static fails (`1,456`), DTOs (`1,246`), or near-dups (`819`).",
                lesson_or_fix="Every scan led to a concrete deterministic filter — turning raw volume into high-signal Gold-tier code (`73.1%` Gold).",
            ),
        ],
        what_succeeded=[
            "1,200 repos discovered, 1,148/1,149 cloned (0 failures in Batch 3), 1,177.1 MB total footprint.",
            "72,385 `.gd` files cleaned down to **21,056 accepted files** (**20,992** after `GSGameCheckSuite` removal; **15,397 Gold-tier / 73.1%**).",
            "Top 18 `extends` classes verified to be 100% genuine Godot 4 native classes.",
        ],
        next_decision="Treat this clean 20,992-file corpus as a *source mine* for targeted exercises rather than wasting GPU compute on 100% raw next-token CPT.",
    ),
    JournalEntry(
        entry_id="ENTRY-06",
        timestamp_utc="2026-12-22",
        title="From Raw CPT to Multi-Exercise Staged Curriculum (`v1`)",
        milestone_or_phase="Curriculum v1 (Frozen Baseline)",
        status_tag="Curriculum Design",
        context_and_trigger=(
            "Aligned on the core training insight: Qwen2.5-Coder already knows general syntax (`for`, `if`, `var`). "
            "Raw next-token CPT wastes ~70–80% of gradients on easy boilerplate tokens and risks harming `-Instruct` formatting."
        ),
        thought_chain=[
            "Locked a strict **repo-first split** (`716` train repos / `79` val repos, `repo_overlap_count = 0`) BEFORE generating any exercise so validation stays 100% leak-free.",
            "Designed a 3-stage, 5-exercise curriculum: **Stage 1** Ex 1 Targeted Smart FIM (middle-only loss masking), **Stage 2** SFT (Ex 2 Repair + Ex 3 balanced 50/50 Review for Agent 4 + Ex 4 catalog-grounded MCP Tool-Use for Agent 1, assistant-only loss masking), and **Stage 3** Ex 5 Compiler-in-the-Loop DPO.",
            "Upgraded `ml/train_qlora_vast.py` with `--mode cpt|fim|sft|dpo`, `--preset local-1.5b|vast-7b`, `--packing`, `--fim-middle-only-loss`, and `--init-adapter` so stages stack cleanly.",
            "Added `ml/generate_dpo_pairs.py` to sample completions and pair real `Godot_v4.7.2 --check-only` passes (`chosen`) against real compile failures (`rejected`).",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="Early Ex 1 Smart FIM masking header lines",
                what_went_wrong="First pass occasionally masked top-of-file `extends` / `@warning_ignore` lines instead of body API logic.",
                lesson_or_fix="Added `_HEADER_LINE_RE` guard so Smart FIM only masks body spans.",
            ),
            FailedItem(
                experiment_or_bug="Early Ex 4 weight & French gaps",
                what_went_wrong="Ex 4 was only 2.8% of SFT and missed French verbs like `zoomer`/`caméra`/`retourne`.",
                lesson_or_fix="Expanded Ex 4 to 638 train / 87 val (12.4% of SFT) and added French synonyms to `property_retriever.py`.",
            ),
        ],
        what_succeeded=[
            "Built frozen `v1` baseline in `ml/data/curriculum/`: Ex 1 `38,775` train (~45.5M tok), Ex 2 `2,500`, Ex 3 `2,000` (1000/1000), Ex 4 `638`, Ex 5 bootstrap `2,500`.",
            "Verified zero repo overlap (`repo_overlap_count = 0`), `ruff` clean, 13/13 curriculum & corpus tests passing.",
        ],
        next_decision="Before running GPU training, inspect raw `v1` samples honestly and design an enhanced `v2` for a controlled `v1` vs `v2` ablation.",
    ),
    JournalEntry(
        entry_id="ENTRY-07",
        timestamp_utc="2026-12-22",
        title="Auditing Raw `v1` & Solving \"Veteran Godot AI Without a Human GDScript Expert\"",
        milestone_or_phase="Data Audit & Ablation Design",
        status_tag="Audit & Breakthrough",
        context_and_trigger=(
            "Reading raw JSONL rows from `v1` exposed real hidden bugs, AND sparked two key questions: "
            "(1) how to stop an LLM from writing brute-force Python-in-Godot instead of veteran Godot tricks, and "
            "(2) is this achievable when the developer just started learning GDScript?"
        ),
        thought_chain=[
            "Realized a human GDScript professor is NOT required if we replace manual code grading with **4 objective automatic supervisors**: (1) real `Godot_v4.7.2` compiler + ClassDB, (2) official Godot 4 Best-Practices rules + veteran open-source repos/scenes, (3) 60-FPS headless Godot playtesting, and (4) keeping `v1` frozen so `v1` vs `v2` is scored honestly on one locked scoreboard.",
            "Decided to divide the remaining work into **5 motivating, testable milestones** so we hit real verifiable checkpoints before spending any Vast.ai GPU credits.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="v1 Ex 4 boolean/value label bug",
                what_went_wrong="Crossing valueless phrases with `[True, False]` created **71 contradictory request labels** (e.g., `'flip NPC/Sprite2D horizontally'` labeled `flip_h: false`).",
                lesson_or_fix="Rewrote Ex 4 in `v2` with explicit semantic pairings and a hard assertion forbidding duplicate contradictory prompts.",
            ),
            FailedItem(
                experiment_or_bug="v1 Ex 1 orphan FIM cuts & Ex 2 bloat",
                what_went_wrong="Random 1–7 line windows caused **17 orphaned `elif`/`else:` suffixes** in the first 4k rows; Ex 2 median file length was **81 lines** (high copy-paste waste).",
                lesson_or_fix="Replaced random slicing with structural whole-function/block masking and focused Ex 2 on 12–115 line scripts + veteran refactors.",
            ),
            FailedItem(
                experiment_or_bug="v1 Ex 4 toy SceneTrees & Ex 3 blind spots",
                what_went_wrong="Average SceneTree was only **1.89 nodes**, and Ex 3 never taught Agent 4 to flag brute-force architectural smells.",
                lesson_or_fix="Added real `.tscn` parsing (14.28 avg nodes) and 440 architectural smell review rows in `v2`.",
            ),
        ],
        what_succeeded=[
            "Caught 5 concrete dataset weaknesses *before* wasting a single GPU hour training on flawed `v1` labels.",
            "Defined a crystal-clear, jargon-free 5-milestone ablation roadmap from Scoreboard -> Local `1.5B` Bake-off -> `$25` Vast.ai `7B` final run.",
        ],
        next_decision="Execute **Data Milestone 1**: build the 3-Pillar Uncheatable Scoreboard, Veteran Scorer, Headless Sim, `.tscn` Parser, Veteran RAG Cookbook, and `Curriculum v2` — then stop for inspection.",
    ),
    JournalEntry(
        entry_id="ENTRY-08",
        timestamp_utc="2026-12-22",
        title="Data Milestone 1 Completed — 3-Pillar Scoreboard, Headless Sim & `Curriculum v2`",
        milestone_or_phase="Data Milestone 1",
        status_tag="Milestone Completed",
        context_and_trigger=(
            "Built and verified all automated judges and the enhanced Veteran `Curriculum v2` (`ml/data/curriculum_v2/`), "
            "keeping `v1` (`ml/data/curriculum/`) 100% frozen for side-by-side ablation."
        ),
        thought_chain=[
            "Added 8 extended Godot 3->4 checks (`deg2rad`, `rad2deg`, `rand_range`, `.linear_interpolate`, `File.new`, `Tween.new`, `str2var`, static `JSON.parse`) to `static_validator.py`.",
            "Built `ml/veteran_scorer.py` encoding official Godot 4 Best Practices — ranked all 20,992 corpus scripts into **10,533 Veteran**, **7,312 Solid**, and **3,147 Brute/Basic**.",
            "Built `ml/headless_sim.py` (60-FPS invisible Godot 4.7.2 playtester), `ml/tscn_parser.py` (read-only `format=3+` `.tscn` -> JSON SceneTree + atomic MCP specs), `Godot_4_Veteran_Architecture_Cookbook.md` (RAG), and `ml/compare_curricula.py`.",
            "Expanded `ml/benchmark_godot4.py` into a **3-Pillar Uncheatable Scoreboard**: 25 GDScript tasks (compile + headless runtime + veteran score) + 10 multi-node Architect tasks + 20 casual Property phrases.",
        ],
        failed_experiments_and_bugs=[
            FailedItem(
                experiment_or_bug="Godot 4.7.2 exit code `0` on runtime errors",
                what_went_wrong="`--headless --quit-after` returns `returncode == 0` even when `SCRIPT ERROR:` crashes every frame, AND variable-rate headless timing skipped `_physics_process` ticks.",
                lesson_or_fix="Added `--fixed-fps 60 --log-file`, deduplicated `SCRIPT ERROR:` / `ERROR:` log parsing, and moved `GOASSIST_SIM_SUMMARY` to `_exit_tree()`.",
            ),
            FailedItem(
                experiment_or_bug="Slow `Path.rglob('*.tscn')` & slow per-line regex loop",
                what_went_wrong="`rglob` walked `.git/` internals across 1,203 repos (>30s), and `veteran_scorer.py` ran 8 regexes per line across 20,992 files (52.5s).",
                lesson_or_fix="Switched to `.git`-pruned `os.walk` and whole-file regex prechecks before scanning lines.",
            ),
            FailedItem(
                experiment_or_bug="Old test expectation & auto-stubbed node in sim test",
                what_went_wrong="`tests/test_rag.py` expected exactly 18 docs (now 19 with Cookbook), and the sim error test used `$DoesNotExist` which our smart stubber helpfully created.",
                lesson_or_fix="Updated doc test to `>= 19` and tested a true runtime bug (`dyn.nonexistent_godot_method_xyz()`) that passes `--check-only` yet crashes at runtime.",
            ),
        ],
        what_succeeded=[
            "`v1` -> `v2` Audit wins: repo overlap `0 -> 0`; orphan FIM cuts `17 -> 0`; Ex 2 median lines `81.0 -> 53.0`; veteran refactors `0 -> 505`; Ex 3 arch-smell reviews `0 -> 440`; Ex 4 contradictory labels `71 -> 0`; Ex 4 avg SceneTree nodes `1.89 -> 14.28` (202 real `.tscn` scenes); Ex 5 veteran DPO pairs `0 -> 505`.",
            "RAG rebuilt with Veteran Cookbook: **19 docs, 87 chunks, Recall@1/3/5 = 100.00%, MRR = 1.0000**.",
            "Full verification: `ruff check .` -> `All checks passed!`; `pytest -v` -> **33 passed, 1 warning in 52.89s**.",
            "Property benchmark report saved (`benchmark_milestone1_check.json`): Recall@1 = 80.00%, Recall@3 = 95.00%, Recall@5 = 100.00%, MRR = 0.8875.",
        ],
        next_decision="User inspects Milestone 1 outputs (and this living Word journal), then launch **Data Milestone 2**: install CUDA PyTorch in `.venv`, run untrained `Qwen2.5-Coder-1.5B` baseline on the 3-Pillar Scoreboard, and run a 10-step GPU smoke test.",
    ),
]


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_paragraph_bottom_border(paragraph, hex_color: str = "2B579A", sz: str = "12") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), hex_color)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _set_left_accent_callout(paragraph, border_color: str = "2B579A", fill_color: str = "F0F4FA") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), border_color)
    p_bdr.append(left)
    p_pr.append(p_bdr)
    p_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_color}"/>'))


def _style_table_borders(table, border_color: str = "D0D7DE") -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def load_entries(ledger_path: Path = DEFAULT_LEDGER_PATH) -> list[JournalEntry]:
    if not ledger_path.is_file():
        save_entries(DEFAULT_ENTRIES, ledger_path)
        return list(DEFAULT_ENTRIES)
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    return [JournalEntry.model_validate(item) for item in raw]


def save_entries(entries: list[JournalEntry], ledger_path: Path = DEFAULT_LEDGER_PATH) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps([e.model_dump() for e in entries], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def render_journal_docx(
    entries: list[JournalEntry],
    docx_path: Path = DEFAULT_DOCX_PATH,
) -> Path:
    doc = Document()

    # Base page margins & typography
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

    # --- Cover / Header Banner ---
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(6)
    title_p.paragraph_format.space_after = Pt(4)
    title_run = title_p.add_run("GoAssist — Engineering Progression Journal")
    title_run.font.name = "Calibri"
    title_run.font.size = Pt(24)
    title_run.font.bold = True
    title_run.font.color.rgb = RGBColor(0x16, 0x3B, 0x6D)
    _set_paragraph_bottom_border(title_p, "2B579A", "18")

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(10)
    sub_run = sub_p.add_run(
        "Living Research & Decision Log  •  Godot 4 Multi-Agent AI Assistant (Projet Fil Rouge)\n"
        f"Last Rendered: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}  •  Total Entries: {len(entries)}"
    )
    sub_run.font.size = Pt(10)
    sub_run.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

    # --- Executive Summary & Milestone Status Table ---
    h_sum = doc.add_heading("Current Milestone Roadmap", level=2)
    h_sum.runs[0].font.color.rgb = RGBColor(0x16, 0x3B, 0x6D)

    ms_rows = [
        ("Core Milestones 1–6", "DONE", "MCP Bridge, 4-Agent LangGraph, RAG, ML Classifier, FastAPI/React, Docker/CI"),
        ("Live Godot 4.7.2 Baseline", "DONE", "Real plugin tested; un-tuned qwen2.5-coder:14b failure evidence logged"),
        ("Data Milestone 1", "DONE", "3-Pillar Scoreboard, Veteran Scorer, Headless Sim, .tscn Parser, Curriculum v2 (33/33 pytest)"),
        ("Data Milestone 2", "NEXT", "Install CUDA PyTorch, run base 1.5B scoreboard (v0), 10-step GPU smoke test"),
        ("Data Milestone 3", "PENDING", "Controlled laptop 1.5B ablation (v1 vs v2 vs surprise-filtered v2.5) in MLflow"),
        ("Data Milestone 4", "PENDING", "Self-play Compiler & Veteran Preference DPO (v3) + live PropertyRetriever wiring"),
        ("Data Milestone 5", "PENDING", "Final Vast.ai Qwen2.5-Coder-7B-Instruct run (< $10 of $25 budget) & defense report"),
    ]
    ms_table = doc.add_table(rows=1, cols=3)
    ms_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _style_table_borders(ms_table)
    hdr_cells = ms_table.rows[0].cells
    for col_idx, label in enumerate(("Milestone", "Status", "Scope / Outcome")):
        hdr_cells[col_idx].text = label
        _set_cell_bg(hdr_cells[col_idx], "163B6D")
        r = hdr_cells[col_idx].paragraphs[0].runs[0]
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        r.font.size = Pt(9.5)
    for name, status, desc in ms_rows:
        row_cells = ms_table.add_row().cells
        row_cells[0].text = name
        row_cells[1].text = status
        row_cells[2].text = desc
        row_cells[0].paragraphs[0].runs[0].font.bold = True
        st_run = row_cells[1].paragraphs[0].runs[0]
        st_run.font.bold = True
        st_run.font.color.rgb = (
            RGBColor(0x16, 0x65, 0x34)
            if status == "DONE"
            else RGBColor(0x1D, 0x4E, 0xD8)
            if status == "NEXT"
            else RGBColor(0x6B, 0x72, 0x80)
        )
        for c in row_cells:
            c.paragraphs[0].runs[0].font.size = Pt(9)

    doc.add_paragraph()

    # --- Chronological Index Table ---
    h_idx = doc.add_heading("Chronological Entry Index", level=2)
    h_idx.runs[0].font.color.rgb = RGBColor(0x16, 0x3B, 0x6D)

    idx_table = doc.add_table(rows=1, cols=4)
    idx_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _style_table_borders(idx_table)
    for col_idx, label in enumerate(("ID", "Date", "Tag", "Title")):
        cell = idx_table.rows[0].cells[col_idx]
        cell.text = label
        _set_cell_bg(cell, "2B579A")
        r = cell.paragraphs[0].runs[0]
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        r.font.size = Pt(9)
    for entry in entries:
        cells = idx_table.add_row().cells
        cells[0].text = entry.entry_id
        cells[1].text = entry.timestamp_utc
        cells[2].text = entry.status_tag
        cells[3].text = entry.title
        cells[0].paragraphs[0].runs[0].font.bold = True
        for c in cells:
            c.paragraphs[0].runs[0].font.size = Pt(8.8)

    # --- Detailed Journal Entries ---
    for entry in entries:
        doc.add_page_break() if entry.entry_id == "ENTRY-01" else doc.add_paragraph()

        heading = doc.add_paragraph()
        heading.paragraph_format.space_before = Pt(12)
        heading.paragraph_format.space_after = Pt(2)
        h_run = heading.add_run(f"[{entry.entry_id}] {entry.title}")
        h_run.font.size = Pt(15)
        h_run.font.bold = True
        h_run.font.color.rgb = RGBColor(0x16, 0x3B, 0x6D)
        _set_paragraph_bottom_border(heading, "2B579A", "10")

        meta = doc.add_paragraph()
        meta.paragraph_format.space_after = Pt(6)
        m_run = meta.add_run(f"{entry.timestamp_utc}   |   {entry.milestone_or_phase}   |   Tag: {entry.status_tag}")
        m_run.font.size = Pt(9)
        m_run.font.italic = True
        m_run.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

        # Context
        ctx_h = doc.add_paragraph()
        ctx_h.paragraph_format.space_after = Pt(2)
        ctx_r = ctx_h.add_run("Context & Trigger")
        ctx_r.font.bold = True
        ctx_r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
        ctx_p = doc.add_paragraph(entry.context_and_trigger)
        ctx_p.paragraph_format.space_after = Pt(6)

        # Thought chain
        if entry.thought_chain:
            th_h = doc.add_paragraph()
            th_h.paragraph_format.space_after = Pt(2)
            th_h.add_run("How Our Thoughts Chained").font.bold = True
            for step_idx, thought in enumerate(entry.thought_chain, start=1):
                tp = doc.add_paragraph()
                tp.paragraph_format.left_indent = Inches(0.25)
                tp.paragraph_format.space_after = Pt(2)
                num_run = tp.add_run(f"{step_idx}. ")
                num_run.font.bold = True
                num_run.font.color.rgb = RGBColor(0x2B, 0x57, 0x9A)
                tp.add_run(thought)

        # Failed Experiments & Bugs table
        if entry.failed_experiments_and_bugs:
            fl_h = doc.add_paragraph()
            fl_h.paragraph_format.space_before = Pt(4)
            fl_h.paragraph_format.space_after = Pt(3)
            fl_r = fl_h.add_run("Experiments That Failed & Bugs Caught")
            fl_r.font.bold = True
            fl_r.font.color.rgb = RGBColor(0x99, 0x1B, 0x1B)

            ft = doc.add_table(rows=1, cols=3)
            ft.alignment = WD_TABLE_ALIGNMENT.CENTER
            _style_table_borders(ft, "E5C4C4")
            for ci, lbl in enumerate(("Experiment / Bug", "What Went Wrong", "Lesson / Fix")):
                fc = ft.rows[0].cells[ci]
                fc.text = lbl
                _set_cell_bg(fc, "7F1D1D")
                fr = fc.paragraphs[0].runs[0]
                fr.font.bold = True
                fr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                fr.font.size = Pt(8.8)
            for item in entry.failed_experiments_and_bugs:
                rc = ft.add_row().cells
                rc[0].text = item.experiment_or_bug
                rc[1].text = item.what_went_wrong
                rc[2].text = item.lesson_or_fix
                rc[0].paragraphs[0].runs[0].font.bold = True
                for c in rc:
                    _set_cell_bg(c, "FEF2F2")
                    c.paragraphs[0].runs[0].font.size = Pt(8.8)

        # What Succeeded
        if entry.what_succeeded:
            ok_h = doc.add_paragraph()
            ok_h.paragraph_format.space_before = Pt(6)
            ok_h.paragraph_format.space_after = Pt(2)
            ok_r = ok_h.add_run("What Succeeded (Verified Evidence)")
            ok_r.font.bold = True
            ok_r.font.color.rgb = RGBColor(0x16, 0x65, 0x34)
            for win in entry.what_succeeded:
                wp = doc.add_paragraph(style="List Bullet")
                wp.paragraph_format.space_after = Pt(2)
                wp.add_run(win).font.size = Pt(9.8)

        # Next Decision Callout
        nx = doc.add_paragraph()
        nx.paragraph_format.space_before = Pt(6)
        nx.paragraph_format.space_after = Pt(6)
        nx.paragraph_format.left_indent = Inches(0.15)
        _set_left_accent_callout(nx, "2B579A", "F0F4FA")
        nr_lbl = nx.add_run("Chained Next Decision: ")
        nr_lbl.font.bold = True
        nr_lbl.font.color.rgb = RGBColor(0x16, 0x3B, 0x6D)
        nx.add_run(entry.next_decision).font.size = Pt(9.8)

    # Footer
    footer_p = doc.sections[0].footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    f_run = footer_p.add_run("GoAssist Engineering Journal  •  Generated & Updated via ml/engineering_journal.py")
    f_run.font.size = Pt(8)
    f_run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(str(docx_path))
        return docx_path
    except PermissionError:
        fallback = docx_path.with_name(f"{docx_path.stem}_updated{docx_path.suffix}")
        doc.save(str(fallback))
        print(f"Notice: {docx_path.name} is open/locked in Word; saved updated copy to {fallback}")
        return fallback


def append_entry(
    title: str,
    phase: str,
    tag: str,
    context: str,
    thoughts: list[str],
    failed_items: list[FailedItem],
    succeeded: list[str],
    next_decision: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    docx_path: Path = DEFAULT_DOCX_PATH,
) -> tuple[JournalEntry, Path]:
    entries = load_entries(ledger_path)
    next_num = len(entries) + 1
    new_entry = JournalEntry(
        entry_id=f"ENTRY-{next_num:02d}",
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%d"),
        title=title,
        milestone_or_phase=phase,
        status_tag=tag,
        context_and_trigger=context,
        thought_chain=thoughts,
        failed_experiments_and_bugs=failed_items,
        what_succeeded=succeeded,
        next_decision=next_decision,
    )
    entries.append(new_entry)
    save_entries(entries, ledger_path)
    out_path = render_journal_docx(entries, docx_path)
    return new_entry, out_path


def _parse_failed_arg(raw: str) -> FailedItem:
    parts = [p.strip() for p in raw.split("::", 2)]
    if len(parts) == 3:
        return FailedItem(experiment_or_bug=parts[0], what_went_wrong=parts[1], lesson_or_fix=parts[2])
    return FailedItem(experiment_or_bug=raw.strip(), what_went_wrong="See notes.", lesson_or_fix="See notes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="GoAssist Living Microsoft Word Engineering Journal.")
    sub = parser.add_subparsers(dest="command")

    p_render = sub.add_parser("render", help="Render GOASSIST_ENGINEERING_JOURNAL.docx from ledger.")
    p_render.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_render.add_argument("--out", default=str(DEFAULT_DOCX_PATH))

    p_add = sub.add_parser("add", help="Append a new chronological entry and re-render .docx.")
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--phase", required=True)
    p_add.add_argument("--tag", default="Experiment")
    p_add.add_argument("--context", required=True)
    p_add.add_argument("--thought", action="append", default=[])
    p_add.add_argument("--failed", action="append", default=[], help='Format: "Name::What went wrong::Fix"')
    p_add.add_argument("--succeeded", action="append", default=[])
    p_add.add_argument("--next", required=True)
    p_add.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_add.add_argument("--out", default=str(DEFAULT_DOCX_PATH))

    args = parser.parse_args()
    if args.command == "add":
        entry, saved = append_entry(
            title=args.title,
            phase=args.phase,
            tag=args.tag,
            context=args.context,
            thoughts=list(args.thought),
            failed_items=[_parse_failed_arg(x) for x in args.failed],
            succeeded=list(args.succeeded),
            next_decision=args.next,
            ledger_path=Path(args.ledger),
            docx_path=Path(args.out),
        )
        print(f"Appended {entry.entry_id} and rendered {saved}")
    else:
        ledger = Path(getattr(args, "ledger", str(DEFAULT_LEDGER_PATH)))
        out = Path(getattr(args, "out", str(DEFAULT_DOCX_PATH)))
        entries = load_entries(ledger)
        saved = render_journal_docx(entries, out)
        print(f"Rendered {len(entries)} journal entries to {saved}")


if __name__ == "__main__":
    main()
