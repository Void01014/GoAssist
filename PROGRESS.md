# GoAssist — Implementation Progress

Last Updated: 2026-12-18

## Milestone Status

- [x] **Milestone 1:** Project Bootstrap, Godot 4 EditorPlugin (`addons/goassist_bridge/`), Python MCP Server, Mock Godot Bridge, and GDScript 4 Static Validator
- [x] **Milestone 2:** 4-Agent LangGraph Orchestrator, Swappable LLM Client, Guardrails, and Short-Term Session Memory
- [x] **Milestone 3:** Godot 4 RAG Engine (18 seed docs, ChromaDB, Prefect ETL, Recall@k/MRR Evaluation)
- [x] **Milestone 4:** Supervised ML Classifier (1,500 EN/FR dataset, 4-model comparison, MLflow, <50ms inference) + Vast.ai QLoRA Kit
- [x] **Milestone 5:** FastAPI Backend (JWT/OAuth2, Prometheus `/metrics`) & React Supervision Dashboard
- [x] **Milestone 6:** Docker Compose, Prometheus/Grafana Provisioning, Evidently AI Drift Reporting, CI/CD, and README

## Complete Verification Results
- **Linter:** `.venv\Scripts\ruff.exe check .` -> `All checks passed!`
- **Full Test Suite:** `.venv\Scripts\pytest.exe -v` -> `13 passed in 47.62s` across:
  - `tests/test_mcp_and_bridge.py` (4 passed)
  - `tests/test_agents_graph.py` (4 passed, including forced reviewer self-correction loop & guardrails)
  - `tests/test_rag.py` (1 passed — Prefect ETL 18 docs / 78 chunks + 20-query eval)
  - `tests/test_ml_classifier.py` (3 passed — 1,500 EN/FR prompts, 4-model MLflow run, <50ms CPU inference, QLoRA JSONL prep)
  - `tests/test_api.py` (1 passed — JWT auth, 401 guard, `/api/v1/assist`, `/api/v1/sessions/{id}`, `/api/v1/godot/status`, `/api/v1/ml/info`, `/metrics`, scrubbed telemetry)
- **RAG Benchmark (`rag/evaluate_rag.py`):** 20 queries over 78 ChromaDB chunks -> `Recall@1 = 100.00%`, `Recall@3 = 100.00%`, `Recall@5 = 100.00%`, `MRR = 1.0000`.
- **ML Classifier (`ml/train_classifier.py`):** Winner `LogisticRegression` -> `val_macro_f1 = 1.0`, `test_macro_f1 = 1.0`, `test_accuracy = 1.0`, `cpu_inference_latency_ms = 5.421 ms` (logged to `mlflow.db`).
- **Frontend Build:** `cd frontend && npm run build` (`tsc && vite build`) -> built `dist/` in 2.65s with 0 TypeScript/Vite errors.
- **Evidently AI Drift (`monitoring/drift_report.py --generate-sample-logs`):** Generated `monitoring/reports/drift_report.html` and `monitoring/reports/drift_summary.json` (1,050 reference vs 180 live rows, 14 monitored columns).
- **Docker Compose:** `docker compose config -q` -> valid (exit code 0).

## Known Limitations / Operational Notes
- Godot Engine binary (`GODOT_BIN`) is not installed in the local Windows environment, so `check_script_static` relies on the deterministic GDScript 4 static linter until `GODOT_BIN` is configured; scene mutations were verified over live localhost TCP JSON-RPC against `MockGodotBridgeServer`.
- RAG uses the deterministic 384-dim Godot identifier embedding function offline by default; install `.[embeddings]` and set `EMBEDDING_BACKEND=sentence-transformers` for `all-MiniLM-L6-v2` embeddings.
- QLoRA training (`ml/train_qlora_vast.py`) and `vllm serve` (`infra/vast_vllm_start.sh`) require an external Linux/CUDA GPU host (Vast.ai) and were not executed on this CPU-only Windows machine.

## Resume / Run Commands
- **Start Backend:** `.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000`
- **Start Frontend:** `cd frontend; npm run dev`
- **Run Full Stack:** `docker compose up --build -d`

## Real-World Baseline Evidence — Un-tuned `qwen2.5-coder:14b` (2026-12-18)

Observed live against **Godot 4.7.2** (`C:\Users\ycode\Documents\go-assist\main.tscn`) using `LLM_BACKEND=ollama` and `LLM_MODEL=qwen2.5-coder:14b` before QLoRA fine-tuning:

| Timestamp (UTC) | ML Intent (Conf. / Complexity) | Retries | Verdict | Latency | Observed Failure / Behavior |
|---|---|---:|---|---:|---|
| `2026-12-18T16:35:06Z` | `scene_node_creation` (0.742 / `high`) | 0 | `APPROVED` | 45.3s | Created empty `PlayerSprite` (`Sprite2D`) with no `texture` assigned; casual phrasing caused length-biased `high` complexity prediction. |
| `2026-12-18T16:42:20Z` | `scene_node_creation` (0.937 / `low`) | 0 | `APPROVED` | 49.1s | Created a literal placeholder node named `RandomTexture` instead of setting `Sprite2D.texture`. |
| `2026-12-18T17:09:40Z` | `physics_movement_script` (0.640 / `medium`) | 1 | `APPROVED` | 101.7s | Attempt 1 failed review; Agent 4 (Réviseur) triggered retry and Attempt 2 produced valid Godot 4 `scripts/player.gd`. |
| `2026-12-18T17:17:13Z` | `physics_movement_script` (0.944 / `low`) | 2 | `UNCERTAIN` | 159.1s | Exhausted `max_retries=2` repeating Godot 3→4 hallucinations on all 3 attempts. Agent 4 refused to approve broken code (`confidence: 0.3`). |

### Exact Static & Godot 4.7.2 CLI Errors (`2026-12-18T17:17:13Z`)
- **`GD3_MOVE_AND_SLIDE` (line 13):** `Godot 4 'move_and_slide()' takes zero arguments (velocity is a node property).`
- **`GODOT_CLI_ERROR`:** `SCRIPT ERROR: Parse Error: Member "velocity" redefined (original in native class 'CharacterBody2D')`
- **`GODOT_CLI_ERROR`:** `SCRIPT ERROR: Parse Error: Too many arguments for "move_and_slide()" call. Expected at most 0 but received 1.`
- **`GODOT_CLI_ERROR`:** `ERROR: Failed to load script "C:/Users/ycode/AppData/Local/Temp/goassist_check_pivsmzwb/check_target.gd" with error "Parse error".`

### Key Capstone Takeaway
These live runs directly validate two core GoAssist design choices:
1. **Static Validation + Bounded Self-Correction (`max_retries=2`):** Caught real Godot 3→4 API regressions (`var velocity`, `move_and_slide(velocity)`) and prevented corrupting `scripts/player.gd` with broken code.
2. **Justification for QLoRA Fine-Tuning:** Even a 14B code model (`qwen2.5-coder:14b`) repeatedly falls back to Godot 3 `CharacterBody2D` patterns across retries, providing a measurable baseline for post-QLoRA evaluation.

## Data-First Pipeline Upgrade (2026-12-21)

- **Local Hardware Confirmed:** `NVIDIA RTX 2000 Ada Generation Laptop GPU` (8,188 MiB VRAM, bf16 capable) + 32 GB RAM.
- **Engine-Grounded Godot 4.7.2 Catalog (`ml/property_retriever.py`):**
  - Dumped `ml/data/godot_api/extension_api.json` (1,036 classes) and 1,036 XML docs from `Godot_v4.7.2-stable_win64.exe`.
  - Built `4,665` exact symbols (`4,162` properties + `503` signals across `649` classes).
  - Casual-Phrase Property Benchmark (`ml/benchmark_godot4.py`, `n=20`): **`Recall@1 = 80.00%`, `Recall@3 = 95.00%`, `Recall@5 = 100.00%`, `MRR = 0.8875`**.
- **Legal Open-Source Godot 4 Corpus (`ml/collect_godot4_corpus.py`):**
  - 5 MIT/CC0 repos: `godot-demo-projects` (371), `bitbrain-beehave` (46), `bitbrain-pandora` (31), `gdquest-godot-4-3d-tpc` (26), `brackeys-first-game-godot4` (5).
  - Strict filters: `config_version=5` in nearest `project.godot`, deduplicated via normalized SHA-1, validated via `check_script_static` (`16` failed static check, `68` size/dup rejected).
  - **479 unique accepted `.gd` files** (`414` train / `65` val, repo/sub-project grouped split) + **26 Godot 4.7.2 ClassDB reference docs**:
    - `cpt_raw_train.jsonl`: 440 rows (~224K tokens), `cpt_raw_val.jsonl`: 65 rows
    - `cpt_fim_train.jsonl`: 1,116 Qwen2.5-Coder FIM rows (~659K tokens), `cpt_fim_val.jsonl`: 120 rows
    - `sft_agent_train.jsonl`: 8 rows, `sft_agent_val.jsonl`: 2 rows
- **Verification:** `ruff check .` -> `All checks passed!`; `pytest tests/test_property_and_corpus.py tests/test_ml_classifier.py -v` -> `6 passed in 38.80s`.

## Scaled Permissive Godot 4 Corpus (2026-12-21)

- **Harvester:** `ml/collect_godot4_corpus.py` (GitHub API discovery + blobless sparse checkout downloading ONLY `*.gd` and `project.godot` + strict SPDX whitelist).
- **Repos Processed:** 44 permissively licensed Godot 4 repos with accepted files (`provenance_manifest.json`).
  - Top repos: `godot-demo-projects` (396), `blackears/cyclopsLevelBuilder` (313), `gdquest-demos/godot-open-rpg` (301), `RodZill4/material-maker` (287), `foxssake/netfox` (263), `Orama-Interactive/Pixelorama` (202), `nezvers/Godot-GameTemplate` (196), `gaea-godot/gaea` (159), `MewPurPur/GodSVG` (148), `bitbrain-pandora` (102), `lampe-games/godot-open-rts` (101), `mhgolkar/Arrow` (100).
- **Cleaning & Rejection Breakdown:**
  - **Accepted:** **3,786 unique GDScript 4 files** (`3,555` train / `231` val, sub-project grouped split) + **484 factual Godot 4.7.2 ClassDB reference docs**.
  - Rejected `685` non-Godot-4 (`config_version != 5`) files, `220` failing `check_script_static`, `458` size/minified/generated files, and `235` cross-repo duplicates.
- **Exported Ablation Datasets (`ml/data/corpus/`):**
  - **Raw Next-Token CPT:** `4,039` train / `231` val (**~2.90M tokens**, `p50=402`, `p90=1,827`, `max=5,621`)
  - **Qwen2.5-Coder FIM CPT:** `9,973` train / `444` val (**~8.58M tokens**, `p50=530`, `p90=2,023`, `max=5,630`)
  - **Stage 2 Surgical Agent SFT:** `619` train / `63` val (**~866K tokens** — `600` train + `60` val programmatic Godot 3→4 compiler-error repairs + `7` hand-crafted repairs + `15` Pydantic-validated EN/FR `ArchitecturePlan` pairs)
- **Verification:** `ruff check .` -> `All checks passed!`; `pytest tests/test_property_and_corpus.py -v` -> `5 passed in 12.96s`.

## 300-Repo Empirical Data Curation Funnel (2026-12-21)

- **Pipeline:** `ml/data_cleaning.py` + `ml/analyze_corpus_quality.py` + upgraded `ml/collect_godot4_corpus.py` (star-sharded GitHub API discovery, 8-worker parallel blobless sparse checkout, resumable checkpointing, MinHash LSH near-dedup).
- **Harvest Result:** `300` GitHub repos discovered across star shards, **`249/249` new repos cloned (`0` failures)**, **`219` repos with accepted files** (total disk usage: **426.2 MB**).
- **Cleaning Funnel (`22,531` `.gd` files scanned):**
  - Rejected non-Godot-4 (`config_version != 5`): **`7,455`**
  - Rejected boilerplate / `pass`-only stubs: **`2,426`**
  - Rejected oversized (`>500` lines): **`640`**
  - Rejected comment / noise / auto-generated: **`547`**
  - Rejected static GDScript 4 check (`check_script_static`): **`487`**
  - Rejected exact duplicates (normalized SHA-1): **`485`**
  - Rejected near-duplicates (MinHash LSH, 5-token shingles, ≥0.80): **`199`**
  - Rejected data-table dumps: **`12`**
  - **Accepted unique clean Godot 4 files:** **`10,280`** (**`6,606` Gold-tier** / `3,674` Silver-tier; split `9,739` train / `541` val) + **`484` Godot 4.7.2 ClassDB cards**.
- **Quality-Tiered Ablation Datasets (`ml/data/corpus/`):**
  - `cpt_raw_{train,val}.jsonl`: `10,223` / `541` rows (**~9.09M tokens**, `p50=544`, `p90=2,132`, **0** residual boilerplate/data tables)
  - `cpt_fim_{train,val}.jsonl`: `28,879` / `1,081` rows (**~27.32M tokens**, `p50=597`, `p90=2,197`)
  - `cpt_fim_gold_{train,val}.jsonl`: `18,715` / `646` rows (**~20.24M tokens**, 99.8% Gold-tier)
  - `sft_agent_{train,val}.jsonl`: `1,219` / `123` rows (**~2.75M tokens** — `1,200` train + `120` val programmatic Godot 3→4 repairs + `7` hand repairs + `15` Pydantic-validated EN/FR `ArchitecturePlan` pairs)
- **Verification:** `ruff check .` -> `All checks passed!`; `pytest tests/test_property_and_corpus.py -v` -> `7 passed in 5.01s`.
- **Resume to 1,000 repos anytime:** set `$env:GITHUB_TOKEN="..."` (optional for speed) and re-run `.venv\Scripts\python.exe -m ml.collect_godot4_corpus --local-repo "c:\Users\ycode\Desktop\Youcode\godot-demo-projects" --github-discover 1000 --max-workers 8 --max-repair-pairs 2000`.

## Iteration 2 — 700-Repo Harvest & Round-2 Cleaning (2026-12-21)

- **New Cleaning Gates Added (`ml/data_cleaning.py` + `ml/collect_godot4_corpus.py`):**
  - `is_test_or_harness_file()` (paths `test/tests/unit/spec/mocks/fixtures/benchmark`, `test_*.gd`, `*_test.gd`, `extends *Test/*TestSuite/*GdUnit*/*GutTest`).
  - `is_generated_dto_or_schema()` (paths `generated/gen/dto/schema`, `TwitchData`/`DataRequestHandler`, pure `from_json`/`to_dict` wrappers).
  - Per-repo quality cap (`max_files_per_repo=150`, keeping highest `quality_score` / Gold-tier files).
  - Star-sharded discovery extended to `stars:3..4` with pagination & automatic rate-limit reset sleeping.
- **Harvest Result:** `700` GitHub repos discovered, **`648/649` cloned (`1` failed)**, **`465` repos with accepted files**.
- **Cleaning Funnel (`43,887` `.gd` files scanned):**
  - Rejected non-Godot-4 (`config_version != 5`): **`11,467`** (26.1%)
  - Rejected test suites / harnesses: **`4,378`** (10.0%)
  - Rejected per-repo cap (`> 150` files): **`4,276`** (9.7%)
  - Rejected boilerplate / `pass`-only stubs: **`4,109`** (9.4%)
  - Rejected oversized (`> 500` lines): **`1,411`** (3.2%)
  - Rejected static check (`check_script_static`): **`1,063`** (2.4%)
  - Rejected generated DTO / schema wrappers: **`843`** (1.9%)
  - Rejected comment / noise / auto-generated: **`839`** (1.9%)
  - Rejected exact duplicates (SHA-1): **`728`** (1.7%)
  - Rejected near-duplicates (MinHash LSH ≥ 0.80): **`416`** (0.9%)
  - Rejected data-table dumps: **`20`** (0.05%)
  - **Accepted unique clean Godot 4 files:** **`14,337`** (**`10,489` Gold-tier / 73.2%**, `3,848` Silver-tier; split `13,131` train / `1,206` val) + **`484` Godot 4.7.2 ClassDB cards**.
- **Exported Datasets (`ml/data/corpus/`):**
  - `cpt_raw_{train,val}.jsonl`: `13,615` / `1,206` rows (**~12.55M tokens**, `p50=591`, `p90=2,185`)
  - `cpt_fim_{train,val}.jsonl`: `38,942` / `2,410` rows (**~37.79M tokens**, `p50=637`, `p90=2,247`)
  - `cpt_fim_gold_{train,val}.jsonl`: `28,621` / `1,747` rows (**~30.91M tokens**)
  - `sft_agent_{train,val}.jsonl`: `2,019` / `203` rows (**~4.57M tokens** — `2,000` train + `200` val repairs + `15` EN/FR `ArchitecturePlan` JSON pairs)
- **Round-2 Deep Audit:** `BlastTest=0`, `TwitchData=0`, `GdUnitTestSuite=0`, `DataRequestHandler=0`. Top 18 `extends` are all native Godot 4 classes (`Node`, `RefCounted`, `Control`, `Node2D`, `Resource`, `Node3D`, `PanelContainer`, `VBoxContainer`, `EditorPlugin`, `HBoxContainer`, `Button`, `Object`, `Area2D`, `MarginContainer`, `Window`, `CharacterBody2D`, `CanvasLayer`, `CharacterBody3D`).
- **Verification:** `ruff check .` -> `All checks passed!`; `pytest tests/test_property_and_corpus.py -v` -> `7 passed in 9.98s`.

## Multi-Exercise Staged Curriculum & Trainer Upgrade (2026-12-21)

- **Builder (`ml/build_curriculum.py`):** Split strictly by **repo** FIRST (`419` train repos vs. `46` val repos, **`repo_overlap_count = 0`**; saved in `ml/data/curriculum/repo_split.json`).
- **Curriculum Exports (`ml/data/curriculum/curriculum_stats.json`):**
  - **Exercise 1 — Targeted Smart FIM (Gold-tier only):** `26,477` train / `2,202` val (**~29.34M tokens**, anchored on `@export`, `@onready`, `signal`, `.connect(`, `move_and_slide`, `Input.get_vector`, `await`, typed hints, `instantiate`, `Tween`, `Callable`)
  - **Exercise 2 — Compiler-Error Bug Repair:** `2,500` train / `300` val (**~5.24M tokens**, includes `var velocity` shadowing & `move_and_slide(vel)`)
  - **Exercise 3 — Bug Detection / Code Review (Agent 4):** `2,000` train (`1,000` clean / `1,000` buggy) / `240` val (**~2.24M tokens**, Pydantic `ReviewVerdict` JSON)
  - **Exercise 4 — Engine / MCP Tool-Use (Agent 1):** `132` train / `18` val (**~36K tokens**, grounded in 4,665-symbol Godot 4.7.2 catalog, Pydantic `ArchitecturePlan` JSON)
  - **Combined Stage 2 SFT (`sft_curriculum_*.jsonl`):** `4,632` train / `558` val (**~7.51M tokens**)
  - **Exercise 5 — Bootstrap DPO (`ex5_dpo_bootstrap_*.jsonl`):** `2,500` train / `300` val
- **Live Compiler-in-the-Loop DPO Generator (`ml/generate_dpo_pairs.py`):** Samples `K` completions from OpenAI-compatible or local HF/PEFT models, compiles with `Godot_v4.7.2 --headless --check-only`, and writes `(prompt, chosen=compiled, rejected=failed)` (disjoint from `ml/benchmark_godot4.py`).
- **Upgraded Trainer (`ml/train_qlora_vast.py`):** `--mode cpt|fim|sft|dpo`, `--preset local-1.5b|vast-7b`, `--init-adapter` stacking, sequence packing, FIM middle-only loss masking, SFT assistant-only loss masking, and MLflow logging (`goassist-curriculum-qlora`).
- **Upgraded Benchmark (`ml/benchmark_godot4.py`):** Added `--hf-model` and `--adapter-path` for direct local LoRA evaluation against Godot 4.7.2 CLI.
- **Verification:** `ruff check .` -> `All checks passed!`; `pytest tests/test_curriculum.py tests/test_property_and_corpus.py -v` -> `13 passed in 10.57s`.

## Batch 3 (1,200 Repos) & Final Multi-Exercise Curriculum Dossier (2026-12-22)

- **Harvest Result (`ml/collect_godot4_corpus.py`):** `1,200` GitHub repos discovered, **`1,148/1,149` cloned (`500/500` new, `0` new failures)**, **`795` repos with accepted files** (**`1,177.1 MB`** total disk size).
- **Cleaning Funnel (`72,385` `.gd` files scanned):**
  - Rejected non-Godot-4 (`config_version != 5`): **`19,084`** (26.4%)
  - Rejected test suites / harnesses: **`8,907`** (12.3%) *(+ `GSGameCheckSuite` patched into `ml/data_cleaning.py` & `ml/build_curriculum.py`)*
  - Rejected per-repo cap (`> 150` files): **`6,263`** (8.7%)
  - Rejected boilerplate / `pass`-only stubs: **`6,153`** (8.5%)
  - Rejected oversized (`> 500` lines): **`3,001`** (4.1%)
  - Rejected exact duplicates (SHA-1): **`2,360`** (3.3%)
  - Rejected comment / noise / auto-generated: **`2,014`** (2.8%)
  - Rejected static check (`check_script_static`): **`1,456`** (2.0%)
  - Rejected generated DTOs / schemas: **`1,246`** (1.7%)
  - Rejected near-duplicates (MinHash LSH ≥ 0.80): **`819`** (1.1%)
  - Rejected data-table dumps: **`26`** (0.04%)
  - **Accepted unique clean Godot 4 files:** **`21,056`** (**`15,397` Gold-tier / 73.1%**, `5,659` Silver-tier).
- **Final Multi-Exercise Curriculum (`ml/data/curriculum/` — `repo_overlap_count = 0`, `716` train repos vs. `79` val repos, `20,992` files after `GSGameCheckSuite` removal):**
  - **Ex 1 — Targeted Smart FIM (Gold-tier, body-only anchors):** `38,775` train / `3,143` val (**~45.53M tokens**)
  - **Ex 2 — Compiler-Error Repair:** `2,500` train / `300` val (**~5.24M tokens**)
  - **Ex 3 — Bug Detection / Review (Agent 4, 50/50):** `2,000` train (`1,000` clean / `1,000` buggy) / `240` val (**~2.31M tokens**)
  - **Ex 4 — Engine / MCP Tool-Use (Agent 1, EN+FR catalog-grounded):** `638` train / `87` val (**~174K tokens**, `12.4%` of Stage 2 SFT)
  - **Combined Stage 2 SFT (`sft_curriculum_*.jsonl`):** `5,138` train / `627` val (**~7.71M tokens**)
  - **Ex 5 — Bootstrap DPO (`ex5_dpo_bootstrap_*.jsonl`):** `2,500` train / `300` val
- **French Synonym Fix (`ml/property_retriever.py`):** Added `zoomer`, `caméra`, `retourne`, `horizontalement`, `désactive`, `gravité` (benchmark remains `Recall@3=95%`, `Recall@5=100%`, `MRR=0.8875`).
- **Verification:** `ruff check .` -> `All checks passed!`; `pytest tests/test_curriculum.py tests/test_property_and_corpus.py -v` -> `13 passed in 6.21s`.
- **Status:** Stopped before GPU training awaiting user verification sign-off.

## Data & Training Milestones Roadmap (Zero-Jargon Ablation Plan)

- [x] **Data Milestone 1 — Uncheatable 3-Pillar Scoreboard + Curriculum v2 + Veteran RAG Cookbook (2026-12-22):**
  - **Extended Static Validator (`mcp_server/static_validator.py`):** Added 8 Godot 3->4 API regression checks (`GD3_DEG2RAD`, `GD3_RAD2DEG`, `GD3_RAND_RANGE`, `GD3_LINEAR_INTERPOLATE`, `GD3_FILE_NEW`, `GD3_TWEEN_NODE`, `GD3_STR2VAR`, `GD3_JSON_PARSE_STATIC`).
  - **Veteran Idiom Scorer (`ml/veteran_scorer.py`):** Objective best-practices scorer (with fast whole-file regex prechecks) separating `veteran` (`10,533`), `solid` (`7,312`), and `brute_or_basic` (`3,147`) scripts across the 20,992-file corpus and catching `BRUTE_PHYSICS_IN_PROCESS`, `BRUTE_DEEP_REL_PATH`, `BRUTE_RAW_KEY_POLLING`, `BRUTE_SCALE_COLLIDER`, and `BRUTE_MANUAL_DELTA_TIMER`.
  - **60-FPS Headless Godot 4.7.2 Playtest Harness (`ml/headless_sim.py`):** Runs passing scripts headlessly with `--headless --fixed-fps 60 --log-file ... --quit-after N`, catching real runtime `SCRIPT ERROR:` / `Parse Error:` / `ERROR:` failures that `--check-only` misses (even when Godot exits with code `0`), and verifies 2D/3D movement.
  - **Read-Only Godot 4 `.tscn` Parser (`ml/tscn_parser.py`):** Fast `os.walk` parser converting real `format=3+` `.tscn` scenes into JSON `SceneTree` + atomic `create_nodes`/`connect_signals` specs (`220` train scenes parsed from `godot-demo-projects` + corpus repos; `0` val leakage).
  - **Curriculum v2 (`ml/build_curriculum_v2.py` -> `ml/data/curriculum_v2/`, keeping `v1` frozen):**
    - Inherits exact `v1` `repo_split.json` (`716` train / `79` val, **`repo_overlap_count = 0`**).
    - **Ex 1 v2 (Structural Block Smart FIM):** `30,316` train / `2,021` val (~`35.32M` tokens; `13,397` whole-function bodies, `1,080` compound blocks, `2,987` API statement blocks, `12,852` declaration blocks).
    - **Ex 2 v2 (Focused Repair + Veteran Refactors):** `2,505` train / `300` val (`505` brute-force->veteran refactors; median length cut `81.0` -> `53.0` lines).
    - **Ex 3 v2 (Compiler + Architectural Smell Review):** `2,200` train / `260` val (`1,100` clean / `660` compiler bugs / `440` architectural smells).
    - **Ex 4 v2 (Zero-Contradiction Multi-Node MCP Tool-Use):** `446` train / `34` val (`202` real `.tscn` hierarchies, avg `14.28` SceneTree nodes, `0` contradictory request labels).
    - **Ex 5 v2 (Dual-Signal Bootstrap DPO):** `2,505` train / `300` val (`505` veteran-style preference pairs).
  - **Automated `v1` vs `v2` Audit (`ml/compare_curricula.py` -> `ml/artifacts/curriculum_v1_vs_v2_audit.json`):**
    - `repo_overlap_count`: `v1=0` | `v2=0`
    - `ex1_orphan_suffix_in_first_4k`: `v1=17` | `v2=0`
    - `ex2_median_lines`: `v1=81.0` | `v2=53.0`
    - `ex2_veteran_refactors`: `v1=0` | `v2=505`
    - `ex3_arch_smell_rows`: `v1=0` | `v2=440`
    - `ex4_contradictory_request_lines`: `v1=71` | `v2=0`
    - `ex4_avg_scene_tree_nodes`: `v1=1.89` | `v2=14.28`
    - `ex5_veteran_style_pairs`: `v1=0` | `v2=505`
  - **Veteran RAG Cookbook (`rag/seed_docs/Godot_4_Veteran_Architecture_Cookbook.md` + `pipelines/rag_etl.py`):** 8 official Godot 4 veteran pattern sections with preserved `Source:` URLs; rebuilt ChromaDB (`19` docs, `87` chunks, **`Recall@1/3/5 = 100.00%`, `MRR = 1.0000`**).
  - **3-Pillar Scoreboard (`ml/benchmark_godot4.py`):** Expanded to `25` GDScript tasks (10 core + 5 GD3 core + 5 veteran traps + 5 GD3 extended/architecture) + `10` Architect tasks + offline `evaluate_script_suite()`.
  - **Verification:** `ruff check .` -> `All checks passed!`; `pytest -v` -> **`33 passed, 1 warning in 52.89s`**; `benchmark_godot4 --run-name milestone1_check` -> `Recall@1=80.00%, Recall@3=95.00%, Recall@5=100.00%, MRR=0.8875`.
  - **Next (Stop here for user inspection):** User inspects Milestone 1 outputs (`v1` vs `v2` audit, headless sim, Cookbook RAG) before starting Data Milestone 2.
- [x] **Data Milestone 2A — Local CUDA QLoRA Stack + Untrained Base `1.5B` Scoreboard (`v0`) + GPU Smoke Tests (2026-12-22):**
  - **Installed GPU Stack (`.venv`):** `torch==2.6.0+cu124` (`cuda: True`, `bf16: True`, `NVIDIA RTX 2000 Ada Generation Laptop GPU` 8 GB), `transformers==5.27.1`, `peft==0.22.0`, `bitsandbytes==0.51.0`, `trl==1.20.0`, `accelerate==1.16.0`, `datasets==5.2.0`.
  - **Fixed `transformers 5.27.1` Windows Crash:** Added `use_kernels=False` in `ml/benchmark_godot4.py`, `ml/train_qlora_vast.py`, and `ml/generate_dpo_pairs.py` (prevents auto-loading Linux-only `liger-kernels`/`triton`).
  - **Added Trainer Controls (`ml/train_qlora_vast.py`):** `--max-steps`, `--max-train-samples`, `--max-val-samples`; upgraded `ml/benchmark_godot4.py` with `--include-architect` and `bf16` compute dtype.
  - **Untrained Base `Qwen2.5-Coder-1.5B-Instruct` Baseline (`v0` -> `ml/artifacts/benchmark_base_1.5b_v0.json`):**
    - Property Lookup (`n=20`): `Recall@1=80.00%`, `Recall@3=95.00%`, `Recall@5=100.00%`, `MRR=0.8875`
    - Architect Multi-Node JSON (`n=10`): **`SchemaValid=0.00%`, `ExactMatch=0.00%`**
    - 3-Pillar GDScript (`n=25`, all 25 CLI-verified by Godot 4.7.2): **`Compile=16.00%` (4/25)**, **`GD3Regressions=52.00%` (13/25)**, **`HeadlessRuntime=75.00%` (3/4 compiled — `anim_sprite_state` compiled yet crashed at runtime!)**, **`VeteranScore=0.092 / 1.000`** (`fix_physics_in_process_smell` compiled with `0.00` veteran score)
  - **Real RTX 2000 Ada 5-Step Stacked Smoke Tests (All Passed, Zero OOM, MLflow Logged):**
    - Stage 1 `fim` (`--fim-middle-only-loss`): `109.5s` (`~21.9s/step`), `train_loss=0.9797`
    - Stage 2 `sft` (`--init-adapter` stacked on `fim`): `104.8s` (`~21.0s/step`), `train_loss=0.2834`
    - Stage 3 `dpo` (`--init-adapter` stacked on `sft`): `243.9s` (`~48.8s/step`), `loss: 0.6931 -> 0.6536`, `rewards/accuracies: 0.0 -> 1.0`, `rewards/margins: 0.0 -> +0.088`
    - Temporary smoke adapters deleted after verification.
- [x] **Data Milestone 2B — Context-Windowed Model-Surprise Filter (`v2.5`, 100% Local, `$0.00` API Spend, 2026-12-22):**
  - **Tooling (`ml/filter_surprise_v2_5.py` + `tests/test_surprise_filter.py`):** Windowed oversized FIM contexts around the blank (preserving `extends`/`class_name`/key declarations + immediate local lines), scored `5,600` repo-diverse spans locally in `bf16` via left-padding + length sorting + `logits_to_keep` tail projection (`10.8 spans/sec`, **~3× faster** than full-sequence), and added an all-`-100` `NaN`-loss guard in `ml/train_qlora_vast.py`.
  - **Huge Pre-Training Bug Caught & Fixed:** `43.56%` of raw `v2` FIM spans had `>3,600` chars before `<|fim_middle|>` (silent truncation at `max_seq_len=1024`). **`v2.5` achieved `100.0%` `<|fim_middle|>` retention at `max_seq_len=1024`.**
  - **Goldilocks Band (`[p35, p90]` = `[0.9129, 2.3103]`, `518.26s` total on RTX 2000 Ada, `$0.00` spent):**
    - Train pool `5,000` -> **kept `2,745` Goldilocks spans** across **`592` train repos** (dropped `1,748` too-easy boilerplate spans like symmetric setters at `NLL=0.0002`, dropped `500` unguessable noise spans like `signal Despawn(ref)` at `NLL=8.65`).
    - Val pool `600` -> **kept `346` spans** across **`65` val repos** (`val p50=1.2225, p90=2.2941` closely matches `train p50=1.1831, p90=2.3103`).
    - Copied `v2`'s SFT, DPO, and `repo_split.json` (`0` overlap) untouched into `ml/data/curriculum_v2_5/` (`ml/artifacts/surprise_filter_v2_5_report.json`).
- [x] **Data Milestone 2C — Flagship Teacher Pack (`v3-distilled`, `$0.5023` Spent, 2026-12-22):**
  - Local `qwen2.5-coder:14b` tested on `dist_dash_cb2d` took `69s` and produced 3 Godot 3/syntax regressions (`create_timer()` without `get_tree()`, string `.connect()`, `move_and_slide(args)`), and `32B` timed out on 8 GB VRAM.
  - Switched cleanly to `qwen/qwen4-max` -> `anthropic/claude-sonnet-5.6` rescue (capped at `$0.50`, actual spend **`$0.5023`**, leaving `~$3.28` safe on OpenRouter):
    - **`49` verified full Godot 4.7.2 scripts** (`40` `qwen4-max` + `9` `claude-sonnet-5.6` rescues, all passing CLI + 60-FPS headless sim + veteran style gate; many scoring `0.85–1.00`!).
    - **`9` authentic cross-tier DPO pairs** (`Claude` passed where `Qwen4-Max` failed).
    - Merged cleanly into `ml/data/curriculum_v3/` (`5,200` SFT rows, `2,514` DPO rows) while keeping `v1`, `v2`, and `v2.5` untouched.
- [x] **Data Milestone 3 — Credit-Optimized Local `1.5B` Bake-Off + Full Overnight Breakthrough (2026-12-23, `$0.00` Cloud/API Spend):**
  - **Quick Previews (`ml/run_free_bakeoff.py`, 25 FIM + 40 SFT steps):**
    - **`v2_5`:** `Compile=12.0%` (3/25, `9` `MISSING_EXTENDS`), `GD3=40.0%`, `HeadlessRuntime=100.0%` (3/3), `Veteran=0.146` (`76%` clean), `ArchitectJSON=0%/0%`.
    - **`v3`:** `Compile=12.0%` (3/25, `MISSING_EXTENDS` cut `9 -> 5`), `GD3=36.0%`, `HeadlessRuntime=66.7%` (2/3), `Veteran=0.163` (`76%` clean), `ArchitectJSON=0%/0%`.
  - **Full Overnight 5-Phase Run (`ml/run_overnight_local.py` + `ml/build_overnight_curriculum.py`, `3.38 hours`, `$0.00` spend, `ml/artifacts/overnight_morning_report.md`):**
    - **Built `ml/data/curriculum_overnight/` (`repo_overlap_count=0`):** `2,745` Stage 1 FIM spans, `4,220` non-truncated Stage 2 SFT cards (`490` flagship `10x` + `800` mined Veteran full `extends` scripts + `1,249` `ex2` + `843` `ex3` + `838` `ex4`), `1,002` conversational Stage 3 DPO pairs (`72` flagship + `150` explicit `extends` contrast + `780` compact `ex5`).
    - **`Overnight Stage 2` (`overnight_stage2_sft`, `84.2 min`):** **`Compile=40.0%` (10/25)**, **`HeadlessRuntime=100.0%` (10/10)**, **`Veteran=0.554` (`92%` clean)**, **`GD3=20.0%`**, **`MISSING_EXTENDS=0`**, **`ArchitectJSON=80% valid / 50% exact`**.
    - **`Overnight Stage 3` (`overnight_stage3_dpo`, `39.8 min`):** **`Compile=28.0%` (7/25)**, **`HeadlessRuntime=100.0%` (7/7)**, **`Veteran=0.648` (`96%` clean — beats DeepSeek-V4-Pro `0.467`, Gemini-4-Neon `0.525`, GPT-6.3-Astra `0.556`, and Claude Sonnet 5.6 `0.634`!)**, **`GD3=16.0%`**, **`MISSING_EXTENDS=0`**, **`ArchitectJSON=90% valid / 50% exact`**.
    - **Combined Stage 2 + Stage 3 Unique Solved:** **`14/25` (`56.0%`)** exam tasks solved on the first try by a `1.5B` model!
- [x] **Quarantined Batch-4 Expansion Vault (`ml/farm_clean_expansion.py` -> `ml/data/corpus_expansion/`, 2026-12-23):**
  - Existing `20,992`-file vault opened **strictly read-only** (`0` files mutated, `overlap_with_base_vault_count=0`, `overlap_internal_count=0`).
  - Added 4 Round-3 cleaning gates in `ml/data_cleaning.py` (`has_misplaced_file_annotation`, `is_editor_plugin_plumbing`, `is_heavy_preload_or_asset_manifest`, `is_standalone_checkable`).
  - Cloned **`300/300`** brand-new permissive repos (`0` failures), scanned **`11,478` `.gd` files**, rejected `8,883` (`77.4%` incl. `531` dups vs 21k vault, `195` EditorPlugin plumbing, `48` heavy `preload()` manifests, `19` real Godot CLI syntax errors).
  - **Accepted `2,595` ultra-clean unique scripts across `175` brand-new repos** (`2,344` train / `251` val; **`2,116` Gold-tier / 81.5%**, **`1,570` Veteran-tier / 60.5%**, **mean Veteran score `0.6506`**).
  - **Real `Godot_v4.7.2 --check-only` Verified Standalone Subset:** `104/500` checked scripts passed zero-error isolated CLI checks (`ml/data/corpus_expansion/expansion_standalone_verified.jsonl`; `1,372` eligible total).
- [x] **1.5B 65/35 Weight Blend (`ml/blend_lora_adapters.py` -> `ml/artifacts/benchmark_blended_65_35.json`, 2026-12-23):**
  - Linear interpolation (`0.65 * overnight_stage2_sft + 0.35 * overnight_stage3_dpo`, zero extra GPU training!): **`Compile=44.0%` (11/25, beat BOTH parents!)**, **`Clean=100.0%` (25/25)**, **`Veteran=0.598`**, **`GD3=16.0%`**, **`Runtime=81.8%` (9/11)**, **`ArchitectJSON=80% valid / 50% exact`**.
  - Unlocked 3 migrations (`fix_deg_rand_lerp`, `fix_spatial_window`, `fix_tween_node`) that neither parent compiled!
- [x] **Vast.ai `Qwen2.5-Coder-7B-Instruct` Pilot (`112.6 min` on 48 GB RTX 4090D, `~$1.26`, 2026-12-23):**
  - **`7B v0 base`:** `Compile=20.0%` (5/25), `Runtime=80.0%` (4/5), `Veteran=0.094`, `Clean=64.0%`, `GD3=60.0%` (15/25), `ArchitectJSON=0%/0%`.
  - **`7B Stage 2 SFT` (`4,220/4,220` kept):** **`Compile=56.0%` (14/25)**, `Runtime=78.6%` (11/14), **`Veteran=0.658`**, **`Clean=100.0%`**, **`GD3=4.0%` (1/25)**, **`ArchitectJSON=100% valid / 90% exact`**.
  - **`7B Stage 3 DPO` (`0.75ep`):** `Compile=52.0%` (13/25), `Runtime=69.2%` (9/13), `Veteran=0.647`, `Clean=100.0%`, `GD3=4.0%`, `ArchitectJSON=100% valid / 80% exact`.
  - **`7B 65/35 Blend`:** `Compile=56.0%` (14/25), `Runtime=64.3%` (9/14), **`Veteran=0.665` (#1 overall, beats Qwen4-Max `0.661` & Claude Sonnet 5.6 `0.634`!)**, `Clean=100.0%`, `GD3=4.0%`, `ArchitectJSON=100% valid / 90% exact`.
  - **Combined Trained `7B` Union:** `17/25` (`68%`) compiled, `14/25` (`56%`) full compile+sim pass.
  - **4 Diagnosed `7B` Blind Spots:** (1) `is Player` undeclared custom class (`3` tasks!), (2) global `move_toward(vec)` vs `vec.move_toward()` (`2` tasks!), (3) tiny API spelling (`FileAccess.FILE_WRITE`, 3-arg `JSON.parse_string`, `Vector2.z`), (4) defensive runtime (`enemy_scene == null`, empty `create_tween()`, `%Label` vs `get_node_or_null()`).
- [ ] **Data Milestone 4 — Targeted 10-Hour Night-Shift Factory (with 16 verified `7B` blind-spot gold scripts + pre-quantized 4-bit `7B` support) + Live App Testing**
- [ ] **Data Milestone 5 — Final Turbo Cloud Vast.ai `Qwen2.5-Coder-7B-Instruct` Run (`--turbo-cloud` bf16 + SDPA + dynamic padding) & Defense Report**

## Flagship Ceiling Leaderboard — OpenRouter Frontier Models vs. Local `1.5B` (`v0`) (2026-12-22)

Evaluated all 5 frontier models against the exact same **25 Godot 4.7.2 CLI + 60-FPS Headless Runtime + Veteran Score tasks** and **10 Architect JSON tasks** (`ml/artifacts/flagship_leaderboard.json`, total spend **`$1.1997 / $1.50 cap`**):

| Model | Compile (25) | Headless Sim | Veteran Score | GD3 Regressions | Architect JSON (10)* | Cost ($) |
|---|---:|---:|---:|---:|---:|---:|
| `local: Qwen2.5-Coder-1.5B (v0 base)` | `16.0%` | `75.0%` | `0.092` | `52.0%` | `0%` | local (`$0`) |
| `google/gemini-4-neon` | `88.0%`** | `100.0%` | `0.525` | `0.0%` | `0%` | `$0.6192` |
| `deepseek/deepseek-v4-pro-0813` | `96.0%` | `100.0%` | `0.467` | `0.0%` | `0%` | `$0.0715` |
| `qwen/qwen4-max` | `96.0%` | `91.7%` | **`0.661`** | `0.0%` | `0%` | `$0.1077` |
| `openai/gpt-6.3-astra` | **`100.0%`** | **`100.0%`** | `0.556` | `0.0%` | `0%` | `$0.2486` |
| `anthropic/claude-sonnet-5.6` | **`100.0%`** | **`100.0%`** | `0.634` | `0.0%` | `0%` | `$0.1526` |

- **\*Honest Architect Caveat:** `_SYSTEM_ARCHITECT` did not spell out the exact Pydantic field names (`goal`, `intent`, `modify_properties`), so all 5 zero-shot flagships invented their own valid-looking JSON schemas (`actions`, `plan_id`, etc.) and scored `0%`. That proves zero-shot schema mismatch without prompt-injection of the contract, NOT inability to emit JSON.
- **\*\*Honest `gemini-4-neon` Caveat:** All 3 failures (`camera_shake`, `vet_hitbox_resize` empty; `health_component` truncated mid-`if`) hit the `max_tokens=3000` reasoning budget ceiling before finishing code output.
- **Notable Real Flagship Failures Caught:** `deepseek/deepseek-v4-pro-0813` failed compiling `vet_coin_signal_up`; `qwen/qwen4-max` failed compiling `vet_hitbox_resize` and crashed 2 passing scripts at runtime in the 60-FPS headless playtest (`timer_spawner` assert, `hud_canvaslayer` `%StatusLabel`).
- **Key Strategic Insight:** Even top frontier models achieve `0.467–0.661` veteran score, while `local 1.5B (v0)` starts at `16%` compile / `0.092` veteran / `52%` GD3 regressions — giving us a crystal-clear **Gold Ceiling (`100%` compile, `100%` sim, `0.63–0.66+` veteran)** for Milestones 2B–5.

## Living Engineering Journal (`.docx`)
- **Word Document:** `GOASSIST_ENGINEERING_JOURNAL.docx` (updated through `ENTRY-19` covering the full architecture, live failures, corpus curation, Milestone 1–3 breakthroughs, 65/35 blend, Vast.ai 7B pilot victory & blind-spot diagnosis, and Night-Shift 7B upgrade).
- **Milestone 1 Presentation:** `GOASSIST_MILESTONE_1_PRESENTATION.pptx` (10-slide clean widescreen deck for Milestone 1 of 5, built via `.venv\Scripts\python.exe -m ml.build_milestone1_deck`).
- **Source Ledger & CLI:** `ml/data/journal_entries.json` + `ml/engineering_journal.py`.
- **Rule for every future milestone/experiment:** append a new chronological entry via:
  `.venv\Scripts\python.exe -m ml.engineering_journal add --title "..." --phase "..." --tag "..." --context "..." --thought "..." --failed "Name::What went wrong::Fix" --succeeded "..." --next "..."`
