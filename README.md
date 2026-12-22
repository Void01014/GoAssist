# GoAssist — Godot 4 Multi-Agent AI Assistant

**GoAssist** is a production-grade, 6-layer multi-agent AI assistant for **Godot 4.3+ (GDScript)** built around safe atomic scene manipulation, GDScript 4 static validation, supervised ML intent routing, ChromaDB RAG, LangGraph orchestration, and full MLOps observability.

Generic LLMs frequently corrupt `.tscn` files when editing them as text and mix deprecated Godot 3 APIs (`yield()`, `KinematicBody2D`, `export var`, `onready var`). **GoAssist strictly forbids raw `.tscn` editing**: every scene change executes through atomic **MCP (Model Context Protocol)** tools backed by an in-editor Godot 4 `EditorPlugin` with full `Ctrl+Z` undo/redo support.

---

## System Architecture

```mermaid
flowchart LR
    U[Developer / React Workbench] -->|JWT Auth| API[FastAPI Backend + Guardrails]
    API -->|< 50ms Triage| ML[Supervised ML Classifier<br/>5 Intents + Complexity]
    API --> LG[LangGraph 4-Agent Core]
    ML --> LG

    subgraph Agents [4 Collaborative Agents]
        A1[1. Architecte] --> A2[2. Constructeur de Scène]
        A2 --> A3[3. Codeur GDScript]
        A3 --> A4[4. Réviseur & Débogueur]
        A4 -->|NEEDS_REVISION max 2| A3
    end

    LG --> RAG[(ChromaDB Godot 4 Docs<br/>Prefect ETL)]
    LG -->|Swappable Adapter| LLM[vLLM / Ollama / Mock]
    LG -->|Atomic JSON-RPC| MCP[Python MCP Server +<br/>GDScript 4 Static Validator]
    MCP -->|TCP 127.0.0.1:6543| G4[Godot 4 EditorPlugin<br/>or Mock Godot Engine]

    API -->|/metrics| PROM[Prometheus + Grafana]
    API -->|Scrubbed JSONL| EV[Evidently AI Data Drift]
    ML --> MLF[MLflow Tracking]
```

---

## Quickstart Workflows

### (a) Local Mock / Dev Mode (Zero GPU, Zero Godot GUI Required)

```powershell
# 1. Create Python 3.12 virtualenv & install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

# 2. Copy environment configuration
Copy-Item .env.example .env

# 3. Build ChromaDB Godot 4 RAG index & train ML Intent Classifier
.venv\Scripts\python.exe -m pipelines.rag_etl
.venv\Scripts\python.exe -m pipelines.ml_etl
.venv\Scripts\python.exe -m ml.train_classifier

# 4. Run full automated test suite
.venv\Scripts\pytest.exe -v

# 5. Start FastAPI backend (port 8000, Mock LLM + Mock Godot Bridge enabled)
.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```

In a second terminal, start the React dark-mode workbench:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` and sign in with the seeded demo account (`demo@goassist.dev` / `GoAssist2025!`).

---

### (b) Installing & Activating `addons/goassist_bridge` in Godot 4.3+

1. Copy `addons/goassist_bridge/` into your Godot 4 project's `res://addons/goassist_bridge/` folder.
2. In Godot 4: **Project → Project Settings → Plugins → GoAssist Bridge → Enable**.
3. The **GoAssist** dock appears in the editor right panel showing `Listening on 127.0.0.1:6543`.
4. Update `.env`:
   ```env
   GODOT_BRIDGE_MODE=live
   GODOT_BRIDGE_HOST=127.0.0.1
   GODOT_BRIDGE_PORT=6543
   GODOT_BIN=godot
   GODOT_PROJECT_DIR=C:/path/to/your/godot_project
   ```
5. Optionally run the standalone MCP server over stdio for external MCP hosts:
   ```powershell
   .venv\Scripts\python.exe -m mcp_server.server
   ```

---

### (c) ML Training, RAG Benchmark & MLflow UI

```powershell
# Run Prefect RAG ETL + 20-question Recall@k / MRR evaluation
.venv\Scripts\python.exe -m pipelines.rag_etl
.venv\Scripts\python.exe -m rag.evaluate_rag

# Run Prefect ML dataset ETL + 4-model comparison (LogisticRegression, LinearSVC, RandomForest, XGBoost)
.venv\Scripts\python.exe -m pipelines.ml_etl
.venv\Scripts\python.exe -m ml.train_classifier

# Launch MLflow UI to inspect runs, metrics, and confusion matrix PNGs
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

### (d) Vast.ai QLoRA Fine-Tuning & vLLM Serving

```bash
# On a Vast.ai GPU instance (RTX 3090 / 4090 / A10G):
pip install -e ".[qlora]"
python -m ml.prepare_lora_dataset
python -m ml.train_qlora_vast --model-name Qwen/Qwen2.5-Coder-7B-Instruct --epochs 3

# Launch vLLM OpenAI-compatible endpoint with the trained GDScript 4 LoRA adapter:
bash infra/vast_vllm_start.sh

# Point your local GoAssist .env to Vast.ai:
# LLM_BACKEND=vllm
# LLM_BASE_URL=http://<VAST_PUBLIC_IP>:8000/v1
# LLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
# LLM_LORA_ADAPTER=gdscript4

# Tear down vLLM before destroying the instance:
bash infra/vast_vllm_teardown.sh
```

---

### (e) Full Docker Compose Stack + Grafana + Evidently AI Drift

```bash
# Build and launch Backend, Frontend, MLflow, Prometheus, and Grafana
docker compose up --build -d
```

- **Frontend Workbench:** `http://localhost:3000`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Prometheus:** `http://localhost:9090`
- **Grafana Dashboard (pre-provisioned):** `http://localhost:3001` (`admin` / `goassist`)
- **MLflow UI:** `http://localhost:5000`

Run **Evidently AI Data Drift** analysis comparing live scrubbed telemetry against `ml/data/reference_baseline.parquet`:

```powershell
.venv\Scripts\python.exe -m monitoring.drift_report --generate-sample-logs
```

This generates `monitoring/reports/drift_report.html` and `monitoring/reports/drift_summary.json`.
