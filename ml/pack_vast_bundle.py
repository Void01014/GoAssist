"""Pack a slim, self-contained Vast.ai 7B pilot zip bundle (`dist/goassist_vast_7b_bundle.zip`).

Uses minimal `agents/__init__.py` and `mcp_server/__init__.py` shims inside the zip so
Vast.ai does NOT need LangGraph, FastAPI, ChromaDB, or MCP installed. Normalizes `.sh` files
to pure Unix LF (`\\n`) line endings.

Usage:
    .venv\\Scripts\\python.exe -m ml.pack_vast_bundle
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT_DIR / "dist" / "goassist_vast_7b_bundle.zip"
DEFAULT_ROUND2_OUT = ROOT_DIR / "dist" / "goassist_vast_7b_round2_bundle.zip"

_AGENTS_INIT_SHIM = (
    '"""Minimal Vast.ai shim exposing only agents.schemas (no LangGraph needed)."""\n'
    "from agents.schemas import ArchitecturePlan, ReviewIssue, ReviewVerdict\n"
    '__all__ = ["ArchitecturePlan", "ReviewIssue", "ReviewVerdict"]\n'
)
_MCP_INIT_SHIM = (
    '"""Minimal Vast.ai shim exposing only static_validator (no MCP server needed)."""\n'
    "from mcp_server.static_validator import check_script_static\n"
    '__all__ = ["check_script_static"]\n'
)

_ML_INIT_SHIM = '"""Minimal Vast.ai shim (skips ml.inference web classifier imports)."""\n'

REQUIRED_FILES: list[str] = [
    "agents/schemas.py",
    "mcp_server/schemas.py",
    "mcp_server/static_validator.py",
    "ml/train_qlora_vast.py",
    "ml/blend_lora_adapters.py",
    "ml/benchmark_godot4.py",
    "ml/headless_sim.py",
    "ml/property_retriever.py",
    "ml/veteran_scorer.py",
    "ml/build_curriculum.py",
    "ml/build_curriculum_v2.py",
    "ml/data_cleaning.py",
    "ml/tscn_parser.py",
    "ml/prepare_lora_dataset.py",
    "ml/run_flagship_leaderboard.py",
    "ml/vast_7b_pilot.py",
    "ml/data/curriculum_overnight/ex1_smart_fim_train.jsonl",
    "ml/data/curriculum_overnight/ex1_smart_fim_val.jsonl",
    "ml/data/curriculum_overnight/sft_curriculum_train.jsonl",
    "ml/data/curriculum_overnight/sft_curriculum_val.jsonl",
    "ml/data/curriculum_overnight/dpo_conversational_train.jsonl",
    "ml/data/curriculum_overnight/dpo_conversational_val.jsonl",
    "ml/data/godot4_property_catalog.parquet",
    "ml/data/godot4_inheritance.json",
    "ml/data/godot_api/extension_api.json",
    "ml/artifacts/property_retriever.joblib",
    "infra/requirements-vast.txt",
    "infra/vast_run_7b_pilot.sh",
]

OPTIONAL_FILES: list[str] = [
    "ml/artifacts/flagship_leaderboard.json",
    "ml/artifacts/overnight_morning_report.json",
    "ml/artifacts/benchmark_blended_65_35.json",
]


ROUND2_REQUIRED_FILES: list[str] = [
    "agents/schemas.py",
    "mcp_server/schemas.py",
    "mcp_server/static_validator.py",
    "ml/train_qlora_vast.py",
    "ml/blend_lora_adapters.py",
    "ml/benchmark_godot4.py",
    "ml/headless_sim.py",
    "ml/property_retriever.py",
    "ml/veteran_scorer.py",
    "ml/build_curriculum.py",
    "ml/build_curriculum_v2.py",
    "ml/data_cleaning.py",
    "ml/tscn_parser.py",
    "ml/prepare_lora_dataset.py",
    "ml/run_flagship_leaderboard.py",
    "ml/vast_7b_pilot.py",
    "ml/data/curriculum_round2_master/ex1_smart_fim_train.jsonl",
    "ml/data/curriculum_round2_master/ex1_smart_fim_val.jsonl",
    "ml/data/curriculum_round2_master/sft_curriculum_train.jsonl",
    "ml/data/curriculum_round2_master/sft_curriculum_val.jsonl",
    "ml/data/curriculum_round2_master/dpo_conversational_train.jsonl",
    "ml/data/curriculum_round2_master/dpo_conversational_val.jsonl",
    "ml/data/godot4_property_catalog.parquet",
    "ml/data/godot4_inheritance.json",
    "ml/data/godot_api/extension_api.json",
    "ml/artifacts/property_retriever.joblib",
    "infra/requirements-vast.txt",
    "infra/vast_run_7b_pilot.sh",
]

ROUND2_OPTIONAL_FILES: list[str] = [
    "ml/artifacts/flagship_leaderboard.json",
    "ml/artifacts/overnight_morning_report.json",
    "ml/artifacts/benchmark_blended_65_35.json",
    "ml/artifacts/benchmark_vast_7b_stage2_sft.json",
    "ml/artifacts/benchmark_vast_7b_blended_65_35.json",
    "ml/artifacts/round2_master_manifest.json",
]


def pack_vast_bundle(
    root_dir: Path = ROOT_DIR,
    out_zip: Path | None = None,
    round2: bool = False,
) -> dict[str, object]:
    target_zip = out_zip or (DEFAULT_ROUND2_OUT if round2 else DEFAULT_OUT)
    req_files = ROUND2_REQUIRED_FILES if round2 else REQUIRED_FILES
    opt_files = ROUND2_OPTIONAL_FILES if round2 else OPTIONAL_FILES

    target_zip.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("agents/__init__.py", _AGENTS_INIT_SHIM)
        zf.writestr("mcp_server/__init__.py", _MCP_INIT_SHIM)
        zf.writestr("ml/__init__.py", _ML_INIT_SHIM)
        file_count += 3

        for rel in req_files:
            src = root_dir / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required bundle file: {src}")
            if rel.endswith(".sh"):
                lf_bytes = src.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                info = zipfile.ZipInfo(rel)
                info.external_attr = 0o755 << 16
                zf.writestr(info, lf_bytes)
            else:
                zf.write(src, arcname=rel)
            file_count += 1

        for rel in opt_files:
            src = root_dir / rel
            if src.is_file():
                zf.write(src, arcname=rel)
                file_count += 1

    size_mb = round(target_zip.stat().st_size / (1024 * 1024), 2)
    return {"bundle_path": str(target_zip), "size_mb": size_mb, "file_count": file_count, "round2": round2}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build slim Vast.ai 7B upload zip bundle.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--round2", action="store_true", help="Pack Round-2 Master curriculum bundle.")
    args = parser.parse_args()
    info = pack_vast_bundle(out_zip=args.out, round2=args.round2)
    print(f"Packed {info['file_count']} files -> {info['bundle_path']} ({info['size_mb']} MB)")


if __name__ == "__main__":
    main()
