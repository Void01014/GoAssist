"""Unpack downloaded `goassist_7b_results.zip` from Vast.ai into `ml/artifacts/`.

Usage:
    .venv\\Scripts\\python.exe -m ml.unpack_vast_results --zip C:\\Users\\ycode\\Downloads\\goassist_7b_results.zip
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def unpack_vast_results(zip_path: Path, target_dir: Path = ARTIFACTS_DIR) -> list[str]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Results zip not found: {zip_path}")
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            # Prevent path traversal
            dest = (target_dir / member).resolve()
            if not str(dest).startswith(str(target_dir.resolve())):
                raise ValueError(f"Refusing unsafe zip path: {member}")
            zf.extract(member, target_dir)
            extracted.append(member)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack Vast.ai 7B results zip into ml/artifacts/.")
    parser.add_argument("--zip", type=Path, required=True, dest="zip_path")
    args = parser.parse_args()

    extracted = unpack_vast_results(args.zip_path)
    print(f"Extracted {len(extracted)} files into {ARTIFACTS_DIR}\n")

    rep_md = ARTIFACTS_DIR / "vast_7b_pilot_report.md"
    if rep_md.is_file():
        print(rep_md.read_text(encoding="utf-8"))

    err_json = ARTIFACTS_DIR / "vast_7b_remaining_errors.json"
    if err_json.is_file():
        errs = json.loads(err_json.read_text(encoding="utf-8"))
        print(f"Remaining 7B errors ({errs.get('remaining_error_count', 0)} tasks):")
        for item in errs.get("remaining_errors", [])[:10]:
            print(f"  - {item['id']} ({item['error_codes']}): {item['errors'][:1] or item['runtime_errors'][:1]}")

    print("\nTo run tonight's 10-hour Night-Shift Error Miner using YOUR NEW 7B MODEL for $0:")
    print(
        "  .venv\\Scripts\\python.exe -u -m ml.mine_nightshift_errors "
        "--base-model Qwen/Qwen2.5-Coder-7B-Instruct --batch-size 2 --hours 10.0"
    )


if __name__ == "__main__":
    main()
