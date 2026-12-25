"""Pure-CPU LoRA Adapter Weight Blender (`ml/blend_lora_adapters.py`).

Linearly interpolates two compatible PEFT LoRA safetensors adapters strictly READ-ONLY:
    W_out = alpha * W_a + (1 - alpha) * W_b

Default blend combines our two complementary overnight winners:
  - `65%` `overnight_stage2_sft` (40% compile rate, 100% runtime pass)
  - `35%` `overnight_stage3_dpo` (0.648 Veteran style, 90% valid scene plans)

Usage:
    .venv\\Scripts\\python.exe -m ml.blend_lora_adapters --alpha 0.65
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_A = ARTIFACTS_DIR / "overnight_stage2_sft"
DEFAULT_B = ARTIFACTS_DIR / "overnight_stage3_dpo"
DEFAULT_OUT = ARTIFACTS_DIR / "overnight_blended_65_35"

_COPY_FILES = (
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)


def blend_lora_adapters(
    adapter_a: Path,
    adapter_b: Path,
    out_dir: Path,
    alpha: float = 0.65,
) -> dict[str, Any]:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    cfg_a = json.loads((adapter_a / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_b = json.loads((adapter_b / "adapter_config.json").read_text(encoding="utf-8"))

    for key in ("r", "lora_alpha", "target_modules"):
        va, vb = cfg_a.get(key), cfg_b.get(key)
        if key == "target_modules" and isinstance(va, list) and isinstance(vb, list):
            if set(va) != set(vb):
                raise ValueError(f"Incompatible adapter_config '{key}': {va} != {vb}")
        elif va != vb:
            raise ValueError(f"Incompatible adapter_config '{key}': {va} != {vb}")

    st_a = adapter_a / "adapter_model.safetensors"
    st_b = adapter_b / "adapter_model.safetensors"
    tensors_a = load_file(str(st_a), device="cpu")
    tensors_b = load_file(str(st_b), device="cpu")

    if set(tensors_a.keys()) != set(tensors_b.keys()):
        raise ValueError("Adapter weight keys do not match.")

    blended: dict[str, Any] = {}
    for k, ta in tensors_a.items():
        tb = tensors_b[k]
        blended[k] = (alpha * ta.float() + (1.0 - alpha) * tb.float()).to(ta.dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(blended, str(out_dir / "adapter_model.safetensors"))

    for fname in _COPY_FILES:
        src = adapter_a / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    manifest = {
        "alpha": alpha,
        "source_a": str(adapter_a),
        "source_b": str(adapter_b),
        "out_dir": str(out_dir),
        "tensor_count": len(blended),
    }
    (out_dir / "blend_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend two compatible LoRA safetensors adapters on CPU.")
    parser.add_argument("--adapter-a", type=Path, default=DEFAULT_A)
    parser.add_argument("--adapter-b", type=Path, default=DEFAULT_B)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--alpha", type=float, default=0.65)
    args = parser.parse_args()
    manifest = blend_lora_adapters(args.adapter_a, args.adapter_b, args.out_dir, alpha=args.alpha)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
