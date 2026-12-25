# GoAssist Overnight Training — Morning Scoreboard

- **Finished:** 2026-12-23T02:57:02
- **Total runtime:** 3.38 hours
- **Cloud / API spend:** $0.00 (ran locally on your laptop GPU)

## Results Comparison

```text
| Model | Compile (25) | Headless Sim | Veteran Score | GD3 Regressions | Architect JSON (10) | Cost ($) |
|---|---:|---:|---:|---:|---:|---:|
| `local: 1.5B (v0 base)` | 16.0% | 75.0% | 0.092 | 52.0% | 0% (0% valid) | $0.0000 |
| `local: 1.5B (v2.5 quick)` | 12.0% | 100.0% | 0.146 | 40.0% | 0% (0% valid) | $0.0000 |
| `local: 1.5B (v3 quick)` | 12.0% | 66.7% | 0.163 | 36.0% | 0% (0% valid) | $0.0000 |
| `local: 1.5B (overnight Stage 2)` | 40.0% | 100.0% | 0.554 | 20.0% | 50% (80% valid) | $0.0000 |
| `local: 1.5B (overnight Stage 3)` | 28.0% | 100.0% | 0.648 | 16.0% | 50% (90% valid) | $0.0000 |
| `local: Qwen2.5-Coder-1.5B (v0 base)` | 16.0% | 75.0% | 0.092 | 52.0% | 0% (0% valid) | local ($0) |
| `deepseek/deepseek-v4-pro-0813` | 96.0% | 100.0% | 0.467 | 0.0% | 0% (0% valid) | $0.0715 |
| `qwen/qwen4-max` | 96.0% | 91.7% | 0.661 | 0.0% | 0% (0% valid) | $0.1077 |
```

## Saved Model Folders
- Stage 1 (Fill-in-the-blank): `ml/artifacts/overnight_stage1_fim`
- Stage 2 (Full balanced exercises): `ml/artifacts/overnight_stage2_sft`
- Stage 3 (Mistake elimination): `ml/artifacts/overnight_stage3_dpo`
