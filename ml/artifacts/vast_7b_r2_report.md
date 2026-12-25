# GoAssist Vast.ai 7B Round-2 Master Report

- **Finished:** 2026-12-25T12:11:37
- **Total runtime:** 94.9 min
- **Best 7B checkpoint:** vast: 7B R2 (65/35 blend)
- **Remaining 7B errors:** 7 / 25 tasks

## Scoreboard Comparison

```text
| Model | Compile (25) | Headless Sim | Veteran Score | GD3 Regressions | Architect JSON (10) | Cost ($) |
|---|---:|---:|---:|---:|---:|---:|
| `local: 1.5B (overnight Stage 2)` | 40.0% | 100.0% | 0.554 | 20.0% | 50% (80% valid) | $0.0000 |
| `local: 1.5B (overnight Stage 3)` | 28.0% | 100.0% | 0.648 | 16.0% | 50% (90% valid) | $0.0000 |
| `local: 1.5B (65/35 blend)` | 44.0% | 81.8% | 0.598 | 16.0% | 50% (80% valid) | local ($0) |
| `vast: 7B R1 (Stage 2 SFT)` | 56.0% | 78.6% | 0.658 | 4.0% | 90% (100% valid) | local ($0) |
| `vast: 7B R1 (65/35 blend)` | 56.0% | 64.3% | 0.665 | 4.0% | 90% (100% valid) | local ($0) |
| `vast: 7B R2 (Stage 2 SFT)` | 68.0% | 100.0% | 0.623 | 4.0% | 90% (100% valid) | local ($0) |
| `vast: 7B R2 (Stage 3 DPO)` | 52.0% | 92.3% | 0.665 | 4.0% | 90% (100% valid) | local ($0) |
| `vast: 7B R2 (65/35 blend)` | 72.0% | 100.0% | 0.612 | 4.0% | 90% (100% valid) | local ($0) |
| `google/gemini-4-neon` | 88.0% | 100.0% | 0.525 | 0.0% | 0% (0% valid) | $0.6192 |
| `openai/gpt-6.3-astra` | 100.0% | 100.0% | 0.556 | 0.0% | 0% (0% valid) | $0.2486 |
```
