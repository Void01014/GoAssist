"""Build a clean, color-emphasized widescreen PowerPoint deck for GoAssist Data Milestone 2.

Usage:
    .venv\\Scripts\\python.exe -m ml.build_milestone2_deck
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from ml.build_milestone1_deck import (
    AMBER,
    AMBER_BG,
    BG_LIGHT,
    BLUE,
    BLUE_LIGHT,
    BORDER,
    EMERALD,
    EMERALD_BG,
    NAVY_DARK,
    NAVY_MID,
    PURPLE,
    RED,
    RED_BG,
    TEXT_BODY,
    TEXT_DARK,
    TEXT_MUTED,
    WHITE,
    _add_pill,
    _add_rect,
    _add_text,
    _set_bg,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_PPTX = ROOT_DIR / "GOASSIST_MILESTONE_2_PRESENTATION.pptx"


def _chrome(slide, kicker: str, title: str, num: int, total: int = 10, accent: RGBColor = BLUE) -> None:
    _set_bg(slide, BG_LIGHT)
    _add_rect(slide, 0, 0, 13.333, 0.08, accent)
    _add_text(slide, 0.7, 0.34, 6.5, 0.3, kicker.upper(), size=10, color=accent, bold=True)
    _add_text(slide, 0.7, 0.60, 11.9, 0.58, title, size=24, color=TEXT_DARK, bold=True)
    _add_rect(slide, 0.7, 1.24, 1.1, 0.05, accent)

    _add_rect(slide, 0.7, 7.02, 11.933, 0.012, BORDER)
    _add_text(
        slide, 0.7, 7.08, 9.0, 0.3,
        "GoAssist  •  5-Milestone Journey  •  Milestone 2: Starting Line, Cloud Giants & Smart Filtering",
        size=9, color=TEXT_MUTED,
    )
    _add_text(slide, 11.2, 7.08, 1.43, 0.3, f"{num} / {total}", size=9, color=TEXT_MUTED, bold=True, align=PP_ALIGN.RIGHT)


def _s1_cover(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s, NAVY_DARK)
    _add_rect(s, 0, 0, 0.22, 7.5, BLUE)
    _add_rect(s, 0.22, 0, 0.07, 7.5, AMBER)

    cards = [
        (1.1, "16.0%", "Untrained 1.5B score\non real Godot 4.7 exam", BLUE, WHITE),
        (2.9, "5 Giants", "Cloud leaders tested\nfor just $1.20 total", AMBER, RGBColor(0xFB, 0xBF, 0x24)),
        (4.7, "100.0%", "Practice blanks kept\nintact after v2.5 fix", EMERALD, RGBColor(0x34, 0xD3, 0x99)),
    ]
    for y, big, desc, bcol, tcol in cards:
        _add_rect(s, 9.65, y, 2.85, 1.5, NAVY_MID, border_color=bcol, border_pt=1.5, rounded=True)
        _add_text(s, 9.88, y + 0.18, 2.4, 0.6, big, size=32, color=tcol, bold=True)
        _add_text(s, 9.88, y + 0.82, 2.4, 0.5, desc, size=11, color=BLUE_LIGHT)

    _add_pill(s, 0.9, 1.55, 3.05, 0.42, "MILESTONE 2 OF 5   •   DONE", EMERALD, WHITE, size=10)
    _add_text(s, 0.9, 2.25, 8.2, 0.9, "GoAssist", size=54, color=WHITE, bold=True)
    _add_text(
        s, 0.9, 3.15, 8.2, 1.25,
        "Honest Starting Line, Cloud Giants\n& The Smart Practice-Card Filter",
        size=31, color=RGBColor(0x93, 0xC5, 0xFD), bold=True, line_spacing=1.18,
    )
    _add_text(
        s, 0.9, 4.72, 7.9, 0.9,
        "Before training a single step, we measured where our small laptop AI starts,\n"
        "benchmarked 5 top cloud models, fixed a hidden truncation bug, and collected\n"
        "49 triple-checked teacher scripts for 50 cents.",
        size=15, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.32,
    )
    _add_rect(s, 0.9, 6.08, 4.5, 0.03, AMBER)
    _add_text(s, 0.9, 6.25, 7.8, 0.4, "Projet Fil Rouge   •   Progress Deck Series   •   December 2026", size=11, color=TEXT_MUTED)


def _s2_roadmap(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "The Big Picture", "Five Clear Milestones — Milestone 2 Locked In", 2)
    _add_text(
        s, 0.7, 1.52, 11.9, 0.5,
        "Every step builds on hard numbers — no guesswork, no wasted cloud money.",
        size=14, color=TEXT_BODY,
    )
    steps = [
        ("M1", "DONE", "Exam & Clean Textbook", "Built the 3-check grader, ranked 20,992 scripts, and fixed v2 data bugs.", EMERALD, EMERALD_BG),
        ("M2", "DONE", "Baseline & Smart Filter", "Measured untrained AI, tested 5 giants, fixed blank chopping & bought 49 tutors.", BLUE, BLUE_LIGHT),
        ("M3", "NEXT", "Overnight Laptop Run", "Train on full balanced data locally for $0 and smash the starting score.", AMBER, WHITE),
        ("M4", "PLANNED", "Real Error Mining", "Let local models fail against real Godot 4.7 and learn from authentic crashes.", TEXT_MUTED, WHITE),
        ("M5", "PLANNED", "Cloud 7B Finale", "Spend the $25 Vast.ai budget once on the single proven winning recipe.", TEXT_MUTED, WHITE),
    ]
    cw, gap = 2.19, 0.24
    for i, (code, status, title, desc, col, bg) in enumerate(steps):
        x = 0.7 + i * (cw + gap)
        _add_rect(s, x, 2.35, cw, 3.35, bg, border_color=col, border_pt=2.0 if code == "M2" else 1.2, rounded=True)
        _add_pill(s, x + 0.18, 2.58, 1.05, 0.34, f"{code} • {status}", col, WHITE, size=9)
        _add_text(s, x + 0.18, 3.12, cw - 0.36, 0.65, title, size=15, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.18, 3.85, cw - 0.36, 1.5, desc, size=11.5, color=TEXT_BODY, line_spacing=1.28)
    _add_rect(s, 0.7, 6.08, 11.93, 0.68, AMBER_BG, border_color=AMBER, border_pt=1.0, rounded=True)
    _add_text(
        s, 0.95, 6.24, 11.4, 0.38,
        "Key Rule: Prove every data upgrade locally for $0 (or pennies) before renting a big cloud GPU.",
        size=12.5, color=TEXT_DARK, bold=True,
    )


def _s3_baseline(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "Honest Starting Line", "Untrained Laptop AI (1.5B) Scored Just 16% on Real Godot 4.7", 3, accent=RED)
    _add_text(
        s, 0.7, 1.5, 11.9, 0.5,
        "We turned on our local RTX 2000 Ada (8 GB) GPU and ran all 25 coding tasks + 10 scene-setup tasks with zero training.",
        size=14, color=TEXT_BODY,
    )
    stats = [
        ("16.0%", "Working First Try", "Only 4 out of 25 scripts compiled cleanly in Godot 4.7.2.", RED, RED_BG),
        ("52.0%", "Old Godot 3 Mistakes", "13 out of 25 scripts used dead Godot 3 syntax that breaks in Godot 4.", RED, RED_BG),
        ("75.0%", "Playtest Survival", "1 of the 4 compiling scripts still crashed inside the 60-FPS hidden game!", AMBER, AMBER_BG),
        ("0.092", "Veteran Style (0–1)", "Very basic habits — and 0 out of 10 valid scene-setup plans.", PURPLE, WHITE),
    ]
    cw, gap = 2.8, 0.24
    for i, (num, label, desc, col, bg) in enumerate(stats):
        x = 0.7 + i * (cw + gap)
        _add_rect(s, x, 2.35, cw, 2.45, bg, border_color=col, border_pt=1.5, rounded=True)
        _add_text(s, x + 0.25, 2.65, cw - 0.5, 0.75, num, size=36, color=col, bold=True)
        _add_text(s, x + 0.25, 3.45, cw - 0.5, 0.38, label, size=14, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.25, 3.88, cw - 0.5, 0.75, desc, size=11.5, color=TEXT_BODY, line_spacing=1.22)

    _add_rect(s, 0.7, 5.2, 11.93, 1.4, WHITE, border_color=BORDER, border_pt=1.2, rounded=True)
    _add_text(s, 0.98, 5.42, 11.3, 0.35, "WHY A BRUTAL STARTING LINE IS GOOD NEWS", size=10, color=BLUE, bold=True)
    _add_text(
        s, 0.98, 5.78, 11.3, 0.65,
        "A tiny untrained model makes every classic Godot mistake in the book — which gives us crystal-clear room to measure real, honest progress. "
        "We also verified all 3 training stages run smoothly on our 8 GB laptop GPU with zero memory crashes.",
        size=13, color=TEXT_BODY, line_spacing=1.28,
    )


def _s4_flagships(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "The Ceiling Benchmark", "5 Frontier Cloud Models Tested on the Exact Same Exam ($1.20)", 4, accent=BLUE)
    chart_data = CategoryChartData()
    chart_data.categories = [
        "1.5B Base", "Gemini 4\nNeon", "DeepSeek\nV4 Pro", "Qwen4\nMax", "GPT-6.3\nAstra", "Claude\nSonnet 5.6"
    ]
    chart_data.add_series("Working Scripts (%)", (16.0, 88.0, 96.0, 96.0, 100.0, 100.0))
    chart_data.add_series("Veteran Style (×100)", (9.2, 52.5, 46.7, 66.1, 55.6, 63.4))

    graphic_frame = s.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.7), Inches(1.55), Inches(8.6), Inches(4.85), chart_data
    )
    chart = graphic_frame.chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.TOP
    chart.legend.include_in_layout = False
    chart.series[0].format.fill.solid()
    chart.series[0].format.fill.fore_color.rgb = BLUE
    chart.series[1].format.fill.solid()
    chart.series[1].format.fill.fore_color.rgb = EMERALD
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.number_format = "0"
    plot.data_labels.font.size = Pt(9)
    chart.value_axis.maximum_scale = 115
    chart.value_axis.minimum_scale = 0

    # Right summary panel
    _add_rect(s, 9.58, 1.62, 3.05, 4.78, WHITE, border_color=BORDER, border_pt=1.2, rounded=True)
    _add_text(s, 9.82, 1.84, 2.58, 0.35, "KEY TAKEAWAYS", size=10, color=BLUE, bold=True)
    notes = [
        ("Best Overall Compiler", "Claude Sonnet 5.6 & GPT-6.3-Astra both hit 100% compiling & 100% playtest survival.", EMERALD),
        ("Best Veteran Code Style", "Qwen4-Max hit 0.661 average (0.871 on full scripts!) for just $0.11.", AMBER),
        ("Budget Friendly", "Testing all 5 giants cost only $1.20 total on OpenRouter.", BLUE),
    ]
    for i, (t, d, c) in enumerate(notes):
        y = 2.3 + i * 1.28
        _add_rect(s, 9.82, y, 0.08, 0.92, c)
        _add_text(s, 10.02, y - 0.02, 2.38, 0.32, t, size=11.5, color=TEXT_DARK, bold=True)
        _add_text(s, 10.02, y + 0.28, 2.38, 0.72, d, size=10.5, color=TEXT_BODY, line_spacing=1.2)

    _add_text(
        s, 0.7, 6.52, 11.9, 0.35,
        "*Fairness note: Gemini hit its answer-length cap on 3 tasks; all 5 giants scored 0% on GoAssist's custom scene JSON only because we withheld field names.",
        size=9.5, color=TEXT_MUTED, italic=True,
    )


def _s5_exam_proof(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "Proof Our Grader Works", "Even Top Cloud Giants Failed Real Hidden-Game Checks", 5, accent=AMBER)
    cards = [
        (0.7, "Qwen4-Max: 2 Silent Crashes", "Two scripts passed Godot's syntax check with zero warnings — yet crashed inside our 60-FPS hidden game test (a missing assertion & a broken unique node shortcut).", RED, RED_BG),
        (6.75, "DeepSeek V4 Pro: Style vs. Safety", "96% of DeepSeek's scripts compiled cleanly, yet its Veteran style score was only 0.467 — proving 'code that runs' is not the same as 'code built the smart Godot 4 way'.", AMBER, AMBER_BG),
    ]
    for x, t, d, col, bg in cards:
        _add_rect(s, x, 1.85, 5.88, 2.55, bg, border_color=col, border_pt=1.5, rounded=True)
        _add_pill(s, x + 0.28, 2.1, 1.95, 0.34, "CAUGHT LIVE", col, WHITE, size=9)
        _add_text(s, x + 0.28, 2.58, 5.32, 0.45, t, size=17, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.28, 3.08, 5.32, 1.05, d, size=12.5, color=TEXT_BODY, line_spacing=1.32)

    _add_rect(s, 0.7, 4.78, 11.93, 1.82, WHITE, border_color=EMERALD, border_pt=1.5, rounded=True)
    _add_text(s, 0.98, 5.02, 11.3, 0.35, "STRATEGIC IDEA: BORROW EACH GIANT'S SUPERPOWER", size=10, color=EMERALD, bold=True)
    _add_text(
        s, 0.98, 5.4, 11.3, 0.95,
        "Instead of chasing one giant model, we turned Qwen4-Max (strongest Veteran Godot style) and Claude Sonnet 5.6 (100% safe compiler) "
        "into a two-step tutoring team. Every single script they write must pass all 3 GoAssist checks before our small laptop AI is allowed to study it.",
        size=13.5, color=TEXT_BODY, line_spacing=1.32,
    )


def _s6_truncation(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "Hidden Bug Caught (v2.5)", "43.6% of Practice Blanks Were Quietly Chopped Off Before Training", 6, accent=RED)
    _add_rect(s, 0.7, 1.9, 5.55, 3.7, RED_BG, border_color=RED, border_pt=1.5, rounded=True)
    _add_pill(s, 0.98, 2.18, 2.05, 0.34, "BEFORE  •  v2 RAW", RED, WHITE, size=9)
    _add_text(s, 0.98, 2.68, 5.0, 0.7, "43.56% LOST", size=34, color=RED, bold=True)
    _add_text(
        s, 0.98, 3.45, 5.0, 1.85,
        "Long Godot scripts put over 3,600 characters before the blank spot.\n\n"
        "Because our laptop reader can only see ~1,024 words at once, nearly HALF of the training examples chopped off the exact answer we wanted the AI to learn.",
        size=13, color=TEXT_BODY, line_spacing=1.32,
    )

    _add_text(s, 6.28, 3.35, 0.78, 0.75, "→", size=42, color=BLUE, bold=True, align=PP_ALIGN.CENTER)

    _add_rect(s, 7.08, 1.9, 5.55, 3.7, EMERALD_BG, border_color=EMERALD, border_pt=1.5, rounded=True)
    _add_pill(s, 7.36, 2.18, 2.15, 0.34, "AFTER  •  v2.5 FIXED", EMERALD, WHITE, size=9)
    _add_text(s, 7.36, 2.68, 5.0, 0.7, "100.0% KEPT", size=34, color=EMERALD, bold=True)
    _add_text(
        s, 7.36, 3.45, 5.0, 1.85,
        "We built a smart sliding window that keeps the script header (extends / class_name) plus the lines directly around the blank.\n\n"
        "Every single example now fits inside the reading limit — zero wasted GPU minutes!",
        size=13, color=TEXT_BODY, line_spacing=1.32,
    )

    _add_rect(s, 0.7, 5.95, 11.93, 0.72, BLUE_LIGHT, border_color=BLUE, border_pt=1.0, rounded=True)
    _add_text(s, 0.95, 6.13, 11.4, 0.36, "Live Proof: When training started, the trainer printed exactly 1,000 / 1,000 readable rows kept.", size=12.5, color=TEXT_DARK, bold=True)


def _s7_goldilocks(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "Smart Study Filter ($0.00)", "The \"Goldilocks\" Filter Kept Only High-Value Blanks", 7, accent=PURPLE)
    _add_text(
        s, 0.7, 1.5, 11.9, 0.5,
        "Our own untrained 1.5B AI graded 5,593 practice blanks locally in 8.6 minutes ($0 spent) to skip boring lines and impossible noise.",
        size=14, color=TEXT_BODY,
    )
    cols = [
        ("1,748", "Dropped: Too Easy", "Predictable boilerplate lines the AI already knows cold (surprise ≈ 0.0002).", TEXT_MUTED, WHITE),
        ("2,745", "Kept: Just Right!", "Real Godot 4 logic across 592 games — hard enough to learn, clear enough to solve.", EMERALD, EMERALD_BG),
        ("500", "Dropped: Pure Noise", "Unguessable custom names like 'signal Despawn(ref)' with zero context clues.", RED, RED_BG),
    ]
    cw, gap = 3.74, 0.35
    for i, (num, title, desc, col, bg) in enumerate(cols):
        x = 0.7 + i * (cw + gap)
        _add_rect(s, x, 2.35, cw, 2.95, bg, border_color=col, border_pt=2.0 if i == 1 else 1.2, rounded=True)
        _add_text(s, x + 0.3, 2.7, cw - 0.6, 0.75, num, size=40, color=col, bold=True)
        _add_text(s, x + 0.3, 3.55, cw - 0.6, 0.42, title, size=16, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.3, 4.05, cw - 0.6, 1.0, desc, size=12, color=TEXT_BODY, line_spacing=1.3)

    _add_rect(s, 0.7, 5.65, 11.93, 0.95, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
    _add_text(
        s, 0.98, 5.9, 11.3, 0.48,
        "Saved cleanly as a separate frozen dataset (v2.5) alongside v1 and v2 — plus 346 honest validation blanks from 65 unseen games.",
        size=13, color=TEXT_BODY,
    )


def _s8_tutors(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "Multi-Teacher Pack ($0.50)", "49 Triple-Checked Complete Godot 4 Scripts From Top Cloud Models", 8, accent=EMERALD)
    rows = [
        ("Local 14B & 32B Attempt", "14B took 69 seconds on one task and wrote 3 old Godot 3 bugs; 32B timed out on our 8 GB laptop GPU.", RED, RED_BG),
        ("Qwen4-Max First Pass", "Generated clean, idiomatic Godot 4 scripts covering movement, tweens, resources, signals & UI — 40 passed all 3 checks!", BLUE, BLUE_LIGHT),
        ("Claude Sonnet 5.6 Rescue", "Stepped in ONLY when Qwen4-Max failed — rescued 9 tough scripts and created 9 free Right-vs-Wrong contrast pairs!", EMERALD, EMERALD_BG),
    ]
    for i, (title, desc, col, bg) in enumerate(rows):
        y = 1.75 + i * 1.48
        _add_rect(s, 0.7, y, 11.93, 1.24, bg, border_color=col, border_pt=1.4, rounded=True)
        _add_text(s, 1.0, y + 0.18, 11.3, 0.38, title, size=16, color=TEXT_DARK, bold=True)
        _add_text(s, 1.0, y + 0.58, 11.3, 0.55, desc, size=12.5, color=TEXT_BODY, line_spacing=1.22)

    _add_rect(s, 0.7, 6.18, 11.93, 0.55, NAVY_DARK, rounded=True)
    _add_text(
        s, 0.95, 6.3, 11.4, 0.32,
        "Total cost: $0.5023   •   Result: 49 complete scripts (many 0.85–1.00 Veteran score) + 9 rescue pairs",
        size=12, color=RGBColor(0x34, 0xD3, 0x99), bold=True, align=PP_ALIGN.CENTER,
    )


def _s9_budget(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _chrome(s, "Discipline & Readiness", "Hardware Verified & Budget Protected for the Big 7B Finale", 9, accent=BLUE)
    items = [
        ("RTX 2000 Ada (8 GB)", "All 3 training stages smoke-tested cleanly on our laptop with zero memory crashes.", EMERALD),
        ("OpenRouter Spend", "$1.20 (5-giant exam) + $0.50 (49 tutor scripts) = $1.70 spent. ~$3.28 kept safe.", BLUE),
        ("Vast.ai Budget", "$25.00 completely untouched — reserved for the single proven 7B training run!", AMBER),
        ("Honest Audit Trail", "Word journal updated + every dataset version frozen side-by-side (0 overlap).", PURPLE),
    ]
    for i, (t, d, c) in enumerate(items):
        x = 0.7 + (i % 2) * 6.12
        y = 1.9 + (i // 2) * 2.25
        _add_rect(s, x, y, 5.8, 1.9, WHITE, border_color=c, border_pt=1.5, rounded=True)
        _add_rect(s, x, y, 0.14, 1.9, c)
        _add_text(s, x + 0.38, y + 0.32, 5.1, 0.42, t, size=18, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.38, y + 0.84, 5.1, 0.85, d, size=12.5, color=TEXT_BODY, line_spacing=1.3)


def _s10_summary(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s, NAVY_DARK)
    _add_rect(s, 0, 0, 13.333, 0.1, EMERALD)
    _add_pill(s, 0.75, 0.65, 2.75, 0.38, "MILESTONE 2 COMPLETE", EMERALD, WHITE, size=10)
    _add_text(s, 0.75, 1.25, 11.5, 0.75, "Measured, Debugged & Ready to Train", size=34, color=WHITE, bold=True)

    _add_rect(s, 0.75, 2.45, 11.83, 2.15, RGBColor(0x16, 0x3B, 0x6D), border_color=RGBColor(0x60, 0xA5, 0xFA), border_pt=1.4, rounded=True)
    _add_text(s, 1.08, 2.7, 5.0, 0.32, "30-SECOND SUMMARY TO EXPLAIN MILESTONE 2", size=10, color=RGBColor(0x93, 0xC5, 0xFD), bold=True)
    _add_text(
        s, 1.08, 3.12, 11.1, 1.25,
        "“We tested our untrained laptop AI (16% working scripts) and 5 frontier cloud models (88–100%) on the exact same Godot 4.7 exam for $1.20. "
        "Along the way, we caught a hidden bug that chopped off 43.6% of our practice answers, filtered 5,593 blanks down to the 2,745 best ones for free, "
        "and paid 50 cents for 49 triple-checked complete Godot 4 tutor scripts.”",
        size=14, color=WHITE, italic=True, line_spacing=1.35,
    )

    _add_pill(s, 0.75, 5.15, 2.6, 0.36, "UP NEXT  •  MILESTONE 3", AMBER, WHITE, size=9.5)
    _add_text(
        s, 0.75, 5.65, 11.8, 0.7,
        "Run our tiny laptop AI through the full balanced dataset overnight for $0 — and watch every single score jump.",
        size=16, color=RGBColor(0xCB, 0xD5, 0xE1),
    )


def build_presentation(out_path: Path = OUT_PPTX) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    for fn in (_s1_cover, _s2_roadmap, _s3_baseline, _s4_flagships, _s5_exam_proof, _s6_truncation, _s7_goldilocks, _s8_tutors, _s9_budget, _s10_summary):
        fn(prs)
    try:
        prs.save(str(out_path))
        return out_path
    except PermissionError:
        fb = out_path.with_name(f"{out_path.stem}_updated{out_path.suffix}")
        prs.save(str(fb))
        return fb


if __name__ == "__main__":
    p = build_presentation()
    print(f"Built 10-slide Milestone 2 presentation at {p}")
