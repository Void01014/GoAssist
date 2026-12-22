"""Build a clean, color-emphasized widescreen PowerPoint deck for GoAssist Data Milestone 1.

Usage:
    .venv\\Scripts\\python.exe -m ml.build_milestone1_deck
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_PPTX = ROOT_DIR / "GOASSIST_MILESTONE_1_PRESENTATION.pptx"

# Clean color palette (semantic emphasis)
NAVY_DARK = RGBColor(0x0F, 0x17, 0x2A)   # Cover & closing canvas
NAVY_MID = RGBColor(0x1E, 0x29, 0x3B)    # Dark cards
BLUE = RGBColor(0x25, 0x63, 0xEB)        # Primary / Milestone 1
BLUE_LIGHT = RGBColor(0xDB, 0xEA, 0xFE)  # Soft blue tint
EMERALD = RGBColor(0x05, 0x96, 0x69)     # Wins / verified / v2
EMERALD_BG = RGBColor(0xEC, 0xFD, 0xF5)  # Soft green tint
RED = RGBColor(0xDC, 0x26, 0x26)         # Old flaws / crashes caught
RED_BG = RGBColor(0xFE, 0xF2, 0xF2)      # Soft red tint
AMBER = RGBColor(0xD9, 0x77, 0x06)       # Highlights / insights / real catch
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)    # Soft amber tint
PURPLE = RGBColor(0x7C, 0x3A, 0xED)      # Secondary accent (playbook)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)    # Light content slide canvas
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)
TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)
TEXT_BODY = RGBColor(0x33, 0x41, 0x55)
TEXT_MUTED = RGBColor(0x64, 0x74, 0x8B)

FONT = "Segoe UI"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size: int = 14,
    color: RGBColor = TEXT_DARK,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def _add_pill(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    bg_color: RGBColor,
    text_color: RGBColor = WHITE,
    size: int = 10,
):
    shp = _add_rect(slide, left, top, width, height, bg_color, rounded=True)
    try:
        shp.adjustments[0] = 0.5
    except Exception:
        pass
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = text_color
    return shp


def _add_chrome(slide, kicker: str, title: str, slide_num: int, total: int = 10, accent: RGBColor = BLUE) -> None:
    """Clean top accent bar, kicker tag, title, and minimalist footer."""
    _set_bg(slide, BG_LIGHT)
    _add_rect(slide, 0, 0, 13.333, 0.08, accent)
    _add_text(slide, 0.7, 0.34, 6.0, 0.3, kicker.upper(), size=10, color=accent, bold=True)
    _add_text(slide, 0.7, 0.60, 11.9, 0.58, title, size=24, color=TEXT_DARK, bold=True)
    _add_rect(slide, 0.7, 1.24, 1.1, 0.05, accent)

    # Footer
    _add_rect(slide, 0.7, 7.02, 11.933, 0.012, BORDER)
    _add_text(
        slide,
        0.7,
        7.08,
        8.0,
        0.3,
        "GoAssist  •  5-Milestone Journey  •  Milestone 1: Exam & Clean Textbook",
        size=9,
        color=TEXT_MUTED,
    )
    _add_text(
        slide,
        11.2,
        7.08,
        1.43,
        0.3,
        f"{slide_num} / {total}",
        size=9,
        color=TEXT_MUTED,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )


def _build_slide_1_cover(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s, NAVY_DARK)

    # Subtle geometric accent strips on the left
    _add_rect(s, 0, 0, 0.22, 7.5, BLUE)
    _add_rect(s, 0.22, 0, 0.07, 7.5, EMERALD)
    # Decorative translucent-feel accent cards on far right
    _add_rect(s, 9.75, 1.1, 2.75, 1.5, NAVY_MID, border_color=BLUE, border_pt=1.5, rounded=True)
    _add_text(s, 9.95, 1.28, 2.35, 0.6, "20,992", size=34, color=WHITE, bold=True)
    _add_text(s, 9.95, 1.92, 2.35, 0.45, "Real Godot 4 scripts\nranked by quality", size=11, color=BLUE_LIGHT)

    _add_rect(s, 9.75, 2.9, 2.75, 1.5, NAVY_MID, border_color=EMERALD, border_pt=1.5, rounded=True)
    _add_text(s, 9.95, 3.08, 2.35, 0.6, "71 → 0", size=34, color=RGBColor(0x34, 0xD3, 0x99), bold=True)
    _add_text(s, 9.95, 3.72, 2.35, 0.45, "Backward answers caught\n& eliminated in v2", size=11, color=BLUE_LIGHT)

    _add_rect(s, 9.75, 4.7, 2.75, 1.5, NAVY_MID, border_color=AMBER, border_pt=1.5, rounded=True)
    _add_text(s, 9.95, 4.88, 2.35, 0.6, "33 / 33", size=34, color=RGBColor(0xFB, 0xBF, 0x24), bold=True)
    _add_text(s, 9.95, 5.52, 2.35, 0.45, "Automated health checks\npassed on real Godot 4.7", size=11, color=BLUE_LIGHT)

    # Main cover text
    _add_pill(s, 0.9, 1.55, 2.95, 0.42, "MILESTONE 1 OF 5   •   DONE", EMERALD, WHITE, size=10)
    _add_text(s, 0.9, 2.25, 8.2, 0.9, "GoAssist", size=54, color=WHITE, bold=True)
    _add_text(
        s,
        0.9,
        3.15,
        8.2,
        1.2,
        "Building the Automatic Exam\n& Upgrading the AI’s Textbook",
        size=32,
        color=RGBColor(0x93, 0xC5, 0xFD),
        bold=True,
        line_spacing=1.18,
    )
    _add_text(
        s,
        0.9,
        4.68,
        7.8,
        0.9,
        "How we created an honest, automated way to judge our Godot 4 AI assistant\n"
        "— and turned real open-source games into a clean, high-trust training pack.",
        size=15,
        color=RGBColor(0xCB, 0xD5, 0xE1),
        line_spacing=1.35,
    )
    _add_rect(s, 0.9, 6.08, 4.5, 0.03, BLUE)
    _add_text(
        s,
        0.9,
        6.25,
        7.8,
        0.4,
        "Projet Fil Rouge   •   Progress Deck Series   •   December 2026",
        size=11,
        color=TEXT_MUTED,
    )


def _build_slide_2_roadmap(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "The Big Picture", "Five Clear Milestones — From Clean Data to a Smart Assistant", 2, accent=BLUE)

    _add_text(
        s,
        0.7,
        1.52,
        11.9,
        0.55,
        "Instead of training blindly and hoping for the best, we broke the journey into 5 motivating checkpoints. Today we completed Milestone 1.",
        size=14,
        color=TEXT_BODY,
    )

    steps = [
        ("M1", "DONE", "Exam & Clean Textbook", "Build the automatic 3-check grader, rank 20,992 scripts, and create upgraded textbook v2.", EMERALD, EMERALD_BG, True),
        ("M2", "NEXT", "Baseline Score", "Turn on our laptop GPU and get the first honest score from the untrained AI.", BLUE, WHITE, False),
        ("M3", "PLANNED", "Laptop Bake-Off", "Train the small model on v1 vs. v2 and keep only what genuinely boosts scores.", TEXT_MUTED, WHITE, False),
        ("M4", "PLANNED", "Learn From Mistakes", "Let the AI test itself in Godot and learn from every real crash and clunky habit.", TEXT_MUTED, WHITE, False),
        ("M5", "FINAL", "Production AI Run", "Run the winning recipe on a rented cloud GPU (< $10 of $25 budget) & present results.", TEXT_MUTED, WHITE, False),
    ]

    # Connecting horizontal line
    _add_rect(s, 1.3, 3.05, 10.7, 0.06, BORDER)
    _add_rect(s, 1.3, 3.05, 2.35, 0.06, EMERALD)

    start_x = 0.7
    card_w = 2.22
    gap = 0.21
    for i, (code, badge, title, desc, color, bg, is_active) in enumerate(steps):
        x = start_x + i * (card_w + gap)
        border_c = color if is_active else (BLUE if i == 1 else BORDER)
        b_pt = 2.2 if is_active else (1.5 if i == 1 else 0.9)
        _add_rect(s, x, 3.5, card_w, 2.65, bg, border_color=border_c, border_pt=b_pt, rounded=True)

        # Circle marker on timeline
        circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + card_w / 2 - 0.34), Inches(2.74), Inches(0.68), Inches(0.68))
        circ.fill.solid()
        circ.fill.fore_color.rgb = color if is_active else (BLUE if i == 1 else WHITE)
        circ.line.color.rgb = color if is_active else (BLUE if i == 1 else BORDER)
        circ.line.width = Pt(2.0)
        tf = circ.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = code
        r.font.name = FONT
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = WHITE if (is_active or i == 1) else TEXT_DARK

        _add_pill(
            s,
            x + 0.52,
            3.72,
            1.18,
            0.3,
            badge,
            EMERALD if badge == "DONE" else (BLUE if badge == "NEXT" else BORDER),
            WHITE if badge in ("DONE", "NEXT") else TEXT_MUTED,
            size=9,
        )
        _add_text(s, x + 0.14, 4.18, card_w - 0.28, 0.55, title, size=14, color=TEXT_DARK, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, x + 0.14, 4.78, card_w - 0.28, 1.2, desc, size=11, color=TEXT_BODY, align=PP_ALIGN.CENTER, line_spacing=1.25)

    # Bottom highlighted note
    _add_rect(s, 0.7, 6.38, 11.93, 0.46, BLUE_LIGHT, border_color=BLUE, border_pt=0.75, rounded=True)
    _add_text(
        s,
        0.92,
        6.48,
        11.5,
        0.3,
        "Why this matters: Every milestone gives us tangible, verifiable progress — zero wasted cloud money and zero guesswork.",
        size=11,
        color=BLUE,
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def _build_slide_3_why(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Why Milestone 1 First?", "We Stopped Before Training — and Caught Hidden Problems Early", 3, accent=RED)

    # Left card: Danger of rushing
    _add_rect(s, 0.7, 1.7, 5.75, 4.7, RED_BG, border_color=RED, border_pt=1.5, rounded=True)
    _add_rect(s, 0.7, 1.7, 5.75, 0.62, RED)
    _add_text(s, 0.95, 1.83, 5.25, 0.36, "What Goes Wrong If You Train Blindly", size=15, color=WHITE, bold=True)

    bad_points = [
        ("Old AI habits stick around", "Even a large 14B model repeated outdated Godot 3 errors 3 times in a row during our live test."),
        ("Bad data teaches bad habits", "Our first draft textbook secretly had 71 backward answers — training on them would teach the AI the wrong thing."),
        ("No honest way to measure progress", "Without an automatic exam, you can't tell if a new model is smarter or just lucky."),
        ("Wasted budget", "Training on messy data burns hours and cloud credits before you realize the flaw."),
    ]
    y = 2.55
    for head, body in bad_points:
        _add_text(s, 1.0, y, 0.35, 0.35, "✕", size=14, color=RED, bold=True)
        _add_text(s, 1.38, y, 4.8, 0.28, head, size=13, color=TEXT_DARK, bold=True)
        _add_text(s, 1.38, y + 0.28, 4.8, 0.52, body, size=11, color=TEXT_BODY, line_spacing=1.2)
        y += 0.92

    # Right card: What we built instead
    _add_rect(s, 6.88, 1.7, 5.75, 4.7, EMERALD_BG, border_color=EMERALD, border_pt=1.5, rounded=True)
    _add_rect(s, 6.88, 1.7, 5.75, 0.62, EMERALD)
    _add_text(s, 7.13, 1.83, 5.25, 0.36, "Our Smart Approach (Zero Expert Needed)", size=15, color=WHITE, bold=True)

    good_points = [
        ("Let the real game engine be the judge", "Godot 4.7.2 itself tells us with 100% certainty if code is valid and runs — no guesswork."),
        ("Learn from proven open-source games", "We mined real, licensed projects and automatically promoted the cleanest, best-crafted code."),
        ("Keep both textbook versions side-by-side", "Old pack (v1) stays frozen so we can run a fair scientific before-vs-after comparison."),
        ("Save cloud budget for the winner", "We prove what works on our laptop first, then pay once for the final big model."),
    ]
    y = 2.55
    for head, body in good_points:
        _add_text(s, 7.18, y, 0.35, 0.35, "✓", size=15, color=EMERALD, bold=True)
        _add_text(s, 7.56, y, 4.8, 0.28, head, size=13, color=TEXT_DARK, bold=True)
        _add_text(s, 7.56, y + 0.28, 4.8, 0.52, body, size=11, color=TEXT_BODY, line_spacing=1.2)
        y += 0.92


def _build_slide_4_exam(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Deliverable #1", "The 3-Check Automatic Exam (No Human Grader Needed)", 4, accent=BLUE)

    pillars = [
        (
            "CHECK 1",
            "Does Godot Accept It?",
            BLUE,
            BLUE_LIGHT,
            "Checks for outdated Godot 3 habits and asks the real Godot 4.7.2 engine if the script is valid.",
            "We added 8 new outdated-command traps that AI models commonly confuse.",
        ),
        (
            "CHECK 2",
            "Does It Actually Run?",
            AMBER,
            AMBER_BG,
            "Secretly launches an invisible test game, presses movement controls, and watches for crashes and real movement.",
            "Big catch: Godot returns 'OK' even during mid-game crashes — we fixed our grader to read the real error log.",
        ),
        (
            "CHECK 3",
            "Built Like a Pro?",
            EMERALD,
            EMERALD_BG,
            "Scores whether the answer uses smart, built-in Godot tools instead of clumsy beginner workarounds.",
            "Rewards clean structure so our assistant doesn't write brittle spaghetti code.",
        ),
    ]

    w = 3.74
    gap = 0.355
    for i, (tag, title, accent, soft_bg, desc, highlight) in enumerate(pillars):
        x = 0.7 + i * (w + gap)
        _add_rect(s, x, 1.68, w, 3.65, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
        _add_rect(s, x, 1.68, w, 0.12, accent)
        _add_pill(s, x + 0.25, 1.98, 1.15, 0.32, tag, accent, WHITE, size=10)
        _add_text(s, x + 0.25, 2.48, w - 0.5, 0.5, title, size=18, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.25, 3.05, w - 0.5, 1.05, desc, size=12.5, color=TEXT_BODY, line_spacing=1.28)
        _add_rect(s, x + 0.22, 4.18, w - 0.44, 0.92, soft_bg, rounded=True)
        _add_text(s, x + 0.34, 4.28, w - 0.68, 0.75, highlight, size=10.5, color=TEXT_DARK, bold=True, line_spacing=1.22)

    # Bottom scoreboard strip
    _add_rect(s, 0.7, 5.62, 11.93, 1.1, NAVY_DARK, rounded=True)
    stats = [
        ("25", "Coding Challenges", RGBColor(0x60, 0xA5, 0xFA)),
        ("10", "Real Scene-Editing Tasks", RGBColor(0x34, 0xD3, 0x99)),
        ("20", "Everyday-Phrase Lookups", RGBColor(0xFB, 0xBF, 0x24)),
        ("0%", "Exam-to-Practice Overlap", RGBColor(0xA7, 0x8B, 0xFA)),
    ]
    sw = 2.98
    for i, (num, label, col) in enumerate(stats):
        sx = 0.7 + i * sw
        if i > 0:
            _add_rect(s, sx, 5.82, 0.015, 0.7, RGBColor(0x33, 0x41, 0x55))
        _add_text(s, sx + 0.1, 5.76, sw - 0.2, 0.52, num, size=29, color=col, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, sx + 0.1, 6.29, sw - 0.2, 0.32, label, size=11, color=RGBColor(0xE2, 0xE8, 0xF0), align=PP_ALIGN.CENTER)


def _build_slide_5_ranking(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Deliverable #2", "Grading 20,992 Real Godot 4 Scripts Automatically", 5, accent=EMERALD)

    _add_text(
        s,
        0.7,
        1.44,
        6.7,
        0.72,
        "Not all open-source scripts teach good habits. We ranked every script using official Godot best-practice rules so the AI learns most from the strongest examples.",
        size=12,
        color=TEXT_BODY,
        line_spacing=1.22,
    )

    # Left: Native column/bar chart
    chart_data = CategoryChartData()
    chart_data.categories = ["Strong / Pro\n(50.2%)", "Solid Everyday\n(34.8%)", "Basic / Rough\n(15.0%)"]
    chart_data.add_series("Scripts", (10533, 7312, 3147))

    chart_frame = s.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.65),
        Inches(2.25),
        Inches(6.55),
        Inches(4.35),
        chart_data,
    )
    chart = chart_frame.chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = "Quality Ranking of 20,992 Open-Source Scripts"
    chart.chart_title.text_frame.paragraphs[0].font.name = FONT
    chart.chart_title.text_frame.paragraphs[0].font.size = Pt(13)
    chart.chart_title.text_frame.paragraphs[0].font.bold = True
    chart.chart_title.text_frame.paragraphs[0].font.color.rgb = TEXT_DARK

    plot = chart.plots[0]
    plot.gap_width = 75
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.number_format = "#,##0"
    dl.font.name = FONT
    dl.font.size = Pt(12)
    dl.font.bold = True
    dl.font.color.rgb = TEXT_DARK

    series = plot.series[0]
    for pt_idx, bar_color in enumerate((EMERALD, BLUE, AMBER)):
        pt = series.points[pt_idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = bar_color

    val_axis = chart.value_axis
    val_axis.has_major_gridlines = True
    val_axis.major_gridlines.format.line.color.rgb = BORDER
    val_axis.tick_labels.font.size = Pt(9.5)
    val_axis.tick_labels.font.color.rgb = TEXT_MUTED
    cat_axis = chart.category_axis
    cat_axis.tick_labels.font.name = FONT
    cat_axis.tick_labels.font.size = Pt(11)
    cat_axis.tick_labels.font.bold = True
    cat_axis.tick_labels.font.color.rgb = TEXT_DARK

    # Right: 5 Beginner Mistakes panel
    _add_rect(s, 7.55, 1.65, 5.08, 4.95, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
    _add_rect(s, 7.55, 1.65, 5.08, 0.56, AMBER)
    _add_text(s, 7.8, 1.77, 4.6, 0.34, "5 Classic Beginner Habits Now Flagged", size=14, color=WHITE, bold=True)

    habits = [
        ("1", "Physics in the wrong loop", "Causes jittery movement that changes speed on different PCs."),
        ("2", "Fragile distant links", "Hardcoded parent paths break the moment you reorganize a scene."),
        ("3", "Raw keyboard checks", "Hardcoding keys stops players from rebinding controls or using gamepads."),
        ("4", "Stretching hitboxes", "Scaling collision boxes directly causes unpredictable bounce/clip bugs."),
        ("5", "Manual stopwatches", "Hand-built frame counters instead of Godot’s clean built-in timers & animations."),
    ]
    hy = 2.42
    for num, head, desc in habits:
        badge = _add_rect(s, 7.8, hy + 0.04, 0.36, 0.36, AMBER_BG, border_color=AMBER, border_pt=1.0, rounded=True)
        btf = badge.text_frame
        btf.vertical_anchor = MSO_ANCHOR.MIDDLE
        bp = btf.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        br = bp.add_run()
        br.text = num
        br.font.name = FONT
        br.font.size = Pt(11)
        br.font.bold = True
        br.font.color.rgb = AMBER

        _add_text(s, 8.28, hy, 4.1, 0.28, head, size=12.5, color=TEXT_DARK, bold=True)
        _add_text(s, 8.28, hy + 0.27, 4.1, 0.45, desc, size=10.5, color=TEXT_BODY, line_spacing=1.18)
        hy += 0.81


def _build_slide_6_audit(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Deliverable #3  •  Honest Audit", "What We Caught in Old Textbook (v1) vs. New Pack (v2)", 6, accent=RED)

    cards = [
        ("71", "0", "Backward Answers Eliminated", "Old v1 sometimes taught the exact opposite of what was asked (e.g., 'flip horizontally' labeled 'don't flip').", RED, EMERALD),
        ("17", "0", "Cut-Off Blanks Fixed", "First 4,000 old blanks chopped code awkwardly mid-sentence. Now every blank is a clean, complete block.", RED, EMERALD),
        ("1.9", "14.3", "Avg. Items per Game Scene", "Replaced tiny toy scenes with real multi-object scenes mined from 220 genuine Godot 4 projects.", AMBER, BLUE),
        ("81", "53", "Median Lines per Fix Task", "Trimmed bloated copy-paste repair tasks by 35% so the AI focuses directly on the actual mistake.", TEXT_MUTED, EMERALD),
    ]

    positions = [(0.7, 1.68), (6.8, 1.68), (0.7, 3.85), (6.8, 3.85)]
    cw, ch = 5.83, 1.92
    for (x, y), (old_val, new_val, label, note, old_col, new_col) in zip(positions, cards, strict=True):
        _add_rect(s, x, y, cw, ch, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
        _add_rect(s, x, y, 0.12, ch, new_col)
        # Old -> New hero numbers
        _add_text(s, x + 0.34, y + 0.24, 1.35, 0.65, old_val, size=34, color=old_col, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, x + 1.62, y + 0.34, 0.55, 0.5, "→", size=24, color=TEXT_MUTED, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, x + 2.1, y + 0.24, 1.35, 0.65, new_val, size=34, color=new_col, bold=True, align=PP_ALIGN.CENTER)
        _add_pill(s, x + 0.52, y + 0.9, 0.98, 0.24, "OLD v1", BORDER, TEXT_MUTED, size=8)
        _add_pill(s, x + 2.28, y + 0.9, 0.98, 0.24, "NEW v2", new_col, WHITE, size=8)

        _add_text(s, x + 3.58, y + 0.25, 2.08, 0.5, label, size=13, color=TEXT_DARK, bold=True, line_spacing=1.12)
        _add_text(s, x + 3.58, y + 0.78, 2.08, 0.95, note, size=10.2, color=TEXT_BODY, line_spacing=1.2)

    # Frozen v1 callout banner
    _add_rect(s, 0.7, 6.04, 11.93, 0.74, BLUE_LIGHT, border_color=BLUE, border_pt=1.2, rounded=True)
    _add_text(
        s,
        0.95,
        6.18,
        11.4,
        0.48,
        "Scientific Fairness Rule: We kept the old pack (v1) completely frozen and untouched. "
        "In Milestone 3, we’ll train on BOTH using the exact same exam projects (zero overlap) to prove how much v2 helps.",
        size=12,
        color=RGBColor(0x1E, 0x3A, 0x8A),
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def _build_slide_7_taste(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Deliverable #3  •  New Capabilities", "Teaching Good Game-Dev Taste — Not Just Syntax", 7, accent=EMERALD)

    chart_data = CategoryChartData()
    chart_data.categories = [
        "Rewrite Clumsy\nto Clean",
        "Pick Pro Over\nClumsy Version",
        "Spot Bad\nDesign Habits",
        "Real Game Scene\nBlueprints",
    ]
    chart_data.add_series("Old Pack (v1)", (0, 0, 0, 0))
    chart_data.add_series("New Pack (v2)", (505, 505, 440, 202))

    cf = s.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.65),
        Inches(1.75),
        Inches(7.35),
        Inches(4.85),
        chart_data,
    )
    chart = cf.chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.TOP
    chart.legend.include_in_layout = False
    chart.legend.font.name = FONT
    chart.legend.font.size = Pt(11)
    chart.has_title = True
    chart.chart_title.text_frame.text = "New High-Value Practice Exercises Added in v2"
    chart.chart_title.text_frame.paragraphs[0].font.name = FONT
    chart.chart_title.text_frame.paragraphs[0].font.size = Pt(13)
    chart.chart_title.text_frame.paragraphs[0].font.bold = True
    chart.chart_title.text_frame.paragraphs[0].font.color.rgb = TEXT_DARK

    plot = chart.plots[0]
    plot.gap_width = 90
    plot.overlap = -15
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.name = FONT
    dl.font.size = Pt(11)
    dl.font.bold = True

    s_old = plot.series[0]
    s_old.format.fill.solid()
    s_old.format.fill.fore_color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    s_new = plot.series[1]
    s_new.format.fill.solid()
    s_new.format.fill.fore_color.rgb = EMERALD

    chart.value_axis.maximum_scale = 600
    chart.value_axis.major_gridlines.format.line.color.rgb = BORDER
    chart.value_axis.tick_labels.font.size = Pt(9.5)
    chart.category_axis.tick_labels.font.name = FONT
    chart.category_axis.tick_labels.font.size = Pt(10.5)
    chart.category_axis.tick_labels.font.bold = True
    chart.category_axis.tick_labels.font.color.rgb = TEXT_DARK

    # Right explanation panel
    _add_rect(s, 8.35, 1.75, 4.28, 4.85, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
    _add_rect(s, 8.35, 1.75, 4.28, 0.56, EMERALD)
    _add_text(s, 8.6, 1.87, 3.8, 0.34, "Why These Matter So Much", size=14, color=WHITE, bold=True)

    notes = [
        ("Beyond 'does it work?'", "Any generic AI can brute-force working code. These new exercises teach Godot’s smarter shortcuts."),
        ("Side-by-side judgment", "505 paired examples show the AI two working versions and train it to strongly prefer the clean one."),
        ("A sharper reviewer", "440 review exercises teach our assistant to catch messy architecture — not only crashes."),
        ("Real game structure", "202 real multi-object scenes teach how actual Godot developers organize players, enemies, and UI."),
    ]
    ny = 2.52
    for head, body in notes:
        _add_rect(s, 8.6, ny + 0.08, 0.1, 0.62, EMERALD)
        _add_text(s, 8.82, ny, 3.55, 0.28, head, size=12.5, color=TEXT_DARK, bold=True)
        _add_text(s, 8.82, ny + 0.28, 3.55, 0.55, body, size=10.5, color=TEXT_BODY, line_spacing=1.2)
        ny += 1.0


def _build_slide_8_cookbook(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Deliverable #4", "The Godot Veteran Playbook — Added to Our Reference Shelf", 8, accent=PURPLE)

    tricks = [
        ("Talk Cleanly Between Objects", "Parents configure children; children send signals upward instead of fragile paths.", BLUE),
        ("Right Tool for Timing", "Use quick animations for flashes, Timers for repeats, and animation tracks for cutscenes.", EMERALD),
        ("Reusable Data Assets", "Store weapon/enemy stats in clean editable templates instead of messy loose lists.", PURPLE),
        ("Small Building Blocks", "Combine reusable child pieces (health, hitbox, hurtbox) instead of giant mega-scripts.", AMBER),
        ("Proper Game Controls", "Use action maps instead of hardcoded keys so controllers and rebinding work automatically.", BLUE),
        ("Smooth & Safe Physics", "Keep movement on the steady physics tick and apply risky edits safely after collisions.", EMERALD),
        ("Modern Map Layers", "Use Godot 4.3’s new standalone tile layers instead of the outdated legacy map object.", PURPLE),
        ("Resize Shapes Properly", "Adjust the collider’s true size instead of stretching the box and breaking physics math.", RED),
    ]

    # 2x4 grid on left (8.6" wide)
    cw, ch = 4.15, 1.08
    gx, gy = 0.25, 0.2
    for idx, (title, desc, col) in enumerate(tricks):
        r, c = divmod(idx, 2)
        x = 0.7 + c * (cw + gx)
        y = 1.68 + r * (ch + gy)
        _add_rect(s, x, y, cw, ch, WHITE, border_color=BORDER, border_pt=0.9, rounded=True)
        _add_rect(s, x, y, 0.1, ch, col)
        _add_text(s, x + 0.24, y + 0.14, cw - 0.36, 0.3, title, size=12.5, color=TEXT_DARK, bold=True)
        _add_text(s, x + 0.24, y + 0.44, cw - 0.36, 0.54, desc, size=10, color=TEXT_BODY, line_spacing=1.18)

    # Right hero score card
    _add_rect(s, 9.6, 1.68, 3.03, 4.92, NAVY_DARK, rounded=True)
    _add_pill(s, 10.12, 2.02, 2.0, 0.32, "REFERENCE TEST", PURPLE, WHITE, size=9.5)
    _add_text(s, 9.75, 2.6, 2.73, 0.85, "100%", size=50, color=RGBColor(0x34, 0xD3, 0x99), bold=True, align=PP_ALIGN.CENTER)
    _add_text(
        s,
        9.85,
        3.52,
        2.53,
        0.7,
        "Found the exact right\nreference page on all\n20 out of 20 questions",
        size=12,
        color=WHITE,
        align=PP_ALIGN.CENTER,
        line_spacing=1.25,
    )
    _add_rect(s, 10.15, 4.48, 1.93, 0.025, RGBColor(0x47, 0x55, 0x69))
    _add_text(s, 9.85, 4.7, 2.53, 0.35, "19 Official Guides", size=14, color=RGBColor(0x93, 0xC5, 0xFD), bold=True, align=PP_ALIGN.CENTER)
    _add_text(s, 9.85, 5.08, 2.53, 0.35, "87 Searchable Sections", size=14, color=RGBColor(0xC4, 0xB5, 0xFD), bold=True, align=PP_ALIGN.CENTER)
    _add_text(s, 9.85, 5.56, 2.53, 0.7, "Instant help for the AI\nbefore writing a single line", size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1), align=PP_ALIGN.CENTER)


def _build_slide_9_verification(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _add_chrome(s, "Proof It Works", "Everything in Milestone 1 Passed Independent Verification", 9, accent=EMERALD)

    kpis = [
        ("33 / 33", "Automated Health Checks", "Full test suite green — including live invisible Godot 4.7.2 movement & crash tests.", EMERALD),
        ("0", "Code Lint Warnings", "Clean, organized, maintainable codebase checked automatically end-to-end.", BLUE),
        ("220", "Real Game Scenes Parsed", "Converted real Godot 4 scene files into safe structured blueprints without touching raw text.", PURPLE),
        ("100%", "Top-5 Property Lookup", "Everyday phrases like 'make it bouncy' map accurately to exact Godot settings.", AMBER),
    ]

    kw, kh = 2.78, 2.55
    kgap = 0.27
    for i, (num, title, desc, col) in enumerate(kpis):
        x = 0.7 + i * (kw + kgap)
        _add_rect(s, x, 1.78, kw, kh, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
        _add_rect(s, x, 1.78, kw, 0.12, col)
        _add_text(s, x + 0.18, 2.08, kw - 0.36, 0.65, num, size=36, color=col, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, x + 0.18, 2.78, kw - 0.36, 0.4, title, size=13, color=TEXT_DARK, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, x + 0.2, 3.22, kw - 0.4, 0.9, desc, size=10.5, color=TEXT_BODY, align=PP_ALIGN.CENTER, line_spacing=1.22)

    # Tangible artifacts delivered
    _add_rect(s, 0.7, 4.72, 11.93, 1.95, WHITE, border_color=BORDER, border_pt=1.0, rounded=True)
    _add_rect(s, 0.7, 4.72, 11.93, 0.48, NAVY_MID)
    _add_text(s, 0.95, 4.82, 10.0, 0.3, "Tangible Deliverables You Can Open & Show Today", size=13, color=WHITE, bold=True)

    items = [
        ("Word Engineering Journal", "GOASSIST_ENGINEERING_JOURNAL.docx — full story of ideas, failures, catches, and wins."),
        ("This Milestone 1 Deck", "GOASSIST_MILESTONE_1_PRESENTATION.pptx — first of our 5-milestone progress presentations."),
        ("Side-by-Side Audit Report", "Automated comparison proving v2 fixed 71 backward answers, 17 broken blanks & tiny scenes."),
        ("v1 & v2 Practice Packs", "Ready on disk for our fair laptop experiment in Milestones 2 & 3 — zero extra scraping needed."),
    ]
    ix_w = 2.72
    for i, (ititle, idesc) in enumerate(items):
        ix = 0.95 + i * 2.91
        _add_text(s, ix, 5.36, ix_w, 0.32, f"●  {ititle}", size=11.5, color=BLUE, bold=True)
        _add_text(s, ix, 5.72, ix_w, 0.78, idesc, size=10, color=TEXT_BODY, line_spacing=1.22)


def _build_slide_10_next(prs: Presentation) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s, NAVY_DARK)
    _add_rect(s, 0, 0, 13.333, 0.1, BLUE)

    _add_pill(s, 0.75, 0.65, 2.55, 0.38, "UP NEXT  •  MILESTONE 2", BLUE, WHITE, size=10)
    _add_text(s, 0.75, 1.2, 11.5, 0.75, "Ready to Put Our New Exam to Work", size=32, color=WHITE, bold=True)

    next_cards = [
        ("1", "Activate Laptop GPU", "Set up the training engine on our RTX 2000 Ada (8 GB) — completely free locally.", BLUE),
        ("2", "First Honest Baseline", "Test the untrained AI on all 3 checks so we have real 'before' numbers on the board.", AMBER),
        ("3", "Smart Smoke Test", "Run a quick 10-step practice training check to confirm zero memory crashes before scaling.", EMERALD),
    ]
    nw = 3.74
    ngap = 0.35
    for i, (num, title, desc, col) in enumerate(next_cards):
        x = 0.75 + i * (nw + ngap)
        _add_rect(s, x, 2.35, nw, 2.15, NAVY_MID, border_color=col, border_pt=1.5, rounded=True)
        _add_text(s, x + 0.28, 2.55, 0.6, 0.55, f"0{num}", size=24, color=col, bold=True)
        _add_text(s, x + 0.28, 3.12, nw - 0.56, 0.4, title, size=16, color=WHITE, bold=True)
        _add_text(s, x + 0.28, 3.56, nw - 0.56, 0.75, desc, size=12, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.25)

    # 30-second pitch quote box
    _add_rect(s, 0.75, 4.95, 11.83, 1.65, RGBColor(0x16, 0x3B, 0x6D), border_color=RGBColor(0x60, 0xA5, 0xFA), border_pt=1.2, rounded=True)
    _add_text(s, 1.05, 5.15, 4.5, 0.3, "30-SECOND SUMMARY TO EXPLAIN MILESTONE 1", size=9.5, color=RGBColor(0x93, 0xC5, 0xFD), bold=True)
    _add_text(
        s,
        1.05,
        5.48,
        11.2,
        0.95,
        "“Before training our AI, we built an automatic exam that runs its code inside a real hidden Godot game to catch crashes and lazy habits. "
        "We audited our old training data, caught 71 backward answers and unrealistically tiny scenes, and built a clean upgrade from 220 real scenes "
        "and 20,992 ranked open-source scripts — keeping both versions side-by-side so we can prove scientifically what works.”",
        size=13.5,
        color=WHITE,
        italic=True,
        line_spacing=1.32,
    )

    _add_text(s, 0.75, 6.9, 11.8, 0.3, "GoAssist Progress Deck Series  •  Milestone 1 Complete  •  Milestones 2–5 Coming Next", size=9.5, color=TEXT_MUTED, align=PP_ALIGN.CENTER)


def build_presentation(out_path: Path = OUT_PPTX) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    _build_slide_1_cover(prs)
    _build_slide_2_roadmap(prs)
    _build_slide_3_why(prs)
    _build_slide_4_exam(prs)
    _build_slide_5_ranking(prs)
    _build_slide_6_audit(prs)
    _build_slide_7_taste(prs)
    _build_slide_8_cookbook(prs)
    _build_slide_9_verification(prs)
    _build_slide_10_next(prs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        prs.save(str(out_path))
        return out_path
    except PermissionError:
        fallback = out_path.with_name(f"{out_path.stem}_updated{out_path.suffix}")
        prs.save(str(fallback))
        print(f"Notice: {out_path.name} is open/locked; saved updated copy to {fallback}")
        return fallback


def main() -> None:
    saved = build_presentation(OUT_PPTX)
    print(f"Built 10-slide Milestone 1 presentation at {saved}")


if __name__ == "__main__":
    main()
