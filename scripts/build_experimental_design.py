"""Build the standalone experimental-design SVG and its vector PDF conversion.

This is a presentation-only view of the frozen protocol.  It reads no learner
records, modifies no benchmark result, and does not launch experiments.
"""

from __future__ import annotations

from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1640, 1045
INK = "#24374A"
BLUE = "#315E85"
TEAL = "#227E7B"
AMBER = "#A76B2E"
MUTED = "#53687A"
PALE_BLUE = "#EFF4F9"
PALE_TEAL = "#F0F8F6"
PALE_AMBER = "#FBF5EC"
LINE = "#D3DDE4"


def build() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "svg.fonttype": "path",
            "svg.hashsalt": "summit-experimental-design",
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    text_nodes = []
    box_bounds = []

    def text(x, y, value, size=14, color=INK, weight="normal", align="left"):
        artist = ax.text(
            x, y, value, fontsize=size, color=color, fontweight=weight,
            ha=align, va="top", linespacing=1.4, zorder=5,
        )
        text_nodes.append((artist, x, y))
        return artist

    def box(x, y, w, h, fill="white", stroke=LINE, radius=12, lw=1.3,
            dashed=False, zorder=3):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=lw, edgecolor=stroke, facecolor=fill,
            linestyle=(0, (5, 4)) if dashed else "solid", zorder=zorder,
        )
        ax.add_patch(patch)
        box_bounds.append((x, y, w, h))

    def line(x1, y1, x2, y2, color=LINE, lw=1):
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, zorder=4)

    def edge(points, color=TEAL, dashed=False, lw=1.8):
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        ax.add_patch(FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=15,
            linewidth=lw, color=color, fill=True,
            linestyle=(0, (5, 4)) if dashed else "solid",
            joinstyle="round", zorder=2,
        ))

    # Connections are drawn beneath all nodes, with the private holdout routed
    # around the entire generation and development area.
    edge([(205, 417), (205, 445)], BLUE)
    edge([(205, 570), (205, 635)], BLUE)
    edge([(40, 507), (20, 507), (20, 884), (40, 884)], BLUE)
    edge([(370, 675), (397, 675), (397, 353), (430, 353)], TEAL)
    edge([(370, 675), (397, 675), (397, 735), (430, 735)], AMBER)
    edge([(370, 675), (397, 675), (397, 884), (430, 884)], BLUE)
    # A bracket spans all four tiers; the second arrow begins at S4 only.
    line(733, 192, 738, 192, TEAL, 1.4)
    line(738, 192, 738, 544, TEAL, 1.4)
    line(733, 544, 738, 544, TEAL, 1.4)
    edge([(738, 230), (765, 230)], TEAL)
    edge([(585, 551), (585, 562), (752, 562), (752, 491), (765, 491)], TEAL)
    line(1182, 230, 1182, 735, MUTED, 1.8)
    edge([(1125, 230), (1182, 230)], TEAL)
    edge([(1125, 422), (1182, 422)], TEAL)
    edge([(1145, 735), (1182, 735)], AMBER)
    edge([(1182, 247), (1225, 247)], MUTED)
    edge([(1400, 450), (1400, 505)], TEAL)
    edge([(1145, 884), (1200, 884), (1200, 744), (1225, 744)], BLUE)
    edge([(205, 928), (205, 1015), (1614, 1015), (1614, 652), (1575, 652)], BLUE, lw=2)

    # Stage labels, not an embedded overall figure title.
    text(40, 32, "01  INSTITUTIONAL TASKS", 16, BLUE, "bold")
    text(430, 32, "02  CONTROLLED GENERATION", 16, TEAL, "bold")
    text(1225, 32, "03  DEVELOPMENT + TEST", 16, BLUE, "bold")
    line(40, 77, 370, 77, BLUE, 1.7)
    line(430, 77, 1145, 77, TEAL, 1.7)
    line(1225, 77, 1575, 77, BLUE, 1.7)

    # Institutional tasks: no implication that all three have a strict landmark.
    box(40, 110, 330, 307, PALE_BLUE, "#B8CBDC")
    text(60, 128, "Three binary learner-risk tasks", 12.5, BLUE, "bold")
    text(60, 170, "UCI Student Performance", 13.5, INK, "bold")
    text(60, 198, "Early attributes → final grade < 10\nNot a strict landmark", 11.4)
    line(60, 250, 350, 250)
    text(60, 265, "OULAD", 13.5, INK, "bold")
    text(60, 293, "Day 56 → later Fail / Withdrawn\nOnly learners still enrolled", 11.4)
    line(60, 342, 350, 342)
    text(60, 355, "HarvardX MOOC", 13.5, INK, "bold")
    text(60, 385, "Registration → day-28 inactivity proxy", 11.1)

    box(40, 445, 330, 125, "white", BLUE, lw=1.6)
    text(60, 464, "Learner-group-disjoint split", 13.5, BLUE, "bold")
    text(60, 501, "70% training / 30% protected test", 12.3)
    text(60, 534, "Replicates 0, 1, 2; named RNG streams", 11.0)

    box(40, 635, 330, 80, PALE_BLUE, BLUE)
    text(205, 651, "Training partition", 16, BLUE, "bold", "center")
    text(205, 685, "Only source of released summaries", 11.8, align="center")

    box(40, 840, 330, 88, PALE_BLUE, BLUE, lw=1.7)
    text(205, 857, "Protected real holdout", 16, BLUE, "bold", "center")
    text(205, 892, "Never used for synthesis or selection", 11.6, align="center")

    # Aggregate-only arm: one family of Cards, two controlled comparisons.
    box(430, 110, 715, 528, PALE_TEAL, "#9BC4BE", lw=1.5, zorder=1)
    text(450, 129, "AGGREGATE-ONLY ACCESS  /  TRAINING-ONLY SUMMARY CARDS", 12.0, TEAL, "bold")
    text(450, 154, "One global configuration frozen after auxiliary calibration", 10.8, MUTED)

    tiers = [
        ("S1", "Cohort profile", "Target counts; one-way counts;\nglobal numeric summaries"),
        ("S2", "Categorical links", "+ categorical feature × outcome"),
        ("S3", "Quantitative links", "+ numeric moments by outcome"),
        ("S4", "Selected intersections", "+ intersections × outcome"),
    ]
    heights = [104, 80, 80, 80]
    tier_y = 180
    for (tier, label, detail), h in zip(tiers, heights, strict=True):
        box(445, tier_y, 280, h, "white", "#BDDACF", radius=8)
        box(455, tier_y + 12, 39, 30, TEAL, TEAL, radius=6)
        text(474.5, tier_y + 15, tier, 12.5, "white", "bold", "center")
        text(505, tier_y + 14, label, 12.2, TEAL, "bold")
        text(457, tier_y + 52, detail, 10.7)
        tier_y += h + 9

    box(765, 180, 360, 100, "white", TEAL)
    text(785, 198, "Information ladder", 15, TEAL, "bold")
    text(785, 237, "SUMMIT with S1 → S2 → S3 → S4", 14)

    box(765, 323, 360, 209, "white", TEAL)
    text(785, 341, "Identical S4 Card", 15, TEAL, "bold")
    text(785, 379, "Six local compilers (including SUMMIT)", 11.7)
    line(785, 411, 1105, 411)
    text(785, 426, "ChatGPT (GPT-5.6 xhigh)", 13)
    text(785, 459, "DeepSeek (v4 pro)", 13)
    text(785, 492, "Grok (4.6 expert)", 13)

    box(445, 574, 680, 44, "#E3F0EB", "#B4D1C8", radius=7, dashed=True)
    text(460, 585, "S3 control: same compiler, numeric evidence on / off  ·  OULAD + MOOC",
         12.1, TEAL)

    # Contextual row-access comparisons are not portrayed as external compilers.
    box(430, 684, 715, 102, PALE_AMBER, "#D8B98D")
    text(450, 702, "INSTITUTIONAL ROW-TRAINED GENERATORS", 12.7, AMBER, "bold")
    text(450, 738, "CTGAN · TVAE  (300 epochs)       TabDDPM  (5,000 updates)", 14)

    box(430, 840, 715, 88, PALE_BLUE, "#B8CBDC")
    text(450, 857, "REAL-TRAINED REFERENCE", 12.7, BLUE, "bold")
    text(450, 893, "Same model families, trained on real institutional training data", 13.6)

    # Development receives only synthetic cohorts. Pipeline choice does not use
    # a real validation set or a metric computed on the protected real holdout.
    box(1225, 110, 350, 340, PALE_TEAL, TEAL, lw=1.5)
    text(1245, 130, "Synthetic-only development", 13.9, TEAL, "bold")
    text(1245, 177, "Cohort validation", 13.5, INK, "bold")
    text(1245, 208, r"$n_{\rm syn}=n_{\rm train}$", 15)
    text(1245, 241, "Schema · support · bounds · label checks", 11.4)
    line(1245, 278, 1555, 278)
    text(1245, 297, "Shared pipelines", 13.5, INK, "bold")
    text(1245, 329, "LR · MLP · LightGBM", 14)
    text(1245, 375, "12 prespecified candidates", 13.5, INK, "bold")
    text(1245, 408, "Synthetic-only, three-fold CV selection", 11.6)

    box(1225, 505, 350, 281, PALE_BLUE, BLUE, lw=1.7)
    text(1245, 525, "Protected real evaluation", 15, BLUE, "bold")
    text(1245, 563, "Synthetic-trained vs Real-trained", 12.7)
    line(1245, 599, 1555, 599)
    text(1245, 618, "Risk ranking + review capacity", 12.6, INK, "bold")
    text(1245, 649, "AUROC / AUPRC · top-10% / 20%", 12.7)
    text(1245, 691, "Pipeline-selection regret", 13.2, INK, "bold")
    text(1245, 735, "Subgroup / audit diagnostics", 13.2, INK, "bold")

    box(1225, 840, 350, 130, "white", "#AABAC6")
    text(1245, 858, "Parallel diagnostics", 14, INK, "bold")
    text(1245, 894, "Fidelity + coverage · runtime", 12.8)
    text(1245, 929, "Card attacks ≠ synthetic-cohort attacks", 11.4)

    # Fail on a text block crossing its enclosing node, rather than relying only
    # on the final visual inspection.  Header text outside boxes is intentional.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    overflow = []
    for artist, anchor_x, anchor_y in text_nodes:
        owners = [bounds for bounds in box_bounds
                  if bounds[0] <= anchor_x <= bounds[0] + bounds[2]
                  and bounds[1] <= anchor_y <= bounds[1] + bounds[3]]
        if not owners:
            continue
        x, y, width, height = min(owners, key=lambda bounds: bounds[2] * bounds[3])
        bounds = artist.get_window_extent(renderer)
        if (bounds.x0 < x + 2 or bounds.x1 > x + width - 2
                or HEIGHT - bounds.y1 < y + 2
                or HEIGHT - bounds.y0 > y + height - 2):
            overflow.append(artist.get_text())
    if overflow:
        raise RuntimeError(f"Text exceeds diagram nodes: {overflow!r}")

    # Save paths rather than rasterizing glyphs, then convert *that SVG* to PDF.
    svg_path = ROOT / "experimental_design.svg"
    pdf_path = ROOT / "experimental_design.pdf"
    fig.savefig(svg_path, format="svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    with fitz.open(svg_path) as svg_document:
        vector_pdf = svg_document.convert_to_pdf()
    with fitz.open("pdf", vector_pdf) as pdf_document:
        pdf_document.set_metadata(
            {"title": "SUMMIT experimental design", "author": "", "subject":
             "Frozen reporting protocol; scientific vector workflow"}
        )
        pdf_document.save(pdf_path, garbage=4, deflate=True)
        if len(pdf_document) != 1 or pdf_document[0].get_images():
            raise RuntimeError("Expected one vector-only PDF page without raster images.")
    print(f"Wrote {svg_path.name} and {pdf_path.name} (one page; no raster images).")


if __name__ == "__main__":
    build()
