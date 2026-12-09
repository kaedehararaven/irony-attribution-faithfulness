"""Render the final study overview in SVG, PDF, and 300 DPI PNG."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DEFAULT_OUT = Path(__file__).resolve().parents[3] / "local_runs/paper_figures"
INK = "#25364A"
MUTED = "#465B71"
RULE = "#A8B7C8"
ACT = "#F3F6FA"
RQ = "#E7EFF8"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": INK, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": WHITE,
})


def draw():
    fig = plt.figure(figsize=(7.3, 5.45))
    ax = fig.add_axes([.014, .012, .972, .976])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def line(x, y):
        ax.plot(x, y, color=MUTED, lw=.8, zorder=1, solid_capstyle="round")

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                    mutation_scale=8, lw=.85, color=MUTED,
                                    shrinkA=0, shrinkB=0, zorder=4))

    def box(cx, y, w, h, title, details, face=ACT, title_size=9.1, body_size=8.05):
        ax.add_patch(FancyBboxPatch((cx-w/2, y-h/2), w, h, facecolor=face,
                                   edgecolor=RULE, boxstyle="round,pad=.02,rounding_size=1.1",
                                   lw=.8, zorder=2))
        gap = 2.65
        first = y + (len(details)*gap)/2
        ax.text(cx, first+.2, title, fontsize=title_size, ha="center", va="center",
                weight="bold", zorder=3)
        for k, detail in enumerate(details):
            ax.text(cx, first-(k+1)*gap-.15, detail, fontsize=body_size, ha="center",
                    va="center", color=MUTED, zorder=3)

    box(50,95.5,96,7.6,"TweetEval irony test split (784 tweets)",["Select 311 gold-ironic tweets"])
    arrow(50,91.7,50,89.4)
    box(50,84.5,96,9.8,"Fine-grained annotation and linguistic-unit segmentation",[
        "Polarity contrast, situational irony, other verbal irony",
        "Uncertain reported separately",
    ])
    arrow(50,79.6,50,77.3)
    box(50,73.4,96,7.8,"800-step signed LIG",[
        "Sum token attributions within units; evaluate changes in the class-1 raw logit",
    ])
    line([23,23,77,77],[66.15,67.7,67.7,66.15])
    line([50,50],[69.5,67.7])
    arrow(23,67.7,23,65.7)
    arrow(77,67.7,77,65.7)

    box(22,58.0,40,15.4,"Level 1 · Single-unit faithfulness",[
        r"Unit LIG vs. single-unit masking ($\rho_1$)",
        "Matched baseline: permute unit ranks",
        "310 mapping-valid tweets",
    ])
    box(78,58.0,40,15.4,"Level 2 · Joint faithfulness",[
        r"Summed unit LIG vs. joint masking ($\rho_2$)",
        "Matched baseline: shuffle unit scores,",
        "then rebuild shared-unit pair sums",
        "245 formal tweets; pilot excluded",
    ])
    ax.text(50,61.1,"Reuse unit\nLIG values",ha="center",va="center",fontsize=7.7,
            color=MUTED,linespacing=1.12)
    arrow(42.6,57.4,57.4,57.4)

    arrow(17.2,50.3,17.2,43.8)
    line([33,33,68,68],[50.3,47.7,47.7,50.3])
    arrow(50,47.7,50,43.8)
    box(17.2,37.5,30.4,12.6,"RQ1 · Category differences",[
        "Compare single-unit faithfulness",
        "across the three categories",
    ],RQ)
    box(50,37.5,31.5,12.6,"RQ2 · Paired comparison",[
        r"Compare $\rho_1$ and $\rho_2$ on the same",
        "245 tweets, within tweet",
        "and by category",
    ],RQ)
    box(83.3,37.5,31.5,12.6,"RQ3 · Explicit irony markers",[
        "How do markers behave, and how",
        "much do they matter for the",
        "observed category differences?",
    ],RQ,body_size=7.45)

    ax.add_patch(FancyBboxPatch((1.35,2),97.3,24.4,facecolor="#FAFCFE",
                               edgecolor=RULE,linestyle=(0,(3,2)),linewidth=.8,
                               boxstyle="round,pad=.03,rounding_size=1.3",zorder=0))
    ax.text(50,24.0,"Supporting analyses and interpretive discussion",ha="center",
            va="center",weight="bold",fontsize=8.9)
    ax.text(25.6,19.6,"Candidate and case evidence",ha="center",va="center",
            fontsize=7.65,weight="bold",color=MUTED)
    ax.text(74.5,19.6,"Marker evidence for RQ3",ha="center",va="center",
            fontsize=7.65,weight="bold",color=MUTED)
    box(13.9,10.7,22.0,13.6,"Candidate pairs",[
        "Finding 1","Direction modes and","numerical agreement",
    ],WHITE,title_size=8.5,body_size=7.7)
    box(37.4,10.7,22.0,13.6,"Contextual cases",[
        "Finding 2","Expression of","linguistic relations",
    ],WHITE,title_size=8.5,body_size=7.7)
    box(62.6,10.7,22.0,13.6,"A/B/C sensitivity",[
        "Original, rank exclusion,","and marker deletion","Also supports RQ1 and RQ2",
    ],WHITE,title_size=8.5,body_size=7.55)
    box(86.1,10.7,22.0,13.6,"Explicit marker audit",[
        "#not, #irony, #sarcasm","Finding 3: behavioral effects","and linguistic plausibility",
    ],WHITE,title_size=8.45,body_size=7.45)
    arrow(83.3,26.4,83.3,31.2)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    figure = draw()
    for suffix in ("svg", "pdf", "png"):
        figure.savefig(out / f"figure01_workflow.{suffix}", dpi=300)
    plt.close(figure)
