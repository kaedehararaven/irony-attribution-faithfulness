"""Redraw the final Figure 5 design from the archived candidate-pair records."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[3]
INK = "#25364A"
MUTED = "#425A74"
BLUE = "#3177A5"
ORANGE = "#AF5D31"
TRACK = "#D4DDE4"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42,
    "svg.fonttype": "none", "savefig.facecolor": "white",
})


def direction(x):
    value = float(x)
    return (value > 0) - (value < 0)


def load_counts():
    total, strict = Counter(), Counter()
    with (ROOT / "results/candidates/matched_candidates.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["status"] != "matched":
                continue
            ai, aj, di, dj, aij, dij = (
                direction(row[k]) for k in ("lig_i", "lig_j", "delta_i", "delta_j",
                                            "additive_joint_attribution", "delta_ij")
            )
            key = (ai == di and aj == dj, aij == dij)
            total[key] += 1
            if row["strict_residual_pass"] == "True":
                strict[key] += 1
    return total, strict


def draw():
    total, strict = load_counts()
    n, ns = sum(total.values()), sum(strict.values())
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=.19, right=.94, bottom=.14, top=.85)
    ax.set(xlim=(0, 2), ylim=(2, 0))
    ax.axis("off")
    fig.text(.565, .96, "Directional agreement among selected pairs", ha="center",
             va="center", size=15, weight="bold")
    for x, title in enumerate(("Joint signs agree", "Joint signs disagree")):
        ax.text(x+.5, -.08, title, ha="center", va="center", color=MUTED, size=10)
    for y, title in enumerate(("Both individual\nsigns agree", "At least one\nindividual mismatch")):
        ax.text(-.055, y+.5, title, ha="right", va="center", color=MUTED, size=9.5)
    names = ("Consistent agreement", "Joint failure", "Joint improvement", "Persistent disagreement")
    for i, (key, name) in enumerate(zip(((True,True),(True,False),(False,True),(False,False)), names)):
        y, x = divmod(i, 2)
        color = BLUE if key[1] else ORANGE
        share = total[key] / n
        ax.add_patch(Rectangle((x+.01,y+.03),.965,.93,facecolor=to_rgba(color,.08),edgecolor="none"))
        ax.text(x+.49,y+.175,name,ha="center",va="center",size=11,weight="bold")
        ax.text(x+.067,y+.375,f"{total[key]}  ({share:.1%})",va="center",size=14,weight="bold",color=color)
        ax.add_patch(Rectangle((x+.067,y+.515),.85,.103,facecolor=TRACK,edgecolor="none"))
        ax.add_patch(Rectangle((x+.067,y+.515),.85*share/.40,.103,facecolor=color,edgecolor="none"))
        ax.text(x+.067,y+.80,f"Strict subset: {strict[key]}",va="center",size=9,color=MUTED)
    fig.text(.565,.057,f"Primary: {n} pairs   •   Strict subset: {ns} pairs   •   Bar scale: 0–40% of primary pairs",
             ha="center",va="center",size=9,color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"local_runs/paper_figures")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    figure=draw()
    for suffix in ("svg","pdf","png"):
        figure.savefig(args.out/f"figure05_pair_modes.{suffix}",dpi=300)
    plt.close(figure)


if __name__=="__main__":
    main()
