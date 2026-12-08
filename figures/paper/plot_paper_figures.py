"""Render Draft 6 paper figures from the released results, without inference."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results"

INK = "#25364A"
MUTED = "#556478"
GRID = "#E2E8EF"
BLUE = "#1E619B"
ORANGE = "#AC481C"
TEAL = "#1B796A"
GRAY = "#6B7384"
CATEGORIES = ("polarity_contrast", "situational_irony", "other_verbal_irony")
NAMES = dict(zip(CATEGORIES, ("Polarity contrast", "Situational irony", "Other verbal irony")))
COLORS = dict(zip(CATEGORIES, (BLUE, TEAL, ORANGE)))
SYMBOLS = dict(zip(CATEGORIES, ("o", "^", "s")))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans",
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5,
    "axes.edgecolor": "#B5C1CD", "axes.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def find_one(rows, **fields):
    matches = [r for r in rows if all(r[k] == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {fields}; got {len(matches)}")
    return matches[0]


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.65)
    ax.tick_params(axis="both", length=0, pad=5)


def refline(ax, x=0):
    ax.axvline(x, color="#8C9BAC", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)


def interval(ax, y, row, keys, color):
    value, low, high = (float(row[k]) for k in keys)
    ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt="D", markersize=4.8,
                color=color, markeredgecolor="white", markeredgewidth=0.6,
                elinewidth=1.6, capsize=3, zorder=5)


def level1(data):
    cases = load(data / "level1/per_tweet.csv")
    summary = load(data / "level1/statistical_results.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.2), layout="constrained")
    rng = np.random.default_rng(18)  # Display jitter on the category axis only.
    labels = []
    for y, category in enumerate(CATEGORIES):
        values = [float(r["faithfulness_spearman"]) for r in cases
                  if r["current_label"] == category and r["mapping_valid"] == "True"
                  and r["faithfulness_spearman"]]
        color = COLORS[category]
        row = find_one(summary, analysis="Primary", section="descriptive",
                       group1=category, test="Tweet_percentile_bootstrap_mean")
        assert len(values) == int(row["n1"])
        assert abs(mean(values) - float(row["estimate"])) < 1e-12
        labels.append(f"{NAMES[category]}  (n = {len(values)})")
        ax.scatter(values, y + 0.12 + rng.uniform(-0.085, 0.085, len(values)), s=11,
                   color=color, alpha=0.28, linewidths=0, zorder=3)
        ax.boxplot(values, positions=[y + 0.34], widths=0.16, orientation="horizontal",
                   showfliers=False, patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": to_rgba(color, .12), "edgecolor": color},
                   whiskerprops={"color": color}, capprops={"color": color},
                   medianprops={"color": color, "linewidth": 1.55})
        interval(ax, y - 0.13, row, ("estimate", "ci_low", "ci_high"), color)
    ax.set(yticks=range(3), yticklabels=labels, ylim=(2.6, -0.50), xlim=(-1.035, 1.035),
           xlabel=r"Single-unit faithfulness $\rho_1$")
    ax.xaxis.set_major_locator(MultipleLocator(.25))
    grid(ax)
    refline(ax)
    ax.legend(handles=[
        Line2D([], [], color=GRAY, marker="o", alpha=.65, linestyle="none", label="Tweet"),
        Patch(facecolor=to_rgba(GRAY, .15), edgecolor=GRAY, label="Median and IQR"),
        Line2D([], [], color=GRAY, marker="D", label="Mean and 95% CI"),
    ], loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, borderaxespad=0)
    return fig


def level2(data):
    cases = load(data / "level2/per_tweet.csv")
    summary = load(data / "level2/group_statistics.csv")
    fig, (ax, effect) = plt.subplots(1, 2, figsize=(7.2, 3.65), layout="constrained",
                                     gridspec_kw={"width_ratios": [1, 1]})
    n_up = 0
    for category in CATEGORIES:
        rows = [r for r in cases if r["current_label"] == category and r["F1"] and r["F2"]]
        original = [float(r["F1"]) for r in rows]
        joint = [float(r["F2"]) for r in rows]
        n_up += sum(b > a for a, b in zip(original, joint))
        ax.scatter(original, joint, s=19, color=COLORS[category], marker=SYMBOLS[category],
                   linewidths=0, alpha=.53, zorder=3, label=NAMES[category])
    assert len(cases) == 245 and n_up == 166
    ax.plot([-1, 1], [-1, 1], color="#7C8A9A", linewidth=.85, linestyle=(0, (3, 3)))
    ax.set(xlim=(-1.03, 1.03), ylim=(-1.03, 1.03), aspect="equal",
           xlabel=r"Single-unit faithfulness $\rho_1$", ylabel=r"Joint faithfulness $\rho_2$")
    ax.set_title("(a) Paired Tweet scores", loc="left")
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    grid(ax, "both")
    ax.text(.055, .94, f"{n_up} of {len(cases)} above equality", transform=ax.transAxes,
            va="top", fontsize=8.5)
    labels = []
    order = ("all_three", *CATEGORIES)
    for y, category in enumerate(order):
        row = find_one(summary, analysis="Primary", category=category)
        name = NAMES.get(category, "Overall")
        labels.append(f"{name}\nn = {row['D_n']}")
        interval(effect, y, row, ("D_mean", "D_mean_ci_low", "D_mean_ci_high"),
                 COLORS.get(category, INK))
    effect.set(yticks=range(4), yticklabels=labels, ylim=(3.5, -.55), xlim=(-.025, .10),
               xlabel=r"Mean paired change $D = \rho_2 - \rho_1$")
    effect.set_title("(b) Mean change and 95% CI", loc="left")
    effect.xaxis.set_major_locator(MultipleLocator(.025))
    grid(effect)
    refline(effect)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=3, markerscale=1.15)
    return fig


def pair_modes(data):
    pairs = [r for r in load(data / "candidates/matched_candidates.csv") if r["status"] == "matched"]
    primary, strict = Counter(), Counter()
    for row in pairs:
        values = [float(row[k]) for k in ("lig_i", "lig_j", "delta_i", "delta_j",
                                          "additive_joint_attribution", "delta_ij")]
        ai, aj, di, dj, aij, dij = np.sign(values)
        key = (ai == di and aj == dj, aij == dij)
        primary[key] += 1
        if row["strict_residual_pass"] == "True":
            strict[key] += 1
    keys = ((True, True), (True, False), (False, True), (False, False))
    assert [primary[k] for k in keys] == [91, 32, 71, 49]
    assert [strict[k] for k in keys] == [69, 24, 49, 30]
    fig, ax = plt.subplots(figsize=(6.7, 3.30))
    fig.subplots_adjust(left=.27, right=.98, bottom=.20, top=.84)
    ax.set(xlim=(0, 2), ylim=(2, 0), xticks=[.5, 1.5],
           xticklabels=["Joint signs agree", "Joint signs disagree"],
           yticks=[.5, 1.5], yticklabels=["Both unit signs agree", "≥1 unit sign differs"])
    ax.set_title("Directional agreement among selected pairs", loc="left", pad=28)
    ax.tick_params(length=0, pad=8, top=True, labeltop=True, bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    titles = ["Consistent agreement", "Joint failure", "Joint improvement", "Persistent disagreement"]
    for index, (key, title) in enumerate(zip(keys, titles)):
        y, x = divmod(index, 2)
        fill = BLUE if key[1] else ORANGE
        ax.add_patch(plt.Rectangle((x+.018, y+.022), .964, .956,
                                   facecolor=to_rgba(fill, .10), edgecolor="none"))
        ax.text(x+.5, y+.25, title, ha="center", fontsize=9.5, weight="bold")
        ax.text(x+.5, y+.53, f"{primary[key]}  ({primary[key]/len(pairs):.1%})",
                ha="center", fontsize=14, weight="bold", color=fill)
        ax.text(x+.5, y+.77, f"Strict subset: {strict[key]}",
                ha="center", fontsize=8.5, color=MUTED)
    fig.text(.27, .081, f"Primary: {len(pairs)} pairs   •   Strict subset: {sum(strict.values())} pairs",
             fontsize=8.7, color=MUTED)
    return fig


def marker_signs(data):
    rows = load(data / "hashtag_audit/hashtag_units.csv")
    tags = ("#not", "#irony", "#sarcasm")
    combinations = ((-1, -1), (1, -1), (-1, 1), (1, 1))
    palette = (BLUE, ORANGE, "#CDD8E5", TEAL)
    markers = Counter((r["hashtag"].casefold(), int(np.sign(float(r["signed_A"]))),
                       int(np.sign(float(r["signed_delta"])))) for r in rows)
    assert len(rows) == sum(markers[tag, a, d] for tag in tags for a, d in combinations) == 311
    fig, ax = plt.subplots(figsize=(6.8, 2.65), layout="constrained")
    labels = []
    for y, tag in enumerate(tags):
        counts = [markers[tag, a, d] for a, d in combinations]
        total = sum(counts)
        labels.append(f"{tag}  (n = {total})")
        left = 0.
        for idx, (count, color) in enumerate(zip(counts, palette)):
            width = count/total
            ax.barh(y, width, left=left, height=.56, color=color, edgecolor="white", linewidth=.7)
            if width >= .065:
                ax.text(left+width/2, y, str(count), ha="center", va="center",
                        color=INK if idx == 2 else "white", weight="bold", fontsize=8.8)
            elif count:
                offset = -.044 if idx == 1 else .026
                ax.annotate(str(count), (left+width/2, y-.28),
                            (left+width/2+offset, y-.47), textcoords="data",
                            ha="center", va="center", fontsize=8.5,
                            arrowprops={"arrowstyle": "-", "color": GRAY, "lw": .7,
                                        "shrinkA": 1, "shrinkB": 1})
            left += width
    ax.set(yticks=range(3), yticklabels=labels, ylim=(2.85, -.68), xlim=(0, 1),
           xlabel="Share of independently segmented marker units")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.xaxis.set_major_locator(MultipleLocator(.25))
    grid(ax)
    legend = [Patch(facecolor=color, label=label) for color, label in zip(palette, (
        r"$A<0$, $\Delta<0$", r"$A>0$, $\Delta<0$", r"$A<0$, $\Delta>0$",
        r"$A>0$, $\Delta>0$"))]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, 1), ncol=4)
    return fig


def sensitivity(data):
    rows = load(data / "sensitivity/groups.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=True, layout="constrained")
    conditions = ("A", "B", "C")
    for ax, level, metric, size, panel in zip(axes, ("L1", "L2"), ("F1", "F2"), (275, 245), ("a", "b")):
        for category in CATEGORIES:
            group = [find_one(rows, scope=f"{level}_matched_ABC", condition=c,
                              metric=metric, category=category) for c in conditions]
            assert len({r["n"] for r in group}) == 1
            ax.plot(range(3), [float(r["mean"]) for r in group], marker=SYMBOLS[category],
                    color=COLORS[category], linewidth=1.35, markersize=5.5, label=NAMES[category])
        totals = [find_one(rows, scope=f"{level}_matched_ABC", condition=c,
                           metric=metric, category="main_three") for c in conditions]
        assert all(int(r["n"]) == size for r in totals)
        label = r"Single-unit $\rho_1$" if level == "L1" else r"Joint $\rho_2$"
        ax.set_title(f"({panel}) {label}  (n = {size})", loc="left")
        ax.set(xticks=range(3), xticklabels=["A\nOriginal", "B\nUnits omitted", "C\nTags deleted"],
               ylim=(0, .50), xlim=(-.17, 2.17))
        ax.yaxis.set_major_locator(MultipleLocator(.10))
        grid(ax, "y")
    axes[0].set_ylabel("Mean Spearman correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    return fig


def case_effects(data):
    records = load(data / "sensitivity/candidate_migration.csv")
    cases = [
        ("481", "3", "10", "love", "migraine"), ("463", "4", "11", "nurse", "fever"),
        ("172", "10", "15", "smoothie", "beer"), ("239", "3", "9", "truth", "honest"),
        ("142", "7", "15", "interesting", "boring"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 6.0), sharex=True, sharey=True,
                             layout="constrained")
    labels, ticks = [], []
    for index, (tweet, old_i, old_j, first, second) in enumerate(cases, start=1):
        row = find_one(records, test_index=tweet, old_i=old_i, old_j=old_j, status="mapped_formal")
        start = (index-1)*3.7
        y = np.array([start, start+1, start+2])
        ticks.extend(y)
        labels.extend((f"{index}    {first}", f"      {second}", "      Joint"))
        for ax, condition in zip(axes, ("A", "C")):
            a = [float(row[f"{condition}_{name}"]) for name in ("Ai", "Aj", "Aij")]
            d = [float(row[f"{condition}_{name}"]) for name in ("di", "dj", "dij")]
            ax.axhspan(start-.45, start+2.45, color="#F4F7FA" if index % 2 else "white", zorder=0)
            ax.scatter(a, y-.14, color=BLUE, s=24, marker="o", zorder=4)
            ax.scatter(d, y+.13, color=ORANGE, s=25, marker="D", zorder=4)
            ax.scatter(sum(d[:2]), y[2]+.13, facecolor="white", edgecolor=ORANGE,
                       linewidth=.95, s=26, marker="s", zorder=3)
    axes[0].set(yticks=ticks, yticklabels=labels, ylim=(17.3, -.54))
    for ax, title in zip(axes, ("(a) Original text (A)", "(b) Tags deleted (C)")):
        ax.set_title(title, loc="left")
        ax.set(xlim=(-.72, 1.04), xlabel="Signed value (logit scale)")
        ax.xaxis.set_major_locator(MultipleLocator(.4))
        grid(ax)
        refline(ax)
    fig.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", linestyle="none", label=r"LIG ($A_i$, $A_j$, $A_{ij}$)"),
        Line2D([], [], color=ORANGE, marker="D", linestyle="none",
               label=r"Masking ($\Delta_i$, $\Delta_j$, $\Delta_{ij}$)"),
        Line2D([], [], color=ORANGE, marker="s", markerfacecolor="white", linestyle="none",
               label=r"Sum of single effects ($S_{ij}$)"),
    ], loc="outside lower center", ncol=3)
    return fig


FIGURES = {
    "01_single_unit_faithfulness": level1,
    "02_paired_single_joint_faithfulness": level2,
    "03_candidate_pair_direction_modes": pair_modes,
    "04_marker_sign_distributions": marker_signs,
    "05_abc_sensitivity": sensitivity,
    "06_qualitative_case_effects": case_effects,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, make_figure in FIGURES.items():
        figure = make_figure(args.data_root)
        for ext in ("svg", "pdf", "png"):
            figure.savefig(args.out / f"{name}.{ext}", dpi=300)
        plt.close(figure)
        print(name, flush=True)


if __name__ == "__main__":
    main()
