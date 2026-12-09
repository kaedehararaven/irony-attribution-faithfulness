"""Rebuild Figure 6 from numeric records and separately obtained TweetEval text."""
import argparse
import hashlib
import math
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[2]
INK = "#25364A"
MUTED = "#546479"
RULE = "#AEBBCD"
BLUE = "#1E619B"
ORANGE = "#AC481C"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.facecolor": "white",
})


CASES = [
    (481, (3, 10), ("love", "migraine"), 8, "Case 1 · love / migraine"),
    (239, (3, 9), ("truth", "honest"), 7, "Case 4 · truth / honest"),
]
COLOR = LinearSegmentedColormap.from_list("signed_lig", ["#E4AD94", "#F8FAFC", "#A9C8E4"])
NORM = TwoSlopeNorm(vmin=-.8, vcenter=0, vmax=.8)


def full_tweets(texts, records):
    fig = plt.figure(figsize=(7.3, 4.92))
    ax = fig.add_axes([.032,.035,.94,.925])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    for (index, selected, words, split, title), top in zip(CASES, (98, 52)):
        record = records[str(index)]
        original = texts[index]
        digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
        if digest != record["text_sha256"]:
            raise ValueError(f"Unexpected upstream text at index {index}")
        units = [{"text": original[a:b]} for a, b in record["spans"]]
        attrs = record["word_attributions"]
        assert tuple(units[i]["text"] for i in selected) == words
        values = record["pair_effects"]
        assert values[:2] == [record["masking_logit_differences"][i] for i in selected]
        assert math.isclose(values[3], values[2] - sum(values[:2]), abs_tol=1e-12)
        ax.text(0, top, title, fontsize=10, va="top", weight="bold")
        ax.text(100, top, f"Test index {index}", fontsize=8, ha="right", va="top", color=MUTED)
        ax.text(0, top-8.4, original, fontsize=9.6, va="top")
        for row, ids in enumerate((range(split), range(split,len(units)))):
            widths = [max(6.2, 3.7+1.27*len(units[i]["text"])) for i in ids]
            x, y = 0, top - 24 - row*9.4
            for i,w in zip(ids,widths):
                picked = i in selected
                ax.add_patch(Rectangle((x, y), w, 8.3, facecolor=COLOR(NORM(attrs[i])),
                                       edgecolor=INK if picked else "#D5DDE6",
                                       linewidth=1.35 if picked else .6))
                token = units[i]["text"]
                ax.text(x+w/2,y+5.78,token,ha="center",va="center",fontsize=8.5,
                        weight="bold" if picked else "normal")
                value = f"{attrs[i]:+.2f}".replace("-", "−")
                ax.text(x+w/2,y+2.3,value,ha="center",va="center",fontsize=7.6)
                x += w+1.05
            assert x <= 101
        y = top-43.0
        ax.text(0,y+3.1,"Masking",fontsize=8.2,weight="bold",va="center")
        for k,(label,value) in enumerate(zip((*words,"Joint",r"$I$ (non-add.)"),values)):
            x=13.4+k*21.65
            ax.add_patch(Rectangle((x,y),20.5,6.35,facecolor=COLOR(NORM(value)),
                                   edgecolor=RULE,linewidth=.7))
            ax.text(x+10.25,y+3.15,f"{label}   {value:+.3f}".replace("-", "−"),
                    fontsize=8.0,ha="center",va="center")
    for i,value in enumerate((-.8,-.4,0,.4,.8)):
        x=42+i*4
        ax.add_patch(Rectangle((x,2.0),4,3.1,facecolor=COLOR(NORM(value)),edgecolor="white",linewidth=.4))
    ax.text(40.8,3.55,"−0.8",ha="right",va="center",fontsize=7.7)
    ax.text(64.0,3.55,"+0.8",ha="left",va="center",fontsize=7.7)
    ax.text(0,3.55,"Shared signed scale (logits)",va="center",fontsize=8.0)
    ax.add_patch(Rectangle((76,1.8),3.6,3.5,facecolor="white",edgecolor=INK,linewidth=1.25))
    ax.text(80.9,3.55,"Selected pair",va="center",fontsize=8.0)
    return fig


def test_texts(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if path is None:
        from huggingface_hub import hf_hub_download
        config = json.loads((ROOT / "config/artifacts.json").read_text())["dataset"]
        recorded = config["splits"]["test"]
        path = Path(hf_hub_download(config["repo"], recorded["file"],
                                   repo_type="dataset", revision=config["revision"]))
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != recorded["sha256"]:
                raise ValueError("Test parquet did not match the recorded artifact")
    if path.suffix == ".arrow":
        with pa.memory_map(str(path), "r") as mmap:
            table = pa.ipc.open_stream(mmap).read_all()
    else:
        table = pq.read_table(path, columns=["text"])
    if len(table) != 784:
        raise ValueError("Expected the 784-row TweetEval irony test split")
    return table["text"].to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", type=Path, help="Local test Parquet or Arrow; otherwise fetch pinned Parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "local_runs/paper_figures")
    args = parser.parse_args()
    figure = full_tweets(test_texts(args.test_file), json.loads((DIR / "figure06_numeric_inputs.json").read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        figure.savefig(args.out / f"figure06_full_tweets.{ext}", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
