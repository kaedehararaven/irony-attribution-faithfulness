"""Replay the Level 1 statistical table builder on text-free released data."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch_artifacts import ROOT
from verify_results import main as verify_release, rows


def load_projection():
    correctness = {r["test_index"]:r["baseline_correct"]=="True"
                   for r in rows("results/level1/historical_correctness.csv")}
    data = []
    for r in rows("results/level1/per_tweet.csv"):
        if r["mapping_valid"]!="True":
            continue
        i = r["test_index"]
        data.append(dict(test_index=int(i),category=r["current_label"],
                         faith=float(r["faithfulness_spearman"]), random_mean=float(r["random_mean"]),
                         random_median=float(r["random_median"]),units=int(r["unit_count"]),
                         correct=int(correctness[i]),raw_logit=float(r["original_logit"]),
                         sensitivity=r["strict_residual_pass"]=="True"))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT/"local_runs") or out.exists():
        parser.error("Use a new output path below local_runs/")
    verify_release()

    import analyze_full800_statistics as archived
    out.parent.mkdir(parents=True,exist_ok=True)
    # The original builder snapshots its historical worktree for provenance.
    # This replay uses a private empty scope; the input here is the verified projection.
    with TemporaryDirectory(prefix="irony-stats-replay-") as scratch:
        archived.ROOT = Path(scratch)
        archived.OUT = out
        archived.load = load_projection
        archived.main()


if __name__=="__main__":
    main()
