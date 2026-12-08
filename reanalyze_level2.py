"""Recreate formal Level 2 tables from the released text-free per-tweet results."""
import argparse
import csv
from pathlib import Path

from analyze_level2_phase3_formal import stats_tables, write_csv
from fetch_artifacts import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(ROOT/"local_runs"):
        parser.error("Use a new output path below local_runs/")
    with (ROOT/"results/level2/per_tweet.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k in ("F1","F2","D","F2_minus_random_mean","random_mean","random_median","random_p975"):
            row[k] = float(row[k]) if row[k] else None
        row["strict_residual_pass"] = row["strict_residual_pass"]=="True"
    desc, tests, effects, composition = stats_tables(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    for name, records in (("group_statistics",desc),("statistical_tests",tests),
                          ("category_pairwise",effects),("quality_composition",composition)):
        write_csv(args.out/f"{name}.csv",records)


if __name__=="__main__":
    main()
