"""Replay archived A/B/C statistical tables without tweet text or model calls."""
import argparse
import csv
import math
from pathlib import Path

from analyze_hashtag_removal_20261204 import statistical_tables, write_csv

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/sensitivity"
BOOL_FIELDS = ("formal", "old_strict", "new_strict", "strict_alignment")
SCORE_FIELDS = (
    "A_F1", "B_F1", "C_F1", "A_F2", "B_F2", "C_F2", "A_D", "B_D", "C_D",
    "A_random1_mean", "A_random1_p975", "A_random2_mean", "A_random2_p975",
    "C_random1_mean", "C_random1_p975", "C_random2_mean", "C_random2_p975",
    "AB_F1_change", "BC_F1_change", "AC_F1_change",
    "AB_F2_change", "BC_F2_change", "AC_F2_change", "AC_D_change",
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_metrics():
    rows = read_rows(SOURCE / "per_tweet_ABC.csv")
    if len({int(row["test_index"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate test indices in per_tweet_ABC.csv")
    bool_values = {"True": True, "False": False}
    for row in rows:
        for field in BOOL_FIELDS:
            row[field] = bool_values[row[field]]
        for field in SCORE_FIELDS:
            row[field] = float(row[field]) if row[field] else None
            if row[field] is not None and not math.isfinite(row[field]):
                raise ValueError(f"Non-finite {field} at index {row['test_index']}")
    return rows


def verify_table(name, records):
    archived = read_rows(SOURCE / name)
    fields = list(dict.fromkeys(field for row in records for field in row))
    if len(archived) != len(records) or fields != list(archived[0]):
        raise ValueError(f"Shape mismatch for {name}")
    for line, (actual, expected) in enumerate(zip(records, archived), start=2):
        for field in fields:
            value = actual.get(field)
            saved = expected[field]
            if isinstance(value, float):
                equal = bool(saved) and math.isclose(value, float(saved), rel_tol=1e-10, abs_tol=1e-15)
            else:
                equal = saved == ("" if value is None else str(value))
            if not equal:
                raise ValueError(f"{name}:{line} {field}: replay {value!r}, archived {saved!r}")
    print(f"Verified {name}: {len(records)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Also write verified tables to a new directory under local_runs/")
    args = parser.parse_args()
    if args.out and not args.out.resolve().is_relative_to(ROOT / "local_runs"):
        parser.error("Use a new output path below local_runs/")
    tables, _ = statistical_tables(load_metrics())
    for name, records in tables.items():
        verify_table(name, records)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, records in tables.items():
            write_csv(args.out / name, records)


if __name__ == "__main__":
    main()
