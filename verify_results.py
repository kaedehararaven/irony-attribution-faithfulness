"""Read-only audit of released sample sizes and headline statistics."""
import csv
import math
from statistics import mean

from fetch_artifacts import ROOT


def rows(path):
    with (ROOT/path).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def verify(flag, detail):
    if not flag:
        raise ValueError(detail)


def check_mean(seq, key, expected):
    verify(math.isclose(mean(float(r[key]) for r in seq),expected,rel_tol=0,abs_tol=5.1e-5),
           f"Unexpected {key} mean")


def main():
    labels = rows("annotations/frozen_labels.csv")
    one = [r for r in rows("results/level1/per_tweet.csv") if r["mapping_valid"]=="True"]
    two = rows("results/level2/per_tweet.csv")
    formal = {r["test_index"] for r in rows("annotations/level2_formal_indices.csv")}
    pilot = {r["test_index"] for r in rows("annotations/level2_pilot_indices.csv")}
    verify(len(labels)==311 and len(one)==310 and len(two)==245,"Sample sizes changed")
    verify(not formal & pilot and len(pilot)==30 and len(formal)==245 and formal=={r["test_index"] for r in two},"Phase membership changed")
    verify(sum(r["strict_residual_pass"]=="True" for r in one)==215,"Level 1 strict count changed")
    verify(sum(r["strict_residual_pass"]=="True" for r in two)==170,"Level 2 strict count changed")
    for category, expected in (("polarity_contrast",.3722),("situational_irony",.1817),("other_verbal_irony",.2250)):
        check_mean([r for r in one if r["current_label"]==category],"faithfulness_spearman",expected)
    check_mean(two,"F1",.3106)
    check_mean(two,"F2",.3545)
    check_mean(two,"D",.0439)
    ab = rows("results/sensitivity/per_tweet_ABC.csv")
    verify(len(ab)==310 and sum(bool(r["C_F1"]) for r in ab)==309,"Unexpected A/C F1 scope")
    f2 = [r for r in ab if r["formal"]=="True"]
    verify(len(f2)==245,"Unexpected A/C F2 scope")
    check_mean(f2,"C_D",.0400)
    print("Released sample counts, strict subsets and headline means verified.")


if __name__=="__main__":
    main()
