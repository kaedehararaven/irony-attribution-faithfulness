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


def check_case3():
    pairs = rows("results/candidates/case3_condition_a_masking.csv")
    expected = {(10, 18): "smoothie", (15, 18): "beer"}
    verify(len(pairs) == 2, "Unexpected Case 3 record count")
    for row in pairs:
        indices = int(row["unit_i_index"]), int(row["unit_j_index"])
        verify(row["tweet_index"] == "172" and row["lig_steps"] == "800"
               and row["unit_i_text"] == expected.pop(indices) and row["unit_j_text"] == "#irony",
               "Unexpected Case 3 pair")
        original = float(row["original_logit"])
        masked_i = float(row["single_masked_logit_i"])
        masked_j = float(row["single_masked_logit_j"])
        masked_both = float(row["joint_masked_logit"])
        for key, value in (("delta_i", original - masked_i),
                           ("delta_j", original - masked_j),
                           ("delta_ij", original - masked_both),
                           ("delta_j_given_i_masked", masked_i - masked_both),
                           ("interaction_signed", (original - masked_both) -
                            ((original - masked_i) + (original - masked_j)))):
            verify(math.isclose(float(row[key]), value, rel_tol=0, abs_tol=1e-15),
                   f"Case 3 pair {indices}: inconsistent {key}")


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
    check_case3()
    print("Released sample counts, strict subsets, headline means and Case 3 logit arithmetic verified.")


if __name__=="__main__":
    main()
