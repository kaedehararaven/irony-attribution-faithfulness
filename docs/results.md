# Results and evidence map

CSV records are full-precision projections of existing project outputs. Group counts, effect sizes, CI bounds, p values and undefined entries retain their source values. The main tables are keyed by analysis, condition or category as applicable. Numeric per-tweet results use a zero-based test index and can be joined to [frozen labels](../annotations/frozen_labels.csv).

| Released directory | Evidence |
|---|---|
| [Level 1](../results/level1/) | 311 per-tweet rows, 310 valid and 215 strict. Category tests and effect sizes, bootstrap intervals, matched random comparisons, quality composition and exploratory covariate statistics. |
| [Level 2](../results/level2/) | 245 formal rows, 170 strict. F1/F2/D, paired CI, paired tests, category comparisons, Holm families, gate status and matched random summaries. The all-pair inference evaluated 37,442 unordered pairs. |
| [Pilot](../results/pilot/) | The 30 Level 2 pilot cases summarized as a separate exploratory batch. The pilot and formal indices are disjoint. |
| [Candidates](../results/candidates/) | 247 candidates, 243 valid across 189 tweets. Pair spans and seven signed measures where available. Within-tweet selected-vs-other absolute non-additivity and category summaries. |
| [Case 3 masking](../results/candidates/case3_condition_a_masking.csv) | Two original-text, 800-step records for row 172. Includes unit identities, signed attributions, original/single/joint raw logits, and the conditional masking effect of `#irony`. |
| [Hashtag audit](../results/hashtag_audit/) | Audit of #not, #irony and #sarcasm based on independent linguistic units, plus the distinct historical whole-tweet exclusion diagnostic and the earlier #not replay summary. |
| [Sensitivity](../results/sensitivity/) | All A/B/C per-tweet statistics, candidate migration, grouped results, paired intervals, test results and matched random summaries. Undefined F1 and joint effects remain missing where appropriate. |
| [Quality](../results/quality/) | Observed position-ID endpoint correction and the historical 200/400/800/1600-step numerical diagnostics. The targeted 1600 cases have a different sampling rule. |

The [annotation guide](annotation-guideline-v0.3.md) and [candidate screening guide](pair-screening-v0.3.md) preserve the project rules. The [annotation provenance statement](annotation-provenance.md) documents the two historical comparison files. The [final manuscript figure inventory](../figures/paper/manuscript/README.md) records the eight figures and their numeric inputs. The scientific tables are supplied in place of the draft paper and presentation.

## Case 3 provenance

The Case 3 table projects unit-index pairs `(10, 18)` and `(15, 18)` from the private historical file `outputs/level2_phase3_formal_joint_faithfulness_2026-11-27/pairs/172.jsonl`. The original logit, single-unit effects and LIG values were cross-checked against `outputs/full311_faithfulness_800/checkpoints/172.json`. Both paths are relative to the original project, and the released CSV includes only the named units and their numerical evidence. In each row `i` is the lexical unit and `j` is `#irony`. The unconditional effect is `delta_j = original_logit - single_masked_logit_j`; the conditional effect is `delta_j_given_i_masked = single_masked_logit_i - joint_masked_logit`. The two rows fail the strict residual screen.

## A/B/C replay inputs

[per_tweet_ABC.csv](../results/sensitivity/per_tweet_ABC.csv) contains the 310 original mapping-valid cases, including the 245 formal Level 2 cases. Replay uses the saved F1, F2 and D scores, paired changes, quality and alignment flags, category and formal membership, plus saved A/C random means and 97.5th percentiles. Blank scores remain undefined. The [replay adapter](../reanalyze_sensitivity.py) reproduces `groups.csv`, `tests.csv`, `paired_change.csv` and `matched_random.csv` from those inputs. The [candidate migration table](../results/sensitivity/candidate_migration.csv) preserves the released mapping and numeric evidence separately.
