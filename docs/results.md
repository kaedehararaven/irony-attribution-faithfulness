# Results and evidence map

CSV records are full-precision projections of existing project outputs. Group counts, effect sizes, CI bounds, p values and undefined entries retain their source values. The main tables are keyed by analysis, condition or category as applicable. Numeric per-tweet results use a zero-based test index and can be joined to [frozen labels](../annotations/frozen_labels.csv).

| Released directory | Evidence |
|---|---|
| [Level 1](../results/level1/) | 311 per-tweet rows, 310 valid and 215 strict. Category tests and effect sizes, bootstrap intervals, matched random comparisons, quality composition and exploratory covariate statistics. |
| [Level 2](../results/level2/) | 245 formal rows, 170 strict. F1/F2/D, paired CI, paired tests, category comparisons, Holm families, gate status and matched random summaries. The all-pair inference evaluated 37,442 unordered pairs. |
| [Pilot](../results/pilot/) | The 30 Level 2 pilot cases summarized as a separate exploratory batch. The pilot and formal indices are disjoint. |
| [Candidates](../results/candidates/) | 247 candidates, 243 valid across 189 tweets. Pair spans and seven signed measures where available. Within-tweet selected-vs-other absolute non-additivity and category summaries. |
| [Hashtag audit](../results/hashtag_audit/) | Audit of #not, #irony and #sarcasm based on independent linguistic units, plus the distinct historical whole-tweet exclusion diagnostic and the earlier #not replay summary. |
| [Sensitivity](../results/sensitivity/) | All A/B/C per-tweet statistics, candidate migration, grouped results, paired intervals, test results and matched random summaries. Undefined F1 and joint effects remain missing where appropriate. |
| [Quality](../results/quality/) | Observed position-ID endpoint correction and the historical 200/400/800/1600-step numerical diagnostics. The targeted 1600 cases have a different sampling rule. |

The [annotation guide](annotation-guideline-v0.3.md) and [candidate screening guide](pair-screening-v0.3.md) preserve the project rules. Human provenance in historical validation was uncertain and the validation was not an independent replication. Research figures do not include tweet excerpts. The scientific tables are supplied in place of the draft paper and presentation.
