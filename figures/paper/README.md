# Paper figures

See the [final submission figure map](manuscript/README.md) for the eight manuscript figures and updated renderers. This directory also retains six earlier figure assets with their original plotting script.

The six original plotting assets are listed below. The figures use the released numeric tables and contain no full Tweet text. Each figure is supplied as an SVG, a PDF and a 300 DPI PNG.

| Figure | Evidence | Released input |
|---|---|---|
| 01 Single-unit faithfulness | Primary distributions, 275 categorized Tweets | [Per-Tweet scores](../../results/level1/per_tweet.csv), [saved bootstrap intervals](../../results/level1/statistical_results.csv) |
| 02 Paired single-unit and joint faithfulness | Paired scores and mean changes, 245 formal Tweets | [Per-Tweet scores](../../results/level2/per_tweet.csv), [saved group intervals](../../results/level2/group_statistics.csv) |
| 03 Candidate-pair direction modes | Four sign-agreement patterns, 243 matched pairs | [Matched candidates](../../results/candidates/matched_candidates.csv) |
| 04 Marker sign distributions | Joint signs of attribution and perturbation, 311 independently segmented marker units | [Marker units](../../results/hashtag_audit/hashtag_units.csv) |
| 05 A/B/C sensitivity | Matched conditions, 275 Level 1 and 245 Level 2 Tweets | [Condition summaries](../../results/sensitivity/groups.csv) |
| 06 Qualitative case effects | Signed attribution and masking values for the five selected cases, before and after marker deletion | [Candidate migration](../../results/sensitivity/candidate_migration.csv) |

From the repository root, run the following in an environment with NumPy and Matplotlib as recorded in the [dependency inventory](../../requirements-recorded.txt).

```sh
python -B figures/paper/plot_paper_figures.py --out local_runs/paper_figures
```

The script uses saved uncertainty intervals and recalculates display counts and box-plot summaries. It does not use the model, corpus, or permutation or bootstrap routines. The recorded documentary scope and the five individual unit labels distinguish the case figure from the aggregate evidence.
