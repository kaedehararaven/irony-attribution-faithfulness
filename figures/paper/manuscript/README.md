# Submission figures

The [manifest](figure_manifest.json) maps all eight submission figure numbers to archived files and records the SHA-256 of each manuscript PNG. Seven PNGs are deposited byte-for-byte. Figure 6 contains complete TweetEval text. Rebuild it locally from independently fetched data and the [numeric projection](figure06_numeric_inputs.json).

| Manuscript figure | Figure source |
|---|---|
| 1 | [Final workflow PNG](figure01_workflow.png) and [workflow source](draw_main_workflow.py) |
| 2, 3, 4, 7, 8 | [Archived plots and original source](../README.md). The mapping appears in the manifest. |
| 5 | [Final directional-modes PNG](figure05_pair_modes.png) and [data-driven redraw](draw_pair_modes.py). The redraw reproduces the four counts, proportions and bar scale with its own renderer. The deposited PNG is the authoritative manuscript asset. |
| 6 | [Local renderer](draw_full_tweets.py) using the pinned test split and numeric input. Verified pixel-for-pixel in the recorded plotting environment. |

From the repository root, install the versions in [the recorded dependency inventory](../../../requirements-recorded.txt) and use:

```sh
python -B figures/paper/plot_paper_figures.py --out local_runs/paper_figures
python -B figures/paper/manuscript/draw_main_workflow.py
python -B figures/paper/manuscript/draw_pair_modes.py
python -B figures/paper/manuscript/draw_full_tweets.py
```

The last command fetches just the pinned upstream test Parquet and verifies its digest and the two relevant text digests. For an existing local copy, pass `--test-file` with the test Parquet or the corresponding Arrow file. The commands use saved scores. They make no model queries, and do not rerun the statistical analyses. The complete Figure 6 is included in the local manuscript source package.
