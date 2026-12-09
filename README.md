# Irony Attribution Faithfulness

**AIE1903 research code and results.** When do token-level explanations become less faithful across linguistic patterns of irony?

We compare signed Layer Integrated Gradients (LIG) with changes in the class-1 irony logit under masking. The study uses a fixed Twitter-RoBERTa classifier, frozen linguistic units and project-defined irony categories on the TweetEval irony test split. Level 1 ranks individual units. Level 2 ranks unordered pairs using summed attribution and joint masking. Both scores are within-tweet Spearman correlations. Random controls preserve attribution ties and, for Level 2, the shared-unit pair structure.

## Main findings

| Analysis | Scope | Recorded result |
|---|---|---|
| Level 1 | 310 mapping-valid tweets, 275 in the three defined categories | Mean F1 was .3722 for polarity contrast, .1817 for situational irony and .2250 for other verbal irony. The two polarity contrasts remained significant after correction. The situational-versus-other comparison did not. |
| Formal Level 2 | 245 tweets, with the 30-tweet pilot excluded | On the same tweets, mean F1 was .3106 and mean F2 was .3545. The mean paired difference was .0439 with a pointwise 95% bootstrap CI [.0290, .0587]. There was no significant category difference in the gain D. |
| Candidate pairs | 243 matched pairs from 189 tweets | Joint agreement and disagreement arose in different ways, including a mismatch between sums of single scores and effects and a joint masking response that changed the sign of the summed single effects. |
| Explicit markers | 311 independently segmented units across three tags | Masking 112 of 116 #not units increased the irony logit. The association between attribution and masking direction varied by marker. |
| Hashtag removal | 309 paired Level 1 F1 scores and 245 formal F2 scores | The overall category patterns and positive joint gap remained. The category gaps attenuated, and the strict F1 polarity-versus-other contrast did not meet .05 after correction. |

F1 and F2 above refer to **Faithfulness**, not classification F1. Higher F2 indicates higher rank agreement under a different ranking task. It neither improves the attribution method nor identifies a semantic mechanism. The sample is drawn from one dataset and one classifier. Labels are operational research categories, and annotation provenance limits claims of independent human reliability. The residual screen is a numerical check. Masking and deletion modify model context, and the strict subsets overlap the primary samples.

![Recorded Level 1 category means and pointwise confidence intervals](figures/category_mean_bootstrap_ci_v2.png)

## Repository map

| Location | Contents |
|---|---|
| Root Python modules | Original attribution, segmentation, masking and analysis implementations plus a portable replication entry point |
| [config/](config/) | Artifact hashes, fixed classifier revision, random seeds, numerical thresholds and analysis plans |
| [annotations/](annotations/) | Frozen index-to-category assignments and the Level 2 sample lists |
| [results/](results/) | Full-precision text-free tables for formal, pilot, candidate, marker, sensitivity and quality analyses |
| [figures/](figures/) | Eight manuscript figure workflows and their archived assets |
| [docs/](docs/) | Frozen guidelines, annotation provenance, evidence map, reuse terms and the execution guide |

## Reproduce

Use Python 3.13.5 and a CPU environment matching the recorded run when possible. See [the final manuscript figure inventory](figures/paper/manuscript/README.md) and [the reproducibility guide](docs/reproduce.md) for installation, artifact retrieval, execution commands, expected results and limitations.

A model-free check is available directly from the checkout.

```sh
python3 -B verify_results.py
```

The A/B/C group summaries, tests, paired contrasts and random comparisons can also be verified offline from the released per-tweet metrics with `python -B reanalyze_sensitivity.py` (NumPy and SciPy required). The [Case 3 masking table](results/candidates/case3_condition_a_masking.csv) provides the saved logits behind the paper's conditional effects for `#irony` in test row 172.

For exact data and weight revisions, see [artifact metadata](config/artifacts.json). The recorded output tables are separate from any future outputs. Repo-local data and fresh results belong in ignored directories.

## Citation and reuse

Use [CITATION.cff](CITATION.cff) for this repository and cite the fixed [v1.0.2 tag](https://github.com/kaedehararaven/irony-attribution-faithfulness/tree/v1.0.2). The tagged repository requires GitHub access. Cite [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/), [SemEval-2018 Task 3](https://aclanthology.org/S18-1005/), [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html), [Captum](https://arxiv.org/abs/2009.07896), and [Sensitivity-n](https://arxiv.org/abs/1711.06104) where relevant. See [third-party materials and reuse](docs/reuse.md).
