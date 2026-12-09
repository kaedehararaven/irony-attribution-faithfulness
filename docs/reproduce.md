# Reproducibility guide

## Environment and pinned inputs

The recorded experiment ran on CPython 3.13.5, macOS 15.6.1 arm64, with two CPU threads and float32 model parameters. The original pip version inventory is [requirements-recorded.txt](../requirements-recorded.txt). It is a platform snapshot rather than a universally resolved lock with wheel hashes. Successful installation of those exact versions from a fresh package index is not certified. If they are unavailable, report the environment difference and do not merge its scores into the archived results. The portable runner checks tokenizer serialization, model configuration, class mapping and artifact hashes.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-recorded.txt
python -B fetch_artifacts.py all
python -B fetch_artifacts.py all --offline
```

The downloader stores artifacts in the local Hugging Face cache. It fetches three exact Parquet files and the same five model/tokenizer files used in the experiment. The data revision is `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`, and the model revision is `3bf8f118bdf6b00c99658151ef10c9a0b9afd6bf`. The SHA-256 values and row counts are in [config/artifacts.json](../config/artifacts.json). All three Parquet splits were checked row-for-row against the frozen local Arrow copy. The test row order defines the zero-based sample IDs. The recorded model snapshot uses a PyTorch weight file. The script verifies its bytes before deserialization.

## Read the archived results without inference

```sh
python3 -B verify_results.py
python -B reanalyze_level1.py --out local_runs/level1_tables
python -B reanalyze_level2.py --out local_runs/level2_tables
python -B reanalyze_sensitivity.py
```

The first command checks sample membership, strict subset counts and headline means using only the standard library. The two replay commands use the original inference-free statistical functions on released per-tweet metrics, the recorded historical correctness covariate and saved random summaries. They use the recorded 10,000-replicate tweet bootstrap without regenerating random permutations. The Level 1 wrapper uses the release projection in place of the historical text-alignment loader. Its replay does not re-establish the original text-preprocessing or checkpoint provenance checks. Review [the result map](results.md) before comparing a run to the deposited CSVs. Different numeric-library versions can shift the last digits.

The A/B/C adapter verifies every row and column of the four archived statistical tables using the recorded analysis functions. It reruns the recorded statistical calculations, including the tweet bootstrap, using saved per-tweet scores and random summaries. It requires NumPy and SciPy and writes nothing by default. To save copies after successful verification, pass `--out local_runs/sensitivity_tables` with a new directory. The adapter leaves undefined F1/F2 and D entries empty. It does not need the corpus, model or individual random permutations.

## Render the paper figures

The [final manuscript figure inventory](../figures/paper/manuscript/README.md) maps all eight figures to their archived assets and plotting inputs. Seven exact PNGs are available. Rebuild the full-Tweet figure locally using the verified upstream test split and the released numeric records. The plotting scripts make no model calls.

```sh
python -B figures/paper/plot_paper_figures.py --out local_runs/paper_figures
```

## Fresh local numerical replication

These commands are for future reproduction. They run the classifier and can take substantial time and memory on CPU. They write only to a fresh subdirectory of the ignored `local_runs/` directory. The original model is evaluated without fine-tuning.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -B reproduce.py original --out local_runs/original
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -B reproduce.py removed --original local_runs/original --out local_runs/removed
```

The original pass runs all 311 frozen gold-irony rows. Pair masking runs for the 245 formal indices. Include `--include-pilot` on the original command to also emit the 30 exploratory Level 2 cases, needed to join all candidate-pair records. The 30 pilot cases remain separate from formal inference. The removed pass processes the 310 originally valid cases. It reuses the original pass to create condition B, with no model query for B. It recomputes LIG and masking for condition C. The release entry point calls the original unit segmentation, boundary assignment, position-fixed LIG and seeded ranking/permutation functions. Joint masking replaces the two original character ranges from right to left, and restores token offsets by retokenizing. Outputs include signed per-unit and per-pair effects, alignment, residuals and mapping exceptions.

Compare F1/F2, direction and validity per tweet or pair before comparing group means. A portable fresh run starts from upstream files and recomputes the values that the historical run sometimes reused. Reproduction of the actual historical checkpoints byte-for-byte, cross-platform deterministic scores and end-to-end inference in a fresh environment were not tested during packaging.

The historical entry points remain in the root directory. Their checkpoint-based modes expect the private tree of preflight, model-seal, checkpoint, masking and reuse records. The released A/B/C statistical replay starts from saved per-tweet scores. Verifying historical B scores from the original unit and pair vectors, rerunning the original character-provenance audit, and reconstructing the candidate migration or its language review still require the underlying historical records. The original and removed commands above support fresh numerical replication with upstream artifacts. The numeric-only Level 1 per-tweet table and historical baseline correctness flags include the covariates needed to rebuild its exploratory statistics. The historical baseline did not separately pin a model revision. The archive supplies per-tweet random summaries. Individual random series and older checkpoints remain in the original project.

## Protocol notes

- LIG uses 800 Gauss–Legendre steps at the word-embedding layer, a BOS/PAD/…/PAD/EOS reference, fixed original attention mask and position IDs, signed aggregation and a class-1 raw target. Masking uses normal model positions after retokenization.
- The strict screen requires absolute residual at most .005 and relative residual at most .01, with a denominator floor of 1e-8. Primary retains mapping-valid residual failures. Undefined correlations are recorded.
- Level 1 permutes mean-centered attribution midranks. Level 2 permutes signed unit attribution values before recomputing the same pair sums. Each uses 10,000 repeats and a seed sequence parameterized by the test index (seeds 20261101 and 20261127, respectively).
- A retains original text and all units. B drops original units that intersect a target span and their incident pairs before scoring ranks. C deletes complete case-insensitive target spans outside URLs and recomputes the eligible cases under the recorded protocol. Quoted-unit and punctuation-boundary exceptions remain explicit.
- Project labels and sample lists are frozen. The release exports their numeric/index columns so users can join to a locally fetched corpus. The original text-bearing annotation table's hash is kept as provenance rather than as a hash of this projection.
