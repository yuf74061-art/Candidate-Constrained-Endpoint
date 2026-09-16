# Frozen evaluation protocol

## What is held fixed

The released detector, base scores, query windows, source statistics, candidates and tie rules follow the manuscript experiments. All methods in one seed/budget/unit comparison share one release and one base-score vector. No test label enters a scoring or ranking function.

| Setting | Value |
|---|---|
| Privacy budgets | 1, 2, 4, 8 |
| Repetition seeds | 0 through 19 |
| Delta | 1e-6 |
| Feature dimension and hash seed | 32 and 2718 |
| Feature norm bound | 3 |
| Joint host-report norm bound | 4 |
| Per-role training flow cap | 256 source, 256 destination |
| Gaussian release dimension | 2 roles x 2 classes x (32 + 1) = 132 |
| Alert count | k = max(1, ceil(0.10 n)) |
| Candidate count | c = min(n, 2k) |
| Source-shuffle repetitions | 10 per release |
| Release RNG seed | 811 + 1009 seed + 100 epsilon |

The same integer release seed is used across units for a given epsilon and seed. Unit identity is included in the shuffle RNG entropy, not in the release seed. This preserves the original experiment rather than introducing a new randomization scheme.

## Data and splitting

UNSW-NB15 uses raw shards 2, 3 and 4. Frozen family lists contain 8, 9 and 8 units, respectively. Worms is included only in shard 3. Samples target 10% attacks and at most 4,000 records, with smaller samples for low-support families. Selection is label-curated benchmark construction, not a claim about natural deployment prevalence. The official training/test CSVs cannot replace these raw shards.

The main protocol divides each class in timestamp order into 60% training, 20% validation and 20% test. It is not a global chronological split. Training endpoint caps are applied in the original stable chronological order. Validation and test indices are then sorted by their prepared row index.

Strict-temporal UNSW uses the same prepared samples. Global 60% and 80% timestamp cutoffs define the partitions. Records whose end time reaches or crosses the next boundary are removed from training/validation. Timestamps exactly on a cutoff belong to the later partition. Negative durations are treated as zero for this boundary test. Training caps are applied after purging. Both classes are required in all three partitions.

CTU-13 considers all 13 scenarios, retaining Normal and Botnet and removing Background records. Sampling uses seed 1729 per scene. The frozen caps are 4,000 except scene 7 at 630 and scene 11 at 3,020. The strict temporal/purge rule is then applied. Scene 7 has single-class validation/test partitions and scene 11 has single-class training. Their exclusions remain in the eligibility report. The final 11 scenes give 880 releases and 4,400 method rows.

The historical CTU runner consumed sampled frames in memory. The standalone runner caches those samples as CSV and rereads them with round-trip float precision to preserve the original numeric values. UNSW retains its historical default CSV parser.

Validation partitions establish eligibility and retain the original protocol. The runner does not tune parameters or thresholds on them or on test labels.

## Canonical method names

| Name in this repository | Manuscript name | Historical evidence key |
|---|---|---|
| `matched_flat` | Matched flat | `flat_matched_decoder` |
| `cc_egr` | CC-EGR | `budget_local_source_route` |
| `h3` | H3 | `H3_normalized_count` |
| `unrestricted` | Unrestricted | `full_source_query_route` |
| `shuffled` | Shuffled | `shuffled_10_mean` |

Matched flat means the same release and matched decoder without query-side source reranking. H3 replaces binomial-tail evidence with the leave-one-out high-risk proportion, using the same candidate restriction. Unrestricted applies the original endpoint score to the entire query window. Shuffled permutes source assignments while preserving their counts and uses the same CC-EGR restriction. Its reported metrics average ten independently evaluated permutations, never ten score vectors.

## Exact evaluation

Final orders use descending score and ascending immutable prepared-row index. Inside CC-EGR/H3 candidates the keys are endpoint score, base score and immutable index. AUC and AP are evaluated on unique rank scores derived from the resulting strict order. This avoids changing the tie convention across methods. Exact F1@budget selects exactly k records. It is not a threshold-based F1 that can select more than k tied scores.

Internal endpoint evidence still uses average ranks of the base scores divided by n + 1. This statistic and the final strict order have different tie rules deliberately. The leave-one-out binomial-tail score is a heuristic, not a calibrated hypothesis test.

Results first average seeds and privacy budgets within a scene/family-shard unit, then average units equally. Reported scene SD is the sample standard deviation across unit means. Paired differences compare identical unit, seed and epsilon records. Bootstrap intervals are descriptive marginal intervals over paired unit means, not independent-deployment guarantees or simultaneous intervals.

The frozen candidate sweep uses c/k in 1, 2, 3, 4 at 10% alert capacity. The alert sweep uses 5%, 10%, 20% with c = min(n, 2k). These are post-hoc sensitivity checks; the main setting remains fixed.

## Numerical provenance

The recorded experiment environment used Python 3.9.25, NumPy 2.0.1, pandas 2.3.3, SciPy 1.13.1 and scikit-learn 1.6.1. The standalone package is locally tested with Python 3.12.3 and the versions in `requirements-tested.txt`. Full-matrix numerical equivalence across all environments is not assumed.

Cache archive hashes need not match historical caches, whose metadata included runtime measurements. Compare numerical release payloads, split hashes, ranks and metrics. New runtimes describe the new machine only and should not be mixed with historical timing measurements.
