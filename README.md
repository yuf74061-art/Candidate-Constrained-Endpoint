# CC-EGR

Reference implementation for **Candidate-Constrained Endpoint Reranking for Privacy-Preserving Security Alert Prioritization**.

CC-EGR reranks a detector-defined candidate prefix using source-host evidence. It preserves candidate membership, the order outside the prefix, and all cross-boundary ordering relationships. The released base detector uses jointly clipped host reports and a single Gaussian release. This repository implements the prototype detector used in the manuscript, not a neural-network replacement.

[Chinese instructions](README_zh.md) | [Experiment protocol](docs/PROTOCOL.md) | [Privacy scope](docs/PRIVACY.md)

## Quick start

Python 3.10 or later is required. A CPU is sufficient.

```bash
python -m venv .venv
```

Activate `.venv` with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then run

```bash
python -m pip install -e ".[test]"
python -m pytest
python -m cc_egr.demo
```

The demo uses synthetic records and does not download any dataset. For the versions used in local verification, install `requirements-tested.txt` before installing this package.

## Check the paper's numerical results without raw data

```bash
python -m cc_egr.summarize --input reference_results --output reports/reference
```

`reference_results/` contains selected per-run numerical results from the frozen experiments, with provenance hashes. It contains no flow features, endpoint identifiers, release caches or credentials. These files reproduce result aggregation; they are not a substitute for rerunning the mechanism on the original data.

The following CTU-13 values are macro means over 11 eligible scenes, four privacy budgets and 20 seeds.

| Method | AUC | AP | F1@10% |
|---|---:|---:|---:|
| Matched flat | 0.7648 | 0.6010 | 0.4135 |
| Shuffled | 0.7626 | 0.5726 | 0.3948 |
| H3 | 0.7674 | 0.6341 | 0.4307 |
| CC-EGR | 0.7673 | 0.6321 | 0.4282 |
| Unrestricted | **0.8335** | **0.7640** | **0.5167** |

The main UNSW-NB15 AP gain over Matched flat is about 2.86 percentage points. The CTU-13 gain is about 3.10 points. H3 is competitive, and Unrestricted performs better on CTU-13. Strict-temporal UNSW results and all unfavorable scene-level results are retained. The contribution is explicit control of the scope of endpoint-assisted reranking, not universal performance dominance.

## Reproduce experiments from raw data

Obtain the original datasets under their providers' terms. Raw traffic is not distributed here.

- [UNSW-NB15 official dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Use original raw shards 2, 3 and 4, not the prepackaged training/test CSVs.
- [CTU-13 official dataset](https://www.stratosphereips.org/datasets-ctu13). Use the labeled bidirectional `.binetflow` files in scenario directories 1 through 13.

Arrange the uncompressed files as follows.

```text
data/raw/unsw/UNSW-NB15_2.csv
data/raw/unsw/UNSW-NB15_3.csv
data/raw/unsw/UNSW-NB15_4.csv
data/raw/ctu/1/<scenario-file>.binetflow
...
data/raw/ctu/13/<scenario-file>.binetflow
```

Prepare the frozen benchmark samples and record input checksums.

```bash
python -m cc_egr.prepare --dataset unsw --raw-root data/raw/unsw --output data/prepared/unsw
python -m cc_egr.prepare --dataset ctu --raw-root data/raw/ctu --output data/prepared/ctu
```

Run all three protocols. Defaults are epsilon 1, 2, 4, 8 and seeds 0 through 19.

```bash
python -m cc_egr.run --protocol unsw-main --prepared data/prepared/unsw --output runs/unsw-main --sensitivity
python -m cc_egr.run --protocol unsw-temporal --prepared data/prepared/unsw --output runs/unsw-temporal
python -m cc_egr.run --protocol ctu-temporal --prepared data/prepared/ctu --output runs/ctu-temporal
```

For a short check, add `--scene unsw_nb15_s2_analysis --epsilons 4 --seeds 0` to an UNSW command. `--prepare-only` checks eligibility and writes the selected experiment matrix without training or releasing a detector.

Rerunning an unchanged command skips checksum-verified complete jobs. Adding `--sensitivity` later reuses stored releases. Each job has its own CSV, ten raw shuffle trials, log and completion marker. Ordinary job failures are recorded and the runner continues. Changed inputs, corrupted caches, incompatible environments and confinement violations stop the run. Use a new output directory after code or environment changes; do not mix results.

`status.json` reports the current invocation. A completed subset is explicitly named `COMPLETE_SELECTION`, not a completed full paper matrix. `combined_runs.csv` combines completed jobs in that output directory. `data/`, `runs/` and `reports/` are ignored by Git.

Summarize a fresh run and compare its actual completed configurations with the archived evidence.

```bash
python -m cc_egr.summarize --input runs/unsw-main --output reports/unsw-main --reference reference_results
```

This also gathers per-job candidate and alert sweeps. `coverage.csv` distinguishes a subset from the complete formal matrix. A matching subset does not imply that unrun configurations were reproduced.

## Repository map

| Location | Purpose |
|---|---|
| `src/cc_egr/privacy.py`, `detector.py` | Joint host-report release and matched base detector |
| `src/cc_egr/ranking.py`, `metrics.py` | CC-EGR, H3, unrestricted control, strict-order evaluation |
| `src/cc_egr/data.py`, `prepare.py` | Bounded features, frozen sampling and splits |
| `src/cc_egr/run.py` | Reproducible, resumable experiment execution |
| `src/cc_egr/summarize.py` | Macro results and paired descriptive intervals |
| `configs/formal.json` | Human-readable frozen experiment settings |
| `reference_results/` | Numerical evidence accompanying the manuscript |
| `tests/` | Mechanism, data, ranking and reproduction checks |

## Important use conditions

The privacy unit is one bounded training host report, under add/remove adjacency and a fixed host universe. Query flows and endpoint IDs are auxiliary inputs outside that guarantee. The whole fixed query window is used to compute endpoint evidence. This is a batch-ranking experiment, not a streaming or query-private system.

Published experiment seeds make public-data runs reproducible. They are not appropriate for deploying a Gaussian mechanism on confidential data. Do not publish noise seeds, noise realizations, raw reports or the experiment caches for a real private release. The implementation uses a numerical pseudorandom generator and is not a hardened privacy library. See [privacy scope](docs/PRIVACY.md).

## Attribution and licensing

This repository accompanies work by Shihao Feng. It makes no claim of conference acceptance. No paper DOI or final author list is assigned here.

No software license has been selected in this snapshot. Dataset and dependency licenses remain with their respective owners. A public repository alone does not grant a general software reuse license.
