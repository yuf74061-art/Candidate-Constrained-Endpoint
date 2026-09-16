# Repository verification

This file records local checks of the standalone implementation. It does not describe a new full experimental campaign.

## Completed checks

- Editable installation succeeds in a separate Python 3.12.3 environment using locally available dependencies.
- 263 core, data, runner and summary tests pass under `requirements-tested.txt`. Static checks report no undefined names or unused imports.
- The extracted release mechanism, decoder and rerankers were compared directly with the frozen implementations on synthetic fixtures. 712 numerical arrays were byte-identical, and 120 metric dictionaries were identical.
- The three consolidated UNSW adapters were checked against their original adapters using synthetic inputs. The serialized prepared outputs matched byte for byte.
- Raw UNSW shard 2 matches its frozen SHA-256 checksum. Preparing that shard produces the eight expected evaluation units with the original sample sizes.
- At epsilon 4 and seed 0, the new UNSW main runner reproduces all 40 unit/method measurements for that shard. Maximum absolute differences are 4.45e-16 for AUC, 1.12e-16 for AP and 1.05e-16 for F1, within floating-point roundoff.
- The corresponding 40 strict-temporal unit/method AUC, AP and F1 values match the frozen CSV values exactly in the tested environment.
- Synthetic CTU checks verify that the prepared CSV cache preserves the in-memory numeric feature values through round-trip float parsing. The UNSW parser is unchanged.
- Repeating the strict-temporal command skips all eight completed release jobs. Tests also cover cache tampering, late sensitivity evaluation without a new release, and continuing after an ordinary job failure.
- The reference result aggregation covers 25 UNSW main units, 25 UNSW strict-temporal units and 11 CTU scenes. Their macro means match the archived expected values. The reference data contain 24,400 method rows, representing 4,880 release configurations.

## Not claimed by these checks

The complete epsilon/20-seed matrix has not been rerun during repository preparation. CTU raw-data execution has not been repeated locally because the original full raw scenes are not present here. Archived CTU results, synthetic parser tests and the common strict runner are included, but they do not constitute an independent full CTU replication.

No runtime equivalence across machines is asserted. Tests do not establish a production-grade numerical DP implementation. The privacy assumptions and deployment cautions are documented separately in `PRIVACY.md`.
