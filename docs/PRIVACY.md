# Privacy scope

## Protected training unit

For each host, source-role and destination-role class feature/count summaries are concatenated into one report. The whole report is clipped once to L2 radius B. One Gaussian vector is added to the sum of these clipped reports. Under add/remove report adjacency, the sum has L2 sensitivity at most B, not 2B. The implementation calibrates this release through zCDP using

```text
rho = (sqrt(log(1/delta) + epsilon) - sqrt(log(1/delta)))^2
sigma = B / sqrt(2*rho)
```

The role reports form one joint privacy unit. Their Gaussian release is not two independently budgeted releases. The detector is deterministic post-processing of this release and public configuration.

The adjacency is between report databases over a fixed host universe. Removing a host report leaves the other hosts' reports fixed. It is not a guarantee for removing a graph node and all its incident traffic, changing reports of its peers, hiding host existence, or hiding the query endpoints. Training-cap and benchmark-construction operations do not expand this adjacency claim.

## Fixed queries and post-processing

For the same auxiliary query window under neighboring training databases, CC-EGR uses only the released detector and the query window. It does not revisit private training reports. Its result therefore inherits the release's training privacy under those conditions.

Query features, endpoint IDs, source relationships and the fixed window are not protected by this guarantee. Endpoint evidence uses all records in the query window, including records beyond the final alert cutoff. Candidate restriction limits ordering changes, not which auxiliary records are read.

## Experiment artifacts are not production releases

These experiments use public datasets and published deterministic seeds. Revealing the noise seed with a private aggregate can reveal the underlying aggregate. Experiment caches, score dumps, split details and timing records are local artifacts for reproducibility, not an approved publication interface for confidential data.

The standard NumPy random generator and floating-point implementation are not hardened against privacy attacks on finite-precision mechanisms. Production use requires a vetted private-release implementation, appropriate secure randomness, protection of auxiliary data, and accounting for every released model. Repeating privacy budgets and seeds on a private dataset would require composition; the benchmark grid is not one privacy release.

## Ranking guarantee

Only ordering pairs within the candidate prefix can change. If the query contains P positives and N negatives, and the prefix contains Pc positives and Nc negatives, the absolute AUC change is at most Pc*Nc/(P*N), under the same strict-order convention. This is an AUC-change bound, not a bound on all pairwise inversions. It does not guarantee an increase in AP, F1 or AUC.
