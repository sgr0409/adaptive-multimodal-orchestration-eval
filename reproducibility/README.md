# Multimodal admission-control reproducibility artifacts

Version **plos-reproducibility-2026-12-06-r2**, 6 December 2026.

[Download the code-and-data ZIP](plos-reproducibility-2026-12-06-r2-public.zip).
The ZIP contains 3,460 files (about 53 MB): paired predictions and counts,
all calibration/test split manifests and protocols, Tango implementation,
shared-outcome sequential and reversal simulations, every reported audit,
verification scripts, full framework/experiment/test sources, and generated inputs.
The manuscript text and PDF are not included in this public distribution.
The archive is the authoritative versioned snapshot; older files on the
repository's default branch describe earlier study versions.

## Verify from a fresh directory

Unzip, create a Python environment, install `requirements-replay.txt`, then run:

```sh
python VERIFY.py
```

This checks the complete internal SHA256 manifest, saved paired counts and
accuracies, all benchmark Tango decisions, all 180 original simulation rows,
nine vector/stepwise sequential comparisons and the unit suite. Verification
before publication passed: **47 tests passed; two optional tests skipped**.
The outer archive hash is in [SHA256SUMS.txt](SHA256SUMS.txt).

## Supporting notes

* [S1: Fixed-pool methods and diagnostic source map](supporting/S1_additional_methods.md)
* [S2: Complete inspired-policy formulas and training details](supporting/S2_policy_details.md)
* [S3: Secondary numerical and comparison tables](supporting/S3_secondary_tables.md)

Prediction-level replay is self-contained. Full retraining requires the
third-party datasets, pretrained weights and pinned upstream implementations
specified in the archive. Third-party raw media/features and task-trained
weights are not redistributed. Original absolute paths inside historical
locks are provenance; supported portable entry points resolve archived copies.
No DOI, universal statistical dominance or population-independence validation
is claimed. All negative findings are retained.
