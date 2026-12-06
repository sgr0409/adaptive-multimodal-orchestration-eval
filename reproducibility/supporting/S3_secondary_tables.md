# S3. Secondary comparison and result tables

These tables were moved from the main manuscript to reduce duplication.
No values or experimental decisions were changed. Accuracies and macro-F1
are fractions; gains are percentage points. The corresponding JSON evidence
and generated TeX rows remain in the accompanying archive.

## S3.1 Relationship to prior approaches

| Line of work | Primary question | Relation to this study |
|---|---|---|
| Quality-aware fusion (QMF, PDF, TMC) | How should modalities of varying quality be fused? | Supplies candidate predictors |
| Model selection | Which trained model is best on held-out data? | Reference-relative certification adds an explicit replacement decision |
| Dynamic classifier selection | Which classifier handles this input? | Per-input rather than whole-policy choice |
| Selective and conformal methods | When should a prediction be made, deferred or withheld? | General risk control can also select whole policies |
| Safe policy improvement | When may a baseline control policy be replaced? | Conceptual precursor; CPC also considers action-induced shift |
| Reliability permutation | Does a frozen model use its reliability scores? | Diagnostic evidence complements admission |
| This study | Is there sufficient statistical evidence to replace the reference with a fusion policy? | Paired gain certificate with fixed-sample and sequential rules |

Citations for each approach are in the main Related work section.

## S3.2 Full-test mixture accuracy

Mean over the same 30 overlapping 40/30/30 partitions as the main benchmark.
For generated domains this is the full mixture, unlike the challenging
subset in the main accuracy table. It does not establish i.i.d. sampling.
Source: `paper/generated/overall_rows.tex` and
`paper/evidence/sota_adapted_baselines.json`.

| Domain | EW | CW | CAV original library | CAV extended library |
|---|---:|---:|---:|---:|
| Generated 1 | 0.9508 | 0.9707 | 0.9990 | 0.9987 |
| Generated 2 | 0.9656 | 0.9848 | 0.9987 | 0.9987 |
| CrisisMMD | 0.6016 | 0.5992 | 0.6016 | 0.6048 |
| MM-IMDb | 0.8328 | 0.8321 | 0.8328 | 0.8334 |

## S3.3 MIntRec2.0 deterministic counts and metrics

B and H are paired development counts on 1,106 utterances. Test metrics use
2,033 utterances. Only CW, stacking and routing were in the original locked
library; QMF-inspired and PDF-inspired candidates were added retrospectively.
The main manuscript retains the stronger-reference and dialogue-bootstrap
comparison. Source: `paper/generated/mintrec_rows.tex` and
`paper/evidence/mintrec2_sota_adapted.json`.

| Policy | B | H | Accuracy | Macro-F1 | Gain over EW (pp) |
|---|---:|---:|---:|---:|---:|
| Reference | -- | -- | 0.2804 | 0.2352 | -- |
| Confidence weighting | 3 | 28 | 0.2597 | 0.2165 | -2.07 |
| Stacking | 70 | 69 | 0.2868 | 0.2642 | +0.64 |
| Learned routing | 71 | 41 | 0.3232 | 0.2716 | +4.28 |
| QMF-inspired | 111 | 19 | 0.4009 | 0.3385 | +12.05 |
| PDF-inspired | 15 | 10 | 0.2818 | 0.2362 | +0.15 |
