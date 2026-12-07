# Multimodal Fusion Admission Control Evaluation

Evaluation code and recorded results for the manuscript **“Fusion Admission
Control: Selecting Multimodal Policies with a Protected Reference.”** The
current local manuscript is being revised for **PLOS ONE**, following the
MAKE preparation. This is a working research revision, not a claim of
submission, acceptance or publication.

The study asks when a proposed fusion policy should replace a named
reference, and when insufficient calibration evidence should leave that
reference unchanged. It compares fixed fusion policies, calibration-accuracy
selection, and CAV-Portfolio across six domains:

| Domain | Modalities | Evaluation setting |
| --- | --- | --- |
| Equipment triage | Text, rendered image, telemetry | Generated data with controlled degradation |
| IT incident triage | Text, rendered image, telemetry | Generated data with controlled degradation |
| CrisisMMD | Text, image | Naturally sourced content with injected corruption |
| MM-IMDb | Text, image | Naturally sourced content with injected corruption |
| MIntRec2.0 | Text, audio, video | Official benchmark split; no injected corruption |
| MVSA-Single | Text, image | Native QMF/PDF evaluation with five training seeds |

The original challenger library contains confidence weighting, stacking,
and learned gating/routing. The extended library adds probability-level
candidates inspired by QMF and Predictive Dynamic Fusion (PDF). Both use
equal weighting as the protected reference. S-CAVA provides a sequential
alternative for accumulating paired evidence.

## Setup and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Dataset preparation and domain-specific experiments live under `data*/`
and `experiments/`. Full training evaluations require the appropriate
benchmark data and pretrained feature encoders; the unit tests do not
require downloading those datasets.

The companion manuscript is maintained in
[ai-spm-guardrail-paper](https://github.com/sgr0409/ai-spm-guardrail-paper),
under `adaptive-multimodal-orchestration/plos/`. That preparation contains
the current PLOS ONE source, PDF, supporting information, figures,
compact evidence, and statistical-rule replays. Earlier preparations are
retained separately.

## Historical development notes

The following dated notes describe earlier stages. Current five-seed results
and final review records are in the companion `plos/verification/` directory.

### Retrospective baseline and dialogue audit (27 November 2026)

The current local revision adds optional per-example prediction export to
`experiments/mintrec2_sota_adapted.py` (`--prediction-output FILE.npz`),
unimodal test baselines, and a reference selected by unimodal accuracy on
the training meta-subset. The original two libraries and their selections
are unchanged. All these additions remain post-hoc.

The rerun reproduces the archived deterministic accuracies and paired
counts. Text alone reaches **42.25%**, exceeding EW (28.04%), the router
(32.32%) and the QMF-inspired head (40.09%). No challenger is admitted
against the stronger text reference. Thus gains over EW are not evidence
of competitive fusion performance.

`framework/grouped_gain_bounds.py` implements standard weighted-stratum
Hoeffding and independent-unit empirical Bernstein bounds for paired gains.
Inputs may be dialogue means, changing the target to equal-dialogue
utility. The companion paper's audit resamples whole dialogues for its
pointwise descriptive bootstrap intervals; the conservative calibration
bounds using 125 development dialogues admit nothing over EW. Neither
procedure turns reused data into independent prospective validation.

The paper project contains reproducible audit scripts, predictions,
provenance, minimum-gain threshold comparisons and remaining-work status.
Original end-to-end QMF/PDF training and a fresh prospective evaluation
remain outstanding; probability-level inspired heads are not reproductions.
Local changes are not represented as publicly released until pushed.

## CAV-Portfolio: fixed-sample admission

`framework/cav_portfolio_guard.py` selects among fixed challengers using
paired outcomes against a reference. A benefit means only the challenger
is correct; a harm means only the reference is correct. Neutral outcomes
include agreements and disagreements where both policies are wrong.

For each challenger, population accuracy gain factorises as
`G = q * (2 * theta - 1)`, where `q` is the decisive-event probability and
`theta` is the benefit probability conditional on a decisive event. The
implementation combines separate one-sided Clopper–Pearson lower bounds
for these probabilities, with Bonferroni correction over both components
and all declared challengers.

A challenger is admitted only when it has at least five decisive examples
and a positive product. The selector chooses the largest positive
certificate, using declared candidate order for exact ties. Otherwise it
reproduces the reference's predictions and probabilities.

**Certificate scope:** under fixed policies independent of an i.i.d.
calibration sample, the product is a simultaneous population-gain lower
bound for **admitted challengers**. A negative value stored in
`lower_accuracy_gain` is a screening score, not generally a valid negative
gain lower bound. The guarantee does not require every realised test gain
to exceed its calibration certificate, and it does not control macro-F1
or subgroup accuracy.

A positive certificate `G_L` also yields a local paired-outcome
total-variation radius `G_L / 2`. This does not establish that an actual
deployment shift falls within that radius or protect against arbitrary
shift. Exact reference fallback preserves the reference under any
input distribution.

```bash
python experiments/cav_portfolio_multidomain.py
python experiments/cav_portfolio_independent_calibration.py
python experiments/cav_portfolio_evidence_sensitivity.py
python experiments/cav_portfolio_certificate_audit.py
```

The 50/50 study uses out-of-fold modality predictions and a second
meta-learner cross-fit. It is descriptive because folds share training
data. The 40/30/30 study separates model training, calibration, and final
testing within each partition. Test outcomes are not used to choose the
portfolio path. Neither disjointness nor class stratification alone
establishes the theorem's i.i.d. population-sampling assumptions.

Partition evidence and metrics are recorded in:

- `experiments/results/cav_portfolio_multidomain.json`
- `experiments/results/cav_portfolio_independent_calibration.json`
- `experiments/results/cav_portfolio_evidence_sensitivity.json`
- `experiments/results/cav_portfolio_certificate_audit.json`

The certificate audit in this repository compares CAV with Hoeffding.
The revised manuscript adds exact paired testing and a specified empirical
Bernstein bound through stored-count replays in its source package. Exact
paired testing also admits challengers in all 60 generated-domain
partitions and admits more of the small extended-library image–text gains.
The two-part certificate is therefore not claimed to be necessary or
optimal for detecting improvement.

## Quality-aware challengers: inspired implementations

`framework/sota_adapted_fusion.py` contains two related challengers that
consume the same frozen modality probability vectors as the other policies:

- **QMF-inspired (`qmf_style`)** fits a correctness-probability head on
  maximum probability, normalised entropy, and top-two margin, then pools
  weighted modality log-probabilities. It substitutes this head for QMF's
  energy-based uncertainty and ranking objective.
- **PDF-inspired (`pdf_style`)** predicts modality cross-entropy loss with
  ridge heads and combines derived confidence terms with inverse-entropy
  weighting. Its loss features and relative calibration differ from the
  original PDF model.

These are not reproductions of the published end-to-end QMF/PDF models;
their results do not establish state-of-the-art performance against those
models. Internal class and artifact names retain the `_style` identifiers
for compatibility with the recorded evaluations.

```bash
python experiments/sota_adapted_baselines.py
```

This reruns the four-domain 40/30/30 protocol, retaining the original
three-challenger portfolio and adding the extended five-challenger library.
It also evaluates naive calibration-accuracy selection for both libraries.
The complete artifact is `experiments/results/sota_adapted_baselines.json`.

## MIntRec2.0: original locked protocol and post-hoc extension

`experiments/cav_portfolio_mintrec2_external.py` evaluates the original
three-challenger library on the official text/audio/video splits. The
original protocol was hashed before its first test evaluation; its
settings are in `experiments/protocols/mintrec2_external_locked.json`.
The selector reads development labels, and the original script reads test
labels only after selector fitting.

MIntRec2.0 uses a **hard logistic-regression router**, rather than the small
soft gate used in the four corruption domains. Fusion heads are trained
on a dialogue-disjoint hold-out within the official training split; base
models are then refitted on the full training split. This is a different
gating implementation, not a replication of the soft-gate architecture.

Obtain the official TSV splits and WavLM/Swin features from the benchmark
providers; they are not redistributed here. The feature preparation
script is `experiments/summarize_mintrec2_features.py`. Before either
MIntRec2.0 evaluation, use single-threaded numerical libraries:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python experiments/cav_portfolio_mintrec2_external.py \
  --data-dir <MIntRec2.0>/in-scope \
  --audio experiments/results/mintrec2_wavlm_summary.npz \
  --vision experiments/results/mintrec2_swin_summary.npz \
  --protocol experiments/protocols/mintrec2_external_locked.json \
  --output experiments/results/cav_portfolio_mintrec2_external.json
python experiments/mintrec2_sota_adapted.py \
  --data-dir <MIntRec2.0>/in-scope \
  --audio experiments/results/mintrec2_wavlm_summary.npz \
  --vision experiments/results/mintrec2_swin_summary.npz
```

The deterministic recorded evaluation gives reference accuracy `0.2804`
and learned-routing accuracy `0.3232`, with development evidence of 71
benefits and 41 harms. Earlier multi-threaded runs produced different test
metrics; use the metrics and paired counts from the same artifact.
Single-thread settings improve reproducibility in the recorded environment
but do not promise bit-identical results across platforms.

The expanded script adds the inspired challengers and reports exact
McNemar tests and paired bootstrap intervals. Its QMF-inspired candidate
reaches test accuracy `0.4009`. The extension was designed after the
original evaluation, so it is **post-hoc**: its test set is not a fresh
hold-out, and candidate exploration is not undone by freezing a final
library. The archived utterance-level test intervals and p-values are nominal,
descriptive calculations; they do not account for dialogue clustering.
The current paper revision adds whole-dialogue resampling and unimodal
controls as described above; its cluster results do not validate the
archived utterance-level certificate assumptions.

Artifacts:

- `experiments/results/cav_portfolio_mintrec2_external.json`
- `experiments/results/mintrec2_sota_adapted.json`

## S-CAVA: sequential admission

`framework/sequential_cav_admission.py` accumulates a fixed mixture of
likelihood-ratio e-processes over decisive paired outcomes. Neutral
outcomes do not change the e-value. At the first threshold crossing
`E >= J / alpha`, it selects the crossing challenger with the largest
e-value and freezes that choice.

The familywise guarantee controls admission of challengers whose benefit
probability, conditional on the observed history and a decisive event,
is at most one half at each step. It requires this conditional null in
the observed label order, including the effect of delayed or selectively
acquired labels. Optional stopping is allowed under that assumption;
arbitrary label arrival alone does not establish it. The e-value is not
a gain magnitude certificate, and the rule does not revoke an admitted
policy after later deterioration.

```bash
python experiments/sequential_cav_admission_audit.py
```

`experiments/results/sequential_cav_admission_audit.json` records 12,000
randomised replays and 40,000 fair-null streams. The null false-admission
rates are `3.215%` and `3.41%`, consistent with the 5% bound in those
simulations. Replays independently permute each challenger's stored
counts; they are not joint example-level production traces. Some
CrisisMMD replay orders admit a challenger, so the audit should not be
summarised as no admissions on natural content.

## Reading the evidence

- Repeated partitions overlap and measure split sensitivity, not independent
  replication. Do not pool them into an independent-replication claim.
- Generated-domain headline accuracy uses the two-degraded-modality test
  subset, while calibration uses the full mixture. The certificate does
  not establish a subgroup gain; full-test metrics are stored separately.
- Naturally sourced image–text content has injected degradation. The
  experiments do not provide prospective natural-failure validation.
- The candidate's predictive gain and the admission rule's decision are
  different outcomes. Fallback can protect a reference while leaving useful
  gains unclaimed; admission does not imply the best policy was selected.
- Recorded result files under `experiments/**/results/` provide the evidence
  for manuscript numbers. Keep protocol, numerical environment, metrics,
  and paired counts consistent when reporting them.

## Earlier H-CAV local ablation

`framework/cav_guard_fusion.py` retains the earlier global and hierarchical
ablations. The global stage enables confidence weighting from a uniform
Beta-prior benefit/harm calculation. The local stage fits a logistic benefit
score on decisive switches and calibrates a predeclared score-threshold
grid with minimum evidence and Bonferroni-corrected exact benefit bounds.
These are separate procedures from CAV-Portfolio.

The 50/50 cross-fitted evidence is descriptive. Independent-calibration
interpretations require the assumptions documented in the implementation;
disjointness alone is not sufficient. The pooled 40/30/30 experiment and
leave-one-domain-out experiment are retained for comparison.

```bash
python experiments/cav_guard_multidomain.py
python experiments/cav_guard_pooled_independent_calibration.py
python experiments/cav_guard_leave_one_domain_out.py
```

Artifacts:

- `experiments/results/cav_guard_multidomain.json`
- `experiments/results/cav_guard_pooled_independent_calibration.json`
- `experiments/results/cav_guard_leave_one_domain_out.json`

In the leave-one-domain-out experiment, task-specific base models use the
target domain's training split, but guard training and calibration use only
the other three domains. The reserved target calibration split is unused.
This tests transfer of a fusion-control policy, not zero-shot task transfer.

## CAV diagnostic

For equal weighting (EW) and positive convex confidence weighting (CW),
with consistent tie handling and unique modality argmaxes, the diagnostic
computes the accounting identity:

```text
Acc(CW) - Acc(EW) = C * A * V
```

Here `C` is the modality-conflict rate, `A` the share of conflicts where CW
changes the EW prediction, and `V` the mean paired correctness difference
on those switches. The unanimity premise need not hold for unrestricted
stackers or routers. The identity is not a causal explanation.

```bash
python experiments/reliability_complementarity_decomposition.py \
  --root /path/to/adaptive-multimodal-orchestration-eval \
  --resamples 10000 \
  --permutations 5000 \
  --output experiments/results/reliability_complementarity_decomposition.json
```

`framework/fusion_diagnostics.py` also supplies the per-partition
factorisation in the four `robustness_multiseed.py` experiments. The older
50/50 diagnostic and the 40/30/30 selection study have different data
allocations; their numerical gains should not be combined.

## License

MIT — see [LICENSE](LICENSE).
