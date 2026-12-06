# S1. Additional methods and diagnostic provenance

This note accompanies the PLOS ONE manuscript “Fusion admission control:
Selecting multimodal policies with a protected reference”. All paths below
are relative to the reproducibility archive. The main manuscript gives the
sampling design and interpretation; this note supplies the secondary
fixed-pool derivation and exact diagnostic source locations.

## Fixed-pool bounds

Policies and the pool are fixed before one uniform draw of n rows from N,
without replacement. Let L(M,s,z;a) be the smallest feasible integer
success count t in {z,...,M-s+z} for which
P{Hypergeom(M,t,s) >= z} >= a. Set L(M,s,0;a)=0.
This one-sided lower bound exceeds the true success count with probability
at most a. For J challengers allocate a=alpha/(2J).

For observed benefits b, harms h and decisive count k=b+h, define

$$q_L=\mathcal L(N,n,k;a)/N,$$

$$\theta_L=\min_{K\in\{k,\ldots,N-n+k\}}
\mathcal L(K,k,b;a)/K\quad(k>0),$$

and set theta_L=0 when k=0. Conditional on k, the sampled decisive rows
are a uniform subset of the K decisive pool rows. The feasible set contains
the actual unknown K. Minimising the conditional lower bound over this set
therefore preserves its conservatism. A union bound over all 2J tails gives
simultaneous coverage of both factors, without independence among rows.

The signed fixed-pool gain bound is

$$L_j^{FP}=\begin{cases}
q_L(2\theta_L-1),&\theta_L\ge 1/2,\\
2\theta_L-1,&\theta_L<1/2.
\end{cases}$$

The negative branch uses q<=1. Multiplying two lower factors is not a valid
signed bound when the benefit factor is negative.

Comparators are the marginal hypergeometric bound

$$[\mathcal L(N,n,b;a)-N+\mathcal L(N,n,n-h;a)]/N$$

and the range-[-1,1] Serfling bound

$$\overline X-\sqrt{2\{1-(n-1)/N\}\log(J/\alpha)/n}.$$

For a simultaneous pool bound L and n<N, the unsampled-complement bound is
[NL-(b-h)]/(N-n). The pool, complement and future population are distinct
targets. No outcome-guided redraw or stopping is permitted.

The implementation is `evaluation/framework/finite_population_gain.py`.
Locks and all outcomes are in `paper/verification/robustness_extension/`
(`finite_pool_draw.lock.json`, `finite_pool_results.json`). The audit script
`audit_final_evidence.py` independently checks the scalar hypergeometric
inversion; its historical local root is explicit in that script.

## Confidence-ranking diagnostic: source map

The 30 seeds are 0,...,29. Each script shuffles a list of all N indices with
Python random.Random(seed), trains on the first floor(N/2) and tests on the
remainder, without stratification. Frozen representations are cached;
standardisation and logistic heads are fitted on training rows only.
The generated-domain heads use max_iter=1000; the two image–text-domain
heads use max_iter=2000; all use random_state=42. No calibration labels
or admission rule are part of this separate diagnostic.

* Generated 1: `evaluation/experiments/robustness_multiseed.py`.
* Generated 2: `evaluation/experiments/it_incidents/robustness_multiseed.py`.
* CrisisMMD: `evaluation/experiments/public_crisismmd/robustness_multiseed.py`.
* MM-IMDb: `evaluation/experiments/public_mmimdb/robustness_multiseed.py`.
* Exact C/A/V and ranking-lift calculation:
  `evaluation/framework/fusion_diagnostics.py`.
* Fusion and deterministic class tie-breaking:
  `evaluation/framework/fusion.py`.
* All 120 partition summaries and source hashes:
  `paper/evidence/diagnostic_partitions.json`.

The opportunity set contains examples with at least one correct and one
incorrect modality. For each, subtract the fraction of correct modalities
from fractional correctness among maximum-confidence modalities, then
average. Confidence ties use absolute tolerance 1e-15 and zero relative
tolerance. Class argmax ties select the first fitted class; fusion ties
select the first class in the same probability-key insertion order.
Generated diagnostics restrict evaluation to two-degraded test examples;
CrisisMMD and MM-IMDb use their full test splits. The unchanged partition
summaries support the descriptive table; overlapping splits are not
independent studies. The manuscript's separate 40/30/30 admission study
uses a different protocol and must not be conflated with these results.

## Training and complete secondary outputs

`paper/verification/REPRODUCTION_DETAILS.txt` preserves detailed schedules
moved from the main text. Frozen native protocols and prediction files are
in `paper/evidence/native_mvsa/` and
`paper/evidence/robustness_extension/seed-{17,29,43,71,101}/`.
The entire additional paired/sequential audit is in
`paper/evidence/reviewer_strengthening_v1/`, including
`benchmark_score_comparison.json`, `score_simulation.json`,
`joint_sequential_replays.json`, `sequential_drift.json`, raw simulation
counts and joint outcome matrices. No negative results are omitted.
