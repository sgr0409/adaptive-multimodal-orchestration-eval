# S2. Policy construction and training details

This note preserves the full policy specification moved from the main text.
Citation keys refer to the accompanying references.bib; frozen protocols
and source code are authoritative.

## Complete fusion-policy specification


The following six policies share modality probability vectors in the
first five domains. The native MVSA models described in the main text train separate encoders.


* **Equal weighting (EW)**, the reference: the average of the
modality vectors.

* **Confidence weighting (CW)**: weights proportional to $c_m^3$,
where $c_m$ is the modality's maximum class probability. The exponent was
chosen on Domain 1 and frozen for all other domains; Domain 1 is therefore
a development domain.

* **Stacking**: a logistic-regression meta-classifier on the
concatenated modality vectors [bibliography keys: wolpert1992stacked]; MIntRec2.0 also
includes maximum probabilities and entropies.

* **Learned gating**: a small network (one hidden layer of eight
units) that maps modality confidences to softmax weights, trained with
class-balanced cross-entropy on the fused output, using Adam for
300 epochs at learning rate 0.01 [bibliography keys: jacobs1991adaptive]. MIntRec2.0
uses a different, hard router: class-balanced logistic regression predicts
which modality to select from all modality probabilities, maxima, and
entropies. Its training target is a correct modality when one exists, with maximum
probability breaking ties; if all modalities are wrong, the most
confident one is used. It returns that modality's vector rather than
a soft mixture. We distinguish these implementations because the
MIntRec2.0 experiment uses a different architecture from the soft-gating
experiments.

* **QMF-inspired fusion**: following QMF [bibliography keys: zhang2023provable], each
modality receives a confidence equal to its predicted probability of being
correct, estimated from its own uncertainty features (maximum probability,
normalised entropy, and top-two margin) by a logistic head; the weighted
modality log-probabilities are summed.

* **PDF-inspired**: following Predictive Dynamic Fusion
[bibliography keys: cao2024predictive], a ridge head predicts each modality's
cross-entropy loss from the same features; the modality's own confidence
$\exp(-\hat\ell_m)$ is added to its share of the other modalities' predicted
loss, rescaled by relative inverse entropy, and normalised. Specifically, with normalised entropy $e_m$, clipped
predicted loss $\widehat\ell_m\ge\varepsilon$ and $T=\sum_r\widehat\ell_r$,

$$

u_m=\exp(-\widehat\ell_m)+(T-\widehat\ell_m)/\max(T,\varepsilon),\qquad
r_m=\frac{1/\max(e_m,\varepsilon)}{\max_r[1/\max(e_r,\varepsilon)]},

$$


$$

w_m=\frac{u_mr_m}{\max(\sum_r u_rr_r,\varepsilon)},\qquad
p_{\mathrm{PDF-i}}=\sum_m w_mp_m,\qquad\varepsilon=10^{-8}.

$$

Each loss head is ridge regression with penalty one on standardised features.

QMF and PDF were proposed with different encoder training and confidence
objectives. Our QMF-inspired candidate substitutes a correctness head for
QMF's energy-based uncertainty and ranking objective; it is an uncertainty-weighted logarithmic pool, not a reproduction of QMF. The PDF-inspired candidate
predicts loss from output statistics instead of learned representations,
and substitutes inverse entropy for its relative calibration mechanism.
These are inexpensive, related challengers under a common probability
interface. Their performance cannot establish a ranking against the
published end-to-end methods, whose guarantees do not automatically
transfer to these substitutions.

For the four corruption domains, learned fusion heads are fitted on
five-fold out-of-fold modality predictions within the training split.
Modality models are then refitted on that entire split for calibration and
test. Base logistic regressions use a maximum of 2{,}000 iterations;
stacking uses balanced class weights and 1{,}000 iterations; correctness
heads use 1{,}000 iterations and loss heads use ridge regularisation 1.0.
MIntRec2.0 instead uses a dialogue-disjoint training/meta-training hold-out
as described below, with class-balanced logistic regressions ($C=1$,
1{,}500 iterations). The distinct meta-training procedures are retained in the protocols.

