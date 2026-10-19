"""Decision-level adaptations of two quality-aware dynamic fusion methods.

QMF (Zhang et al., ICML 2023) and PDF (Cao et al., ICML 2024) are end-to-end
methods: they train modality encoders jointly with an uncertainty- or
loss-predicting confidence head and fuse modality logits with dynamic,
per-example weights. This study's candidates all consume the same frozen
per-modality probability vectors, so we keep each method's weighting rule
and train only its confidence head on the same out-of-fold training
predictions that stacking and learned gating use. These are adaptations of
the weighting rules, not reproductions of the original end-to-end models.

QMFStyleFusion: each modality's confidence is the probability that the
modality is correct, predicted from its own uncertainty features
(max-probability, normalized entropy, margin) by a logistic head. QMF
regularizes its confidence to rank per-sample losses consistently; a
correctness classifier is the decision-level analogue. Weighted modality
log-probabilities are summed, as QMF sums weighted logits.

PDFStyleFusion: a ridge head predicts each modality's cross-entropy loss
from the same features. Mono-confidence is exp(-predicted loss); holo-
confidence is the share of the predicted loss carried by the other
modalities; their sum is the co-belief. Relative calibration rescales each
co-belief by the modality's inverse entropy relative to the most certain
modality, and the normalized result weights the probability vectors.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_EPS = 1e-8


def _labels_of(modality_results):
    return sorted(modality_results[0]["probs"].keys())


def _prob_matrix(modality_results, labels):
    return np.array([[r["probs"][l] for l in labels] for r in modality_results])


def _uncertainty_features(probs):
    """Per-modality [max-probability, normalized entropy, top-2 margin]."""
    clipped = np.clip(probs, _EPS, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=-1) / np.log(probs.shape[-1])
    ordered = np.sort(probs, axis=-1)
    margin = ordered[..., -1] - ordered[..., -2]
    return np.stack([probs.max(axis=-1), entropy, margin], axis=-1)


def _result(name, labels, fused):
    fused = np.asarray(fused, dtype=float)
    fused = fused / fused.sum()
    best = int(np.argmax(fused))
    return {
        "modality": name,
        "label": labels[best],
        "confidence": float(fused[best]),
        "probs": {l: float(p) for l, p in zip(labels, fused)},
    }


class _PerModalityHeads:
    """Fit one head per modality on (uncertainty features -> target)."""

    def __init__(self, make_head):
        self.make_head = make_head
        self.labels_ = None
        self.heads_ = None

    def _arrays(self, modality_results_list):
        probs = np.array([
            _prob_matrix(mr, self.labels_) for mr in modality_results_list
        ])
        return probs, _uncertainty_features(probs)

    def fit_heads(self, modality_results_list, y, target_fn):
        self.labels_ = _labels_of(modality_results_list[0])
        probs, feats = self._arrays(modality_results_list)
        y_idx = np.array([self.labels_.index(l) for l in y])
        self.heads_ = []
        for m in range(probs.shape[1]):
            target = target_fn(probs[:, m, :], y_idx)
            head = self.make_head()
            head.fit(feats[:, m, :], target)
            self.heads_.append(head)
        return self


class QMFStyleFusion(_PerModalityHeads):
    def __init__(self):
        super().__init__(lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ))
        self._constant = None

    def fit(self, oof_modality_results_list, y):
        def correct(probs, y_idx):
            return (probs.argmax(axis=1) == y_idx).astype(int)

        self.labels_ = _labels_of(oof_modality_results_list[0])
        probs, feats = self._arrays(oof_modality_results_list)
        y_idx = np.array([self.labels_.index(l) for l in y])
        self.heads_, self._constant = [], []
        for m in range(probs.shape[1]):
            target = correct(probs[:, m, :], y_idx)
            if target.min() == target.max():
                # A modality that is always (or never) correct in training
                # gets a constant confidence instead of a degenerate fit.
                self.heads_.append(None)
                self._constant.append(float(target[0]))
                continue
            head = self.make_head()
            head.fit(feats[:, m, :], target)
            self.heads_.append(head)
            self._constant.append(None)
        return self

    def weights(self, modality_results):
        probs = _prob_matrix(modality_results, self.labels_)
        feats = _uncertainty_features(probs)
        conf = np.array([
            const if head is None else head.predict_proba(feats[m:m + 1])[0, 1]
            for m, (head, const) in enumerate(zip(self.heads_, self._constant))
        ])
        return conf / max(conf.sum(), _EPS)

    def predict(self, modality_results):
        probs = _prob_matrix(modality_results, self.labels_)
        w = self.weights(modality_results)
        fused_logits = (w[:, None] * np.log(np.clip(probs, _EPS, 1.0))).sum(axis=0)
        fused = np.exp(fused_logits - fused_logits.max())
        return _result("qmf_style_fusion", self.labels_, fused)


class PDFStyleFusion(_PerModalityHeads):
    def __init__(self):
        super().__init__(lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)))

    def fit(self, oof_modality_results_list, y):
        def cross_entropy(probs, y_idx):
            return -np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], _EPS, 1.0))

        return self.fit_heads(oof_modality_results_list, y, cross_entropy)

    def weights(self, modality_results):
        probs = _prob_matrix(modality_results, self.labels_)
        feats = _uncertainty_features(probs)
        loss = np.array([
            max(float(head.predict(feats[m:m + 1])[0]), _EPS)
            for m, head in enumerate(self.heads_)
        ])
        mono = np.exp(-loss)
        holo = (loss.sum() - loss) / max(loss.sum(), _EPS)
        co_belief = mono + holo
        inverse_entropy = 1.0 / np.clip(feats[:, 1], _EPS, None)
        relative = inverse_entropy / inverse_entropy.max()
        w = co_belief * relative
        return w / max(w.sum(), _EPS)

    def predict(self, modality_results):
        probs = _prob_matrix(modality_results, self.labels_)
        w = self.weights(modality_results)
        return _result("pdf_style_fusion", self.labels_, (w[:, None] * probs).sum(axis=0))
