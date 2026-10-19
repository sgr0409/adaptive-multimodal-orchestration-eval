"""Post-hoc QMF-/PDF-style comparators on the MIntRec2.0 external split.

This rebuilds the exact pipeline of cav_portfolio_mintrec2_external.py (same
features, seed, dialogue-disjoint meta split, and base-model refit) and adds
the decision-level QMF- and PDF-style candidates, fitted on the same
train-only meta split as stacking and learned gating.

The original locked protocol fixed its three-candidate library before the
test labels were read. These comparators were added after that evaluation,
so their test numbers -- and the extended five-candidate portfolio -- are
post-hoc comparisons, not part of the locked confirmatory result.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.cav_portfolio_mintrec2_external import (
    MODALITIES,
    REFERENCE,
    arrays,
    load_summary,
    meta_features,
    metrics,
    modal_probs,
    models,
    paths,
    read_split,
    records,
    subset,
)
from framework.cav_portfolio_guard import CAVPortfolioGuardFusion
from framework.sota_adapted_fusion import PDFStyleFusion, QMFStyleFusion

ORIGINAL = ("confidence_weighted", "stacking", "learned_gating")
EXTENDED = ORIGINAL + ("qmf_style", "pdf_style")


def as_modality_results(probs):
    """Convert an (n, M, K) array to the per-example dict format."""
    return [
        [{"modality": MODALITIES[m],
          "probs": {k: float(row[m, k]) for k in range(row.shape[1])}}
         for m in range(row.shape[0])]
        for row in probs
    ]


def fused(model, probs):
    out = []
    for example in as_modality_results(probs):
        p = model.predict(example)["probs"]
        out.append([p[k] for k in range(probs.shape[2])])
    return np.asarray(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "experiments/results/mintrec2_sota_adapted.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    audio, vision = load_summary(args.audio), load_summary(args.vision)
    train_rows = read_split(args.data_dir / "train.tsv", audio, vision)
    dev_rows = read_split(args.data_dir / "dev.tsv", audio, vision)
    labels = sorted({row["label"] for row in train_rows})
    label_map = {label: i for i, label in enumerate(labels)}
    train, dev = arrays(train_rows, label_map), arrays(dev_rows, label_map)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    fit_idx, meta_idx = next(splitter.split(train["labels"], groups=train["groups"]))
    fit, meta = subset(train, fit_idx), subset(train, meta_idx)
    base = models(args.seed)
    for name in MODALITIES:
        base[name].fit(fit[name], fit["labels"])
    meta_probs = modal_probs(base, meta)
    stacker = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced",
                                 random_state=args.seed).fit(
        meta_features(meta_probs), meta["labels"])
    correct = meta_probs.argmax(axis=2) == meta["labels"][:, None]
    gate_target = np.argmax(correct.astype(float) + 1e-3 * meta_probs.max(axis=2), axis=1)
    gate = LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced",
                              random_state=args.seed).fit(
        meta_features(meta_probs), gate_target)
    meta_results = as_modality_results(meta_probs)
    qmf = QMFStyleFusion().fit(meta_results, list(meta["labels"]))
    pdf = PDFStyleFusion().fit(meta_results, list(meta["labels"]))
    for name in MODALITIES:
        base[name].fit(train[name], train["labels"])

    def all_paths(probs):
        result = paths(probs, stacker, gate)
        result["qmf_style"] = fused(qmf, probs)
        result["pdf_style"] = fused(pdf, probs)
        return result

    dev_paths = all_paths(modal_probs(base, dev))
    selectors = {}
    for name, library in (("cav_portfolio", ORIGINAL),
                          ("cav_portfolio_extended", EXTENDED)):
        selectors[name] = CAVPortfolioGuardFusion(REFERENCE, 0.05, 5).fit(
            records(dev_paths[REFERENCE]),
            {c: records(dev_paths[c]) for c in library},
            dev["labels"], "official_dev_independent_exact")

    test = arrays(read_split(args.data_dir / "test.tsv", audio, vision), label_map)
    test_paths = all_paths(modal_probs(base, test))
    result_metrics = {n: metrics(v, test["labels"]) for n, v in test_paths.items()}
    for name, selector in selectors.items():
        result_metrics[name] = metrics(
            test_paths[selector.stats_.selected_path], test["labels"])

    correct = {n: (v.argmax(axis=1) == test["labels"]) for n, v in test_paths.items()}
    rng = np.random.default_rng(args.seed)
    boot = rng.integers(0, len(test["labels"]), size=(10_000, len(test["labels"])))
    paired = {}
    for name, hits in correct.items():
        if name == REFERENCE:
            continue
        diff = hits.astype(int) - correct[REFERENCE].astype(int)
        b, c = int((diff > 0).sum()), int((diff < 0).sum())
        means = diff[boot].mean(axis=1)
        paired[name] = {
            "accuracy_gain": float(diff.mean()),
            "bootstrap_95": [float(np.percentile(means, 2.5)),
                             float(np.percentile(means, 97.5))],
            "mcnemar_b_c": [b, c],
            "mcnemar_exact_p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0,
        }

    artifact = {
        "dataset": "MIntRec2.0",
        "paired_tests_vs_equal_weight": paired,
        "status": "post-hoc comparators; the locked result is cav_portfolio",
        "selectors": {n: asdict(s.stats_) for n, s in selectors.items()},
        "dev_metrics": {n: metrics(v, dev["labels"]) for n, v in dev_paths.items()},
        "test_metrics": result_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({"selected": {n: s.stats_.selected_path
                                   for n, s in selectors.items()},
                      "test_metrics": result_metrics}, indent=2))


if __name__ == "__main__":
    main()
