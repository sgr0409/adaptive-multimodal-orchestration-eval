"""Strict 40/30/30 comparison with decision-level QMF- and PDF-style fusion.

Reuses the independent-calibration protocol of
cav_portfolio_independent_calibration.py unchanged: base scorers and all
fitted candidates see only the 40% training split (fusion heads are fitted on
its out-of-fold predictions), CAV-Portfolio reads only the 30% calibration
split, and the 30% test split is scored once after the path is frozen.

Two portfolios are evaluated on every partition:
  * the original three-candidate library (CW, stacking, learned gating),
    which reproduces the published strict-profile results, and
  * an extended five-candidate library that adds the QMF- and PDF-style
    candidates, testing whether admission control stays reference-preserving
    when stronger quality-aware challengers are declared.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.cav_guard_independent_calibration import (
    stratified_three_way_split,
)
from experiments.cav_guard_multidomain import (
    DOMAIN_SPECS,
    FUSION_POWER,
    accuracy_and_f1,
    encode_domain,
    full_train_predictions,
    out_of_fold_predictions,
    subset_indices,
)
from experiments.cav_portfolio_multidomain import (
    FAMILYWISE_ERROR_RATE,
    MINIMUM_DECISIVE_SWITCHES,
    REFERENCE,
    fit_candidate_models,
)
from framework.cav_portfolio_guard import CAVPortfolioGuardFusion
from framework.fusion import confidence_weighted_fusion, equal_weight_fusion
from framework.sota_adapted_fusion import PDFStyleFusion, QMFStyleFusion

ORIGINAL_CANDIDATES = ("confidence_weighted", "stacking", "learned_gating")
ADDED_CANDIDATES = ("qmf_style", "pdf_style")
EXTENDED_CANDIDATES = ORIGINAL_CANDIDATES + ADDED_CANDIDATES
PATHS = (REFERENCE,) + EXTENDED_CANDIDATES
METHODS = PATHS + ("naive", "naive_extended", "cav_portfolio", "cav_portfolio_extended")


def all_paths(modality_sets, models):
    stacking, gating, qmf, pdf = models
    paths = {name: [] for name in PATHS}
    for modalities in modality_sets:
        paths[REFERENCE].append(equal_weight_fusion(modalities))
        paths["confidence_weighted"].append(
            confidence_weighted_fusion(modalities, power=FUSION_POWER)
        )
        paths["stacking"].append(stacking.predict(modalities))
        paths["learned_gating"].append(gating.predict(modalities))
        paths["qmf_style"].append(qmf.predict(modalities))
        paths["pdf_style"].append(pdf.predict(modalities))
    return paths


def fit_portfolio(paths, labels, candidates):
    return CAVPortfolioGuardFusion(
        reference_name=REFERENCE,
        familywise_error_rate=FAMILYWISE_ERROR_RATE,
        minimum_decisive_switches=MINIMUM_DECISIVE_SWITCHES,
    ).fit(
        paths[REFERENCE],
        {name: paths[name] for name in candidates},
        labels,
        calibration_mode="independent_exact",
    )


def evaluate_partition(spec, scenarios, arrays, seed):
    labels = [row["label"] for row in scenarios]
    train_idx, calibration_idx, test_idx = stratified_three_way_split(
        labels, seed
    )
    y_train = [labels[i] for i in train_idx]
    y_calibration = [labels[i] for i in calibration_idx]
    y_test = [labels[i] for i in test_idx]

    oof_sets = out_of_fold_predictions(arrays, labels, train_idx, seed)
    stacking, gating = fit_candidate_models(oof_sets, y_train, seed)
    qmf = QMFStyleFusion().fit(oof_sets, y_train)
    pdf = PDFStyleFusion().fit(oof_sets, y_train)
    models = (stacking, gating, qmf, pdf)

    calibration_paths = all_paths(
        full_train_predictions(arrays, labels, train_idx, calibration_idx),
        models,
    )
    test_paths = all_paths(
        full_train_predictions(arrays, labels, train_idx, test_idx), models
    )
    original = fit_portfolio(calibration_paths, y_calibration, ORIGINAL_CANDIDATES)
    extended = fit_portfolio(calibration_paths, y_calibration, EXTENDED_CANDIDATES)

    predictions = {
        name: [r["label"] for r in test_paths[name]] for name in PATHS
    }
    calibration_accuracy = {
        name: float(np.mean([
            r["label"] == y for r, y in zip(calibration_paths[name], y_calibration)
        ]))
        for name in PATHS
    }
    # Naive selection: highest calibration accuracy, ties to the earlier
    # (simpler) path in the declared order, exactly as in the original study.
    naive = max((REFERENCE,) + ORIGINAL_CANDIDATES, key=calibration_accuracy.get)
    naive_extended = max(PATHS, key=calibration_accuracy.get)
    predictions["naive"] = predictions[naive]
    predictions["naive_extended"] = predictions[naive_extended]
    predictions["cav_portfolio"] = predictions[original.stats_.selected_path]
    predictions["cav_portfolio_extended"] = predictions[
        extended.stats_.selected_path
    ]
    all_indices = list(range(len(test_idx)))
    target = subset_indices(spec, scenarios, test_idx)
    return {
        "seed": seed,
        "n_train": len(train_idx),
        "n_calibration": len(calibration_idx),
        "n_test": len(test_idx),
        "calibration_accuracy": calibration_accuracy,
        "naive_selected_path": naive,
        "naive_extended_selected_path": naive_extended,
        "original_portfolio": asdict(original.stats_),
        "extended_portfolio": asdict(extended.stats_),
        "metrics": {
            "overall": {
                m: accuracy_and_f1(predictions[m], y_test, all_indices)
                for m in METHODS
            },
            "target_subset": {
                m: accuracy_and_f1(predictions[m], y_test, target)
                for m in METHODS
            },
        },
    }


def summarize(partitions):
    summary = {}
    for portfolio in ("original_portfolio", "extended_portfolio"):
        summary[f"{portfolio}_selected_path_counts"] = {
            name: sum(p[portfolio]["selected_path"] == name for p in partitions)
            for name in PATHS
        }
    for naive in ("naive_selected_path", "naive_extended_selected_path"):
        summary[f"{naive}_counts"] = {
            name: sum(p[naive] == name for p in partitions) for name in PATHS
        }
    for scope in ("overall", "target_subset"):
        block = {}
        for m in METHODS:
            acc = np.array([p["metrics"][scope][m]["accuracy"] for p in partitions])
            f1 = np.array([p["metrics"][scope][m]["macro_f1"] for p in partitions])
            block[m] = {
                "mean_accuracy": float(acc.mean()),
                "std_accuracy": float(acc.std()),
                "mean_macro_f1": float(f1.mean()),
            }
        for portfolio in ("cav_portfolio", "cav_portfolio_extended"):
            ref = np.array([
                p["metrics"][scope][portfolio]["accuracy"] for p in partitions
            ])
            block[f"{portfolio}_vs"] = {}
            for m in PATHS:
                gaps = ref - np.array([
                    p["metrics"][scope][m]["accuracy"] for p in partitions
                ])
                block[f"{portfolio}_vs"][m] = {
                    "mean_gap": float(gaps.mean()),
                    "better": int((gaps > 0).sum()),
                    "tied": int((gaps == 0).sum()),
                    "worse": int((gaps < 0).sum()),
                }
        summary[scope] = block
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", choices=DOMAIN_SPECS,
                        default=list(DOMAIN_SPECS))
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "experiments/results/sota_adapted_baselines.json"))
    args = parser.parse_args()

    artifact = {
        "method": "Strict 40/30/30 comparison with QMF-/PDF-style fusion",
        "settings": {
            "reference": REFERENCE,
            "original_candidates": list(ORIGINAL_CANDIDATES),
            "extended_candidates": list(EXTENDED_CANDIDATES),
            "familywise_error_rate": FAMILYWISE_ERROR_RATE,
            "minimum_decisive_switches": MINIMUM_DECISIVE_SWITCHES,
            "partition_seeds": list(range(args.seeds)),
        },
        "domains": {},
    }
    for name in args.domains:
        spec = DOMAIN_SPECS[name]
        scenarios, arrays = encode_domain(spec)
        partitions = []
        for seed in range(args.seeds):
            result = evaluate_partition(spec, scenarios, arrays, seed)
            partitions.append(result)
            t = result["metrics"]["target_subset"]
            print(
                f"[{name}] seed={seed:2d} "
                f"orig={result['original_portfolio']['selected_path']} "
                f"ext={result['extended_portfolio']['selected_path']} "
                f"EW={t['equal_weight']['accuracy']:.4f} "
                f"QMF={t['qmf_style']['accuracy']:.4f} "
                f"PDF={t['pdf_style']['accuracy']:.4f} "
                f"P={t['cav_portfolio']['accuracy']:.4f} "
                f"Pext={t['cav_portfolio_extended']['accuracy']:.4f}",
                flush=True,
            )
        artifact["domains"][name] = {
            "partitions": partitions,
            "summary": summarize(partitions),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as stream:
            json.dump(artifact, stream, indent=2, allow_nan=False)
    print(json.dumps(
        {n: artifact["domains"][n]["summary"] for n in artifact["domains"]},
        indent=2,
    ))


if __name__ == "__main__":
    main()
