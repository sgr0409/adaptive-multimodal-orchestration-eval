import unittest

import numpy as np

from framework.sota_adapted_fusion import PDFStyleFusion, QMFStyleFusion

LABELS = ["a", "b", "c"]


def modality(name, probs):
    return {"modality": name, "probs": dict(zip(LABELS, probs))}


def synthetic(n=300, seed=0):
    """Two modalities: 'clean' is usually right and confident; 'noisy' is
    right only half the time and has flat, low-confidence outputs."""
    rng = np.random.default_rng(seed)
    examples, labels = [], []
    for _ in range(n):
        y = int(rng.integers(3))
        clean = np.full(3, 0.05)
        clean[y if rng.random() < 0.9 else (y + 1) % 3] = 0.9
        noisy = np.full(3, 0.3)
        noisy[y if rng.random() < 0.5 else int(rng.integers(3))] += 0.1
        examples.append([modality("clean", clean / clean.sum()),
                         modality("noisy", noisy / noisy.sum())])
        labels.append(LABELS[y])
    return examples, labels


class SotaAdaptedFusionTest(unittest.TestCase):
    def test_both_rules_upweight_the_reliable_modality(self):
        examples, labels = synthetic()
        for fusion in (QMFStyleFusion(), PDFStyleFusion()):
            fusion.fit(examples, labels)
            weights = np.mean([fusion.weights(x) for x in examples], axis=0)
            self.assertGreater(weights[0], weights[1], type(fusion).__name__)
            self.assertAlmostEqual(float(fusion.weights(examples[0]).sum()), 1.0)

    def test_predictions_are_valid_distributions(self):
        examples, labels = synthetic()
        for fusion in (QMFStyleFusion(), PDFStyleFusion()):
            fusion.fit(examples, labels)
            out = fusion.predict(examples[0])
            self.assertIn(out["label"], LABELS)
            self.assertAlmostEqual(sum(out["probs"].values()), 1.0, places=6)
            self.assertEqual(out["label"], max(out["probs"], key=out["probs"].get))

    def test_beats_equal_weighting_when_one_modality_is_noise(self):
        train, y_train = synthetic(seed=1)
        test, y_test = synthetic(seed=2)
        def equal(x):
            avg = np.mean([[m["probs"][l] for l in LABELS] for m in x], axis=0)
            return LABELS[int(np.argmax(avg))]
        equal_acc = np.mean([equal(x) == y for x, y in zip(test, y_test)])
        for fusion in (QMFStyleFusion(), PDFStyleFusion()):
            fusion.fit(train, y_train)
            acc = np.mean([fusion.predict(x)["label"] == y for x, y in zip(test, y_test)])
            self.assertGreaterEqual(acc, equal_acc, type(fusion).__name__)

    def test_qmf_handles_a_modality_that_is_always_correct(self):
        examples, labels = synthetic(n=60)
        for x, y in zip(examples, labels):
            perfect = np.full(3, 0.05)
            perfect[LABELS.index(y)] = 0.9
            x[0] = modality("clean", perfect)
        fusion = QMFStyleFusion().fit(examples, labels)
        self.assertEqual(fusion.weights(examples[0]).shape, (2,))


if __name__ == "__main__":
    unittest.main()
