import unittest
from retention import Account, analyze, review, train_model


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_model()

    def test_reference_cases(self):
        cases = [
            ((0.28, -0.45, 5, 24), "high", "awaiting_approval"),
            ((0.86, 0.24, 0, 24), "low", "ready"),
            ((0.55, 0, 2, 24), "medium", "awaiting_approval"),
            ((0.55, 0, 2, 150), "medium", "ready"),
        ]
        for signals, band, status in cases:
            with self.subTest(signals=signals):
                plan = analyze(Account("fictional", *signals), self.model)
                self.assertEqual((band, status), (plan["risk_band"], plan["status"]))
                self.assertEqual([], plan["review_issues"])

    def test_review_rejects_broken_evidence_and_approval(self):
        plan = analyze(Account("fictional", 0.15, -0.7, 6, 14), self.model)
        for action in plan["actions"]:
            action["approval_required"] = False
            action["based_on"] = "unsupported"
        self.assertGreaterEqual(len(review(plan)), 2)

    def test_invalid_inputs(self):
        for signals in [(1.2, 0, 0, 2), (0.5, float("nan"), 0, 2), (0.5, 0, -1, 2)]:
            with self.subTest(signals=signals), self.assertRaises(ValueError):
                Account("fictional", *signals)
