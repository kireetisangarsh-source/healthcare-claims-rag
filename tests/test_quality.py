import unittest
from src.rag_pipeline import Answer
from eval.quality import evaluate

class QualityTests(unittest.TestCase):
    def test_expected_evidence(self):
        case = {"expected": "llm", "source": "policy.txt", "terms": ["payer", "review"]}
        good = Answer("Payer review is required.", ("data/policy.txt#p2",), "", 0.02, "llm")
        bad = Answer("Payer review is required.", ("other.txt",), "", 0.02, "llm")
        self.assertTrue(evaluate(case, good)["passed"])
        self.assertFalse(evaluate(case, bad)["passed"])

    def test_abstention_not_failure(self):
        case = {"expected": "abstained", "source": None, "terms": []}
        self.assertTrue(evaluate(case, Answer("No evidence", (), "", 0, "abstained"))["passed"])
        self.assertFalse(evaluate(case, Answer("Unavailable", (), "", 0, "unavailable"))["passed"])
