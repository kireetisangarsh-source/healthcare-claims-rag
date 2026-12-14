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

    def test_case_nine_paraphrase_and_missing_condition(self):
        case = {"expected": "llm", "source": "policy.txt", "terms": ["correct", "approved"],
                "concepts": [["correct", "fix"], ["resubmit", "submit again"], ["review"], ["approv"]]}
        good = Answer("No. Fix the claim, submit again, obtain review and approval.", ("data/policy.txt#p7",), "", 0, "llm")
        bad = Answer("No. Fix the claim and obtain approval.", ("data/policy.txt#p7",), "", 0, "llm")
        self.assertTrue(evaluate(case, good)["passed"])
        self.assertFalse(evaluate(case, good)["terms_ok"])
        self.assertFalse(evaluate(case, bad)["passed"])
