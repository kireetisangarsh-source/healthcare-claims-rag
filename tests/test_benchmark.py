import unittest
from eval.benchmark import summarize
class BenchmarkTests(unittest.TestCase):
    def test_percentiles_and_cost(self):
        rows=[dict(success=True,total_ms=i,input_tokens=10,output_tokens=5,embedding_tokens=2) for i in range(1,21)]
        result=summarize(rows,2,[1,2,3])
        self.assertEqual(result["p95_ms"],19)
        self.assertEqual(result["p99_ms"],20)
        self.assertAlmostEqual(result["estimated_usd"],.00052)
    def test_failures_and_missing_usage(self):
        result=summarize([dict(success=False,total_ms=5)],1,[1,2,3])
        self.assertEqual(result["errors"],1)
        self.assertIsNone(result["p95_ms"])
        self.assertIsNone(result["estimated_usd"])
