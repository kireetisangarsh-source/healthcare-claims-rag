import unittest
from unittest.mock import patch
from src.hybrid import query_vector
from src.rag_pipeline import profile_answer

class PerformanceTests(unittest.TestCase):
    def setUp(self):
        query_vector.cache_clear()

    def tearDown(self):
        query_vector.cache_clear()

    @patch("src.hybrid._embed", return_value=[[1.0, 2.0]])
    def test_query_cache(self, embed):
        self.assertEqual(query_vector("question", "model", "scope"), (1.0, 2.0))
        query_vector("question", "model", "scope")
        embed.assert_called_once()
        query_vector("question", "other-model", "scope")
        query_vector("question", "model", "other-scope")
        self.assertEqual(embed.call_count, 3)

    @patch("src.hybrid._embed", side_effect=RuntimeError("failed"))
    def test_failure_not_cached(self, embed):
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                query_vector("question", "model", "scope")
        self.assertEqual(embed.call_count, 2)

    def test_profile_invalid_question(self):
        answer, metrics = profile_answer(" ")
        self.assertEqual(answer.mode, "invalid")
        self.assertGreaterEqual(metrics["total_ms"], 0)
