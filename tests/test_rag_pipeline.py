import os
import unittest
from unittest.mock import patch

from src.rag_pipeline import build_index, get_rag_answer, retrieve, _validate_response


class RagTests(unittest.TestCase):
    def test_cached_index(self):
        self.assertIs(build_index(), build_index())

    @patch.dict(os.environ, {"ENABLE_SEMANTIC": "0"})
    def test_retrieval_has_sources(self):
        matches = retrieve("missing prior authorization")
        self.assertTrue(matches)
        self.assertGreater(matches[0][1], 0)
        self.assertIn("#p", matches[0][0].source)

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    def test_no_key_is_explicit(self):
        result = get_rag_answer("missing prior authorization")
        self.assertEqual(result.mode, "not_configured")
        self.assertFalse(result.sources)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "ENABLE_SEMANTIC": "0"})
    @patch("src.rag_pipeline._generate")
    def test_no_evidence_abstains(self, generate):
        result = get_rag_answer("zzzzqxqzvvv")
        self.assertEqual(result.mode, "abstained")
        generate.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only", "ENABLE_SEMANTIC": "0"})
    @patch("src.rag_pipeline._generate", side_effect=RuntimeError("unavailable"))
    def test_provider_failure_is_explicit(self, generate):
        result = get_rag_answer("missing prior authorization")
        self.assertEqual(result.mode, "unavailable")
        self.assertFalse(result.sources)

    def test_invalid_citation_rejected(self):
        with self.assertRaises(ValueError):
            _validate_response({"answer": "example", "supported": True,
                                "citations": ["made-up"]}, {"policy#p1"})

    def test_valid_citation(self):
        answer, sources = _validate_response(
            {"answer": "example", "supported": True, "citations": ["policy#p1"]},
            {"policy#p1"})
        self.assertEqual((answer, sources), ("example", ("policy#p1",)))

    def test_blank_question(self):
        self.assertEqual(get_rag_answer(" ").mode, "invalid")


if __name__ == "__main__":
    unittest.main()
