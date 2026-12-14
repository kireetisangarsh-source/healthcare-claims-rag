import os
import unittest
from unittest.mock import patch
from src.rag_pipeline import Chunk, profile_answer
from src.orchestration import workflow

class GraphTests(unittest.TestCase):
    def test_graph_is_cached(self):
        self.assertIs(workflow(), workflow())

    @patch.dict(os.environ, {"OPENAI_API_KEY": "fake"})
    @patch("src.rag_pipeline.record_evidence")
    @patch("src.rag_pipeline._generate")
    def test_invalid_stops_before_tools(self, generate, records):
        answer, metrics = profile_answer(" ")
        self.assertEqual(answer.mode, "invalid")
        records.assert_not_called()
        generate.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "fake"})
    @patch("src.rag_pipeline.record_evidence", return_value=[])
    @patch("src.rag_pipeline.retrieve", return_value=[(Chunk("policy#p1", "evidence"), .02)])
    @patch("src.rag_pipeline._generate", return_value=("answer", ("policy#p1",)))
    def test_graph_grounded_route(self, generate, retrieve, records):
        answer, metrics = profile_answer("policy question")
        self.assertEqual(answer.mode, "llm")
        self.assertEqual(answer.sources, ("policy#p1",))
        self.assertIn("record_lookup_ms", metrics)
        generate.assert_called_once()
