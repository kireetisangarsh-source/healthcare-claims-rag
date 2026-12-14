import os
import tempfile
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api import app
from src.hybrid import fuse, document_vectors
from src.rag_pipeline import Chunk, Answer, get_rag_answer


class AdvancedTests(unittest.TestCase):
    def test_rank_fusion(self):
        self.assertEqual(fuse([0.8, 0.2, 0], [0.6, 0.8, 0.1])[0][0], 0)
        self.assertEqual(fuse([0, 0], None), [])

    def test_embedding_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"VECTOR_CACHE_PATH": directory + "/vectors.db"}):
                with patch("src.hybrid._embed", return_value=[[1.0, 2.0]]) as embed:
                    chunks = [Chunk("test", "policy")]
                    self.assertEqual(document_vectors(chunks, "model").tolist(), [[1.0, 2.0]])
                    document_vectors(chunks, "model")
                    embed.assert_called_once()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "fake", "ENABLE_SEMANTIC": "0"})
    @patch("src.rag_pipeline._generate", return_value=("Generated explanation", ("record:CLM1002",)))
    @patch("src.rag_pipeline.record_evidence", return_value=[("record:CLM1002", "recorded status")])
    def test_llm_with_record(self, records, generate):
        answer = get_rag_answer("Explain CLM1002")
        self.assertEqual(answer.mode, "llm")
        self.assertEqual(answer.text, "Generated explanation")
        self.assertEqual(generate.call_args.args[1][0].source, "record:CLM1002")

    @patch.dict(os.environ, {"APP_API_TOKEN": "test-token"})
    def test_auth(self):
        client = TestClient(app)
        self.assertEqual(client.post("/v1/ask", json={"question": "test"}).status_code, 401)
        with patch("src.api.profile_answer", return_value=(Answer("Generated", ("source",), "hidden", .02, "llm"), {"total_ms": 1})):
            result = client.post("/v1/ask", json={"question": "test"},
                                 headers={"Authorization": "Bearer test-token"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["text"], "Generated")
            self.assertNotIn("context", result.json())
