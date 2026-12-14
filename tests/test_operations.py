import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api import app
from src.operations import RateLimiter

class OperationsTests(unittest.TestCase):
    def test_sliding_window(self):
        now = [0]
        limiter = RateLimiter(clock=lambda: now[0])
        with patch.dict("os.environ", {"RAG_REQUESTS_PER_MINUTE": "2"}):
            self.assertTrue(limiter.allow())
            self.assertTrue(limiter.allow())
            self.assertFalse(limiter.allow())
            now[0] = 60
            self.assertTrue(limiter.allow())

    @patch.dict("os.environ", {"APP_API_TOKEN": "test-token"})
    def test_metrics_private(self):
        client = TestClient(app)
        self.assertEqual(client.get("/metrics").status_code, 401)
        result = client.get("/metrics", headers={"Authorization": "Bearer test-token"})
        self.assertEqual(result.status_code, 200)
        self.assertIn("counts", result.json())

    @patch.dict("os.environ", {"APP_API_TOKEN": "test-token"})
    @patch("src.api.limiter.allow", return_value=False)
    def test_rate_limit(self, allow):
        client = TestClient(app)
        result = client.post("/v1/ask", json={"question": "test"},
                             headers={"Authorization": "Bearer test-token"})
        self.assertEqual(result.status_code, 429)
