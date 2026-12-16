import unittest
from unittest.mock import Mock, patch

import requests

from load_test import send, summarize


class LoadTestTests(unittest.TestCase):
    def test_metrics_include_failures(self):
        result = summarize([1, 2, 3, 4], 2, 1, 2, 4, "answer")
        self.assertEqual(result["successes"], 2)
        self.assertEqual(result["error_rate"], 0.5)
        self.assertEqual(result["timeout_rate"], 0.25)
        self.assertEqual(result["mean_seconds"], 2.5)
        self.assertEqual(result["p50_seconds"], 2.5)
        self.assertAlmostEqual(result["p95_seconds"], 3.85)
        self.assertAlmostEqual(result["p99_seconds"], 3.97)
        self.assertEqual(result["requests_per_second"], 2)

    @patch("load_test.requests.post")
    def test_http_and_network_failures(self, post):
        post.return_value = Mock(ok=False)
        self.assertEqual(send("http://test", "x", 1)[1:], (True, False))
        post.side_effect = requests.Timeout()
        self.assertEqual(send("http://test", "x", 1)[1:], (True, True))
        post.side_effect = requests.ConnectionError()
        self.assertEqual(send("http://test", "x", 1)[1:], (True, False))
        post.side_effect = None
        post.return_value = Mock(ok=True)
        self.assertEqual(send("http://test", "x", 1)[1:], (False, False))
