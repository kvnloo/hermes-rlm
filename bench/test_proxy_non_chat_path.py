"""Non-chat POST paths (Hermes probes /root/api/show for Ollama) must 404 untouched.

reuse-checked: paper_proxy.Router/Ledger as used in test_hardening.py.
"""
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from paper_proxy import Ledger, Router


class NonChatPathTests(unittest.TestCase):
    def test_api_show_probe_404s_without_ledger_trace_or_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / "ledger.db", cap=20)
            with Router(ledger, "probe") as router, \
                    patch("urllib.request.urlopen", wraps=urllib.request.urlopen) as spy:
                req = urllib.request.Request(router.url + "/root/api/show",
                                             json.dumps({"name": "m"}).encode())
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req)
                ctx.exception.close()
                self.assertEqual(ctx.exception.code, 404)
                self.assertEqual(router.observed, [])
                self.assertEqual(router.errors, [])
                self.assertEqual(router.logical_snapshot(), [])
                self.assertEqual(ledger.summary("probe")["request_attempts"], 0)
                self.assertEqual(spy.call_count, 1)  # only the probe itself, no upstream


if __name__ == "__main__":
    unittest.main()
