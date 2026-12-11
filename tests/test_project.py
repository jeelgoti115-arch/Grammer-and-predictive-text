"""Automated test suite for Grammar Correction & Predictive Text project."""

from __future__ import annotations

import json
import os
import random
import threading
import unittest
import urllib.request

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from app import AppState, create_server
from src.dataset_utils import (
    corrupt_sentence,
    detokenize_wikitext,
    is_clean_sentence,
)
from src.pipeline import SmartWritingAssistant


class TestDatasetUtils(unittest.TestCase):
    def test_detokenize_wikitext(self) -> None:
        raw = " As with previous games , it is a tactical role @-@ playing game 's sequel ( 2010 ) . "
        cleaned = detokenize_wikitext(raw)
        self.assertEqual(
            cleaned,
            "As with previous games, it is a tactical role-playing game's sequel (2010).",
        )

    def test_heading_filtered(self) -> None:
        self.assertEqual(detokenize_wikitext(" = = Gameplay = = "), "")

    def test_is_clean_sentence(self) -> None:
        self.assertTrue(is_clean_sentence("Natural language processing helps computers understand text."))
        self.assertFalse(is_clean_sentence("too short."))
        self.assertFalse(is_clean_sentence("lowercase start sentence that is long enough."))

    def test_corrupt_sentence(self) -> None:
        clean = "The model was trained on clean sentences in the dataset."
        ex = corrupt_sentence(clean, rng=random.Random(7), min_errors=1, max_errors=2, identity_prob=0.0)
        self.assertEqual(ex.clean, clean)
        self.assertNotEqual(ex.corrupted, clean)


class TestModelsAndServer(unittest.TestCase):
    assistant: SmartWritingAssistant
    server = None
    thread = None
    port: int = 0

    @classmethod
    def setUpClass(cls) -> None:
        cls.assistant = SmartWritingAssistant(local_files_only=True)
        AppState.assistant = cls.assistant
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.server is not None:
            cls.server.shutdown()
            cls.server.server_close()

    def test_grammar_corrector(self) -> None:
        res = self.assistant.grammar.correct("She go to school yesterday and buyed a book.")
        self.assertTrue(res.corrected)
        self.assertIsInstance(res.changed, bool)
        self.assertGreater(len(res.edits), 0)

    def test_no_spurious_period_on_fragment(self) -> None:
        res = self.assistant.grammar.correct("i am studying")
        self.assertEqual(res.corrected, "I am studying")
        self.assertFalse(any(e.op != "equal" and "studying" in e.original for e in res.edits))

        clean_res = self.assistant.grammar.correct("I am studying")
        self.assertEqual(clean_res.corrected, "I am studying")
        self.assertFalse(clean_res.changed)

    def test_predictive_next_words_and_completions(self) -> None:
        res = self.assistant.predictive.predict("Natural language processing allows computers to ", top_k=5, num_completions=2)
        self.assertEqual(len(res.next_words), 5)
        self.assertGreaterEqual(len(res.completions), 1)
        probs = [w.probability for w in res.next_words]
        self.assertTrue(all(0.0 < p <= 1.0 for p in probs))

    def test_unified_assistant(self) -> None:
        resp = self.assistant.assist("They was playing football in the ")
        self.assertTrue(resp.grammar.corrected)
        self.assertGreater(len(resp.predictive.next_words), 0)

    def test_web_api_endpoints(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        with urllib.request.urlopen(f"{base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
        self.assertEqual(health["status"], "ok")

        req = urllib.request.Request(
            f"{base}/api/assist",
            data=json.dumps({"text": "He dont like apples because it are sour."}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            payload = json.loads(r.read().decode("utf-8"))
        self.assertIn("grammar", payload)
        self.assertIn("predictive", payload)
        self.assertTrue(payload["grammar"]["corrected"])


if __name__ == "__main__":
    unittest.main()
