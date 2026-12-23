"""Try-on helpers and trial script, without any network call."""

import base64
import io
import json
import unittest
from unittest.mock import patch

from api import tryon
from recommendation.engine import load_catalog
from scripts import tryon_trial


class TestTryonTrial(unittest.TestCase):
    def test_every_trial_cut_exists_and_keeps_the_face(self):
        catalog = {style.id: style for style in load_catalog()}
        for cut in tryon_trial.CUTS:
            self.assertIn("Keep the face", tryon.build_prompt(catalog[cut]))

    def test_returns_the_model_image_not_the_uploaded_one(self):
        reply = {
            "steps": [
                {"type": "user_input", "content": []},
                {
                    "type": "model_output",
                    "content": [{"type": "image", "data": base64.b64encode(b"new").decode()}],
                },
            ]
        }
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())):
            self.assertEqual(tryon.request_preview("k", b"old", "p"), b"new")

    def test_reply_without_an_image_is_an_error(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"steps": []}')):
            with self.assertRaises(RuntimeError):
                tryon.request_preview("k", b"old", "p")


if __name__ == "__main__":
    unittest.main()
