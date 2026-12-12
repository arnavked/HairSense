"""
Tests for the opt-in LLM explanation path (EX-002, EX-003, EX-004).
"""

import json
import os
import unittest
from unittest.mock import patch

import httpx

from explanation.engine import (
    ExplanationInput,
    LLMPolishedExplanationEngine,
    TemplateExplanationEngine,
    build_llm_user_prompt,
    parse_llm_response,
)
from explanation.llm import (
    LLMError,
    LLMSettings,
    OpenAICompatibleClient,
)


def make_input() -> ExplanationInput:
    return ExplanationInput(
        style_name="French Crop",
        style_description="Short, low-maintenance crop with a textured top.",
        face_shape="oval",
        hair_texture="wavy",
        maintenance_preference="low",
        compatibility_percentage=92,
    )


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt}
        )
        if self.error is not None:
            raise self.error
        return self.response


class TestLLMSettings(unittest.TestCase):
    def test_disabled_without_api_key(self):
        with patch.dict(os.environ, {"HAIRSENSE_LLM_API_KEY": ""}, clear=False):
            self.assertIsNone(LLMSettings.from_env())

    def test_reads_environment_overrides(self):
        env = {
            "HAIRSENSE_LLM_API_KEY": "test-key",
            "HAIRSENSE_LLM_BASE_URL": "https://example.test/v1/",
            "HAIRSENSE_LLM_MODEL": "example-model",
            "HAIRSENSE_LLM_TIMEOUT_SECONDS": "4.5",
            "HAIRSENSE_LLM_MAX_TOKENS": "128",
        }
        with patch.dict(os.environ, env, clear=False):
            settings = LLMSettings.from_env()

        self.assertIsNotNone(settings)
        self.assertEqual(settings.api_key, "test-key")
        self.assertEqual(settings.base_url, "https://example.test/v1/")
        self.assertEqual(settings.model, "example-model")
        self.assertEqual(settings.timeout_seconds, 4.5)
        self.assertEqual(settings.max_tokens, 128)


class TestOpenAICompatibleClient(unittest.TestCase):
    def test_posts_chat_completion_and_returns_content(self):
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["authorization"] = request.headers.get("authorization")
            captured["payload"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "polished"}}]},
            )

        settings = LLMSettings(
            api_key="secret-key",
            base_url="https://example.test/v1",
            model="example-model",
        )
        client = OpenAICompatibleClient(
            settings, transport=httpx.MockTransport(handler)
        )

        result = client.complete(system_prompt="system", user_prompt="user")

        self.assertEqual(result, "polished")
        self.assertEqual(captured["url"], "https://example.test/v1/chat/completions")
        self.assertEqual(captured["authorization"], "Bearer secret-key")
        self.assertEqual(captured["payload"]["model"], "example-model")
        self.assertEqual(captured["payload"]["messages"][0]["content"], "system")
        self.assertEqual(captured["payload"]["messages"][1]["content"], "user")

    def test_http_error_becomes_llm_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "boom"})

        settings = LLMSettings(api_key="secret-key")
        client = OpenAICompatibleClient(
            settings, transport=httpx.MockTransport(handler)
        )

        with self.assertRaises(LLMError):
            client.complete(system_prompt="system", user_prompt="user")


class TestLLMExplanationEngine(unittest.TestCase):
    def test_uses_llm_json_response(self):
        client = FakeClient(
            response=json.dumps(
                {
                    "headline": "A balanced choice (92% match)",
                    "why_it_works": "It balances your oval proportions.",
                    "styling_tip": "Use a light matte product.",
                }
            )
        )
        engine = LLMPolishedExplanationEngine(client=client)

        result = engine.generate(make_input())

        self.assertTrue(engine.enabled)
        self.assertEqual(result.headline, "A balanced choice (92% match)")
        self.assertIn("oval", result.why_it_works.lower())
        self.assertIn("Styling Tip", result.full_text)

    def test_parses_markdown_fenced_json(self):
        client = FakeClient(
            response=(
                "```json\n"
                + json.dumps(
                    {
                        "headline": "Fenced headline",
                        "why_it_works": "Fenced reasoning.",
                        "styling_tip": "Fenced tip.",
                    }
                )
                + "\n```"
            )
        )
        result = LLMPolishedExplanationEngine(client=client).generate(make_input())
        self.assertEqual(result.headline, "Fenced headline")

    def test_falls_back_on_invalid_json(self):
        client = FakeClient(response="not json at all")
        result = LLMPolishedExplanationEngine(client=client).generate(make_input())

        self.assertIn("oval", result.why_it_works.lower())
        self.assertIn("French Crop", result.headline)

    def test_falls_back_on_client_error(self):
        client = FakeClient(error=LLMError("network down"))
        result = LLMPolishedExplanationEngine(client=client).generate(make_input())

        self.assertIn("oval", result.why_it_works.lower())
        self.assertIn("French Crop", result.headline)

    def test_falls_back_without_configured_client(self):
        with patch.dict(os.environ, {"HAIRSENSE_LLM_API_KEY": ""}, clear=False):
            engine = LLMPolishedExplanationEngine()

        self.assertFalse(engine.enabled)
        result = engine.generate(make_input())
        expected = TemplateExplanationEngine().generate(make_input())
        self.assertEqual(result, expected)

    def test_prompt_contains_only_non_identifying_context(self):
        client = FakeClient(
            response=json.dumps(
                {
                    "headline": "Headline",
                    "why_it_works": "Reasoning.",
                    "styling_tip": "Tip.",
                }
            )
        )
        LLMPolishedExplanationEngine(client=client).generate(make_input())

        call = client.calls[0]
        prompt = f"{call['system_prompt']} {call['user_prompt']}".lower()
        self.assertIn("oval", prompt)
        self.assertIn("wavy", prompt)
        self.assertIn("french crop", prompt)
        self.assertNotIn("photo", prompt)
        self.assertNotIn("landmark", prompt)
        self.assertNotIn("image", prompt)

    def test_parse_rejects_missing_fields(self):
        with self.assertRaises(ValueError):
            parse_llm_response(json.dumps({"headline": "only a headline"}))

    def test_user_prompt_builder_is_plain_text(self):
        prompt = build_llm_user_prompt(make_input())
        self.assertIn("Face shape: oval", prompt)
        self.assertIn("Compatibility: 92%", prompt)


if __name__ == "__main__":
    unittest.main()
