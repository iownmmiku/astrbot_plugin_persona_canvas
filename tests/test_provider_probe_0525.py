"""Models can be listed and the connection tested before a model is chosen or saved."""

import copy
import json
import unittest
from unittest.mock import patch

import test_core as fixtures
from canvas_test.providers.base import ImageProvider, ProviderError

DRAFT = {
    "name": "relay",
    "kind": "openai",
    "endpoint": "https://offline.invalid",
    "model": "",
    "api_key": "typed-key-123456",
    "timeout": 30,
    "extra_body": {},
    "set_default": True,
}


class ProviderProbe(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.RuntimeTests.asyncSetUp(self)
        del self.plugin._provider  # use the real adapters; only HTTP is replaced
        self.requests, self.payload = [], {"data": [{"id": "gpt-image-2.5"}, {"id": "gpt-image-1"}]}

        async def http(provider, method, url, body=None, **_kwargs):
            self.requests.append((method, url, provider._headers()))
            return json.dumps(self.payload).encode(), "application/json", 200

        patcher = patch.object(ImageProvider, "_http", http)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_unsaved_form_lists_models_and_stores_nothing(self):
        before = copy.deepcopy(self.store.settings)
        result = await self.plugin._image_models({"name": "relay", "config": copy.deepcopy(DRAFT)})
        self.assertEqual(result["models"], ["gpt-image-1", "gpt-image-2.5"])
        method, url, headers = self.requests[0]
        self.assertEqual((method, url), ("GET", "https://offline.invalid/v1/models"))
        self.assertEqual(headers["Authorization"], "Bearer typed-key-123456")
        self.assertEqual(self.store.settings, before)

        checked = await self.plugin._image_test({"name": "relay", "config": copy.deepcopy(DRAFT), "generate_image": False})
        self.assertTrue(checked["ok"], checked)
        self.assertEqual(self.store.settings, before)

    async def test_new_interface_without_a_name_yet_can_list_models(self):
        self.assertTrue((await self.plugin._image_models({"config": {**DRAFT, "name": ""}}))["models"])

    async def test_gemini_form_lists_models_without_a_model(self):
        self.payload = {"models": [{"name": "models/gemini-image", "supportedGenerationMethods": ["generateContent"]}]}
        result = await self.plugin._image_models({"config": {**DRAFT, "kind": "gemini"}})
        self.assertEqual(result["models"], ["gemini-image"])
        self.assertEqual(self.requests[0][2]["x-goog-api-key"], "typed-key-123456")

    async def test_blank_key_uses_the_saved_one_unless_it_is_being_cleared(self):
        await self.plugin.web_save_provider({**DRAFT, "model": "gpt-image-1", "api_key": "saved-key-654321"})
        await self.plugin._image_models({"config": {**DRAFT, "api_key": ""}})
        self.assertEqual(self.requests[-1][2]["Authorization"], "Bearer saved-key-654321")
        await self.plugin._image_models({"config": {**DRAFT, "api_key": "", "clear_api_key": True}})
        self.assertNotIn("Authorization", self.requests[-1][2])
        self.assertEqual(self.store.settings["providers"]["relay"]["api_key"], "saved-key-654321")

    async def test_saved_interface_without_a_model_can_list_models(self):
        self.store.settings["providers"]["relay"] = {**DRAFT, "api_key": "saved-key-654321"}
        self.assertTrue((await self.plugin._image_models({"name": "relay"}))["models"])
        with self.assertRaisesRegex(ProviderError, "找不到"):
            await self.plugin._image_models({"name": "missing"})

    async def test_saving_and_generating_still_need_a_model(self):
        with self.assertRaisesRegex(ProviderError, "模型"):
            await self.plugin.web_save_provider(copy.deepcopy(DRAFT))
        self.assertNotIn("relay", self.store.settings["providers"])
        self.store.settings["providers"]["relay"] = copy.deepcopy(DRAFT)
        with self.assertRaisesRegex(ProviderError, "模型"):
            await self.plugin._image_test({"name": "relay", "config": DRAFT, "generate_image": True})
        self.assertFalse(self.requests)

    async def test_bad_name_is_refused_and_clearing_the_key_still_saves(self):
        with self.assertRaisesRegex(ValueError, "接口名称"):
            await self.plugin.web_save_provider({**DRAFT, "name": "a b", "model": "gpt-image-1"})
        await self.plugin.web_save_provider({**DRAFT, "model": "gpt-image-1"})
        await self.plugin.web_save_provider({"name": "relay", "clear_api_key": True})
        self.assertEqual(self.store.settings["providers"]["relay"]["api_key"], "")
        self.assertEqual(self.store.settings["default_provider"], "relay")


if __name__ == "__main__":
    unittest.main()
