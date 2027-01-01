import json
import types
import unittest

import test_core as fixtures
from test_features_057 import WORKFLOW, FIELDS


class PromptLanguageTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.RuntimeTests.asyncSetUp(self)
        self.translate = self.plugin.dialogue.translate_prompts
        self.calls = []

        async def chat(**kwargs):
            self.calls.append(kwargs)
            words = {"红裙": "red dress", "模糊": "blur", "blue sky": "蓝天"}
            data = {k: words.get(v, "translated") for k, v in json.loads(kwargs["prompt"]).items()}
            return types.SimpleNamespace(completion_text=json.dumps(data))

        self.chat = chat

    async def test_comfy_save(self):
        config = {"name": "local", "kind": "comfyui", "endpoint": "http://127.0.0.1:8188",
                  "workflow": WORKFLOW, "workflow_fields": FIELDS, "prompt_language": "en"}
        saved = await self.plugin.web_save_provider(config)
        self.assertEqual(saved["prompt_language"], "en")
        self.assertEqual(self.store.safe_settings()["providers"]["local"]["prompt_language"], "en")
        with self.assertRaises(ValueError):
            await self.plugin.web_save_provider({**config, "prompt_language": "bad"})

    async def test_skip(self):
        for lang, text in (("original", "红裙"), ("en", "blue sky"), ("zh", "红裙, 1girl, blue_eyes, <lora:test:1>")):
            self.assertEqual(await self.translate(text, "", lang, ""), (text, ""))
        self.assertFalse(self.context.llm.calls)

    async def test_separate_and_protect(self):
        self.context.llm.text_chat = self.chat
        text = "<lora:画风:0.8>, 1girl, (红裙:1.25), blue_eyes, 1.2::红裙::"
        result = await self.translate(text, "模糊", "en", "session")
        self.assertEqual(result, (text.replace("红裙", "red dress"), "blur"))
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0]["contexts"], [])
        self.assertEqual(set(json.loads(self.calls[0]["prompt"]).values()), {"红裙"})

    async def test_chinese_test_image(self):
        self.context.llm.text_chat = self.chat
        self.image_provider.config = {"prompt_language": "zh"}
        result = await self.plugin._image_test({"generate_image": True, "prompt": "blue sky"})
        self.assertTrue(result["ok"])
        self.assertEqual(self.image_provider.calls[0]["positive"], "蓝天")

    async def test_generation_and_unused_negative(self):
        self.context.llm.text_chat = self.chat
        self.image_provider.config = {"prompt_language": "en"}
        env = await self.plugin._env(fixtures.Event("看看自拍"))
        env["persona"].update(negative_prompt="模糊", state={"outfit": "红裙"})
        job = await self.plugin._generate_job(env, "portrait", caption="你好")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("red dress", self.image_provider.calls[0]["positive"])
        self.assertEqual(job["caption"], "你好")
        self.assertEqual(job["request_prompt"], "portrait")
        self.assertEqual(env["persona"]["state"]["outfit"], "红裙")

    async def test_field_negative(self):
        self.context.llm.text_chat = self.chat
        self.image_provider.config = {"prompt_language": "en"}
        self.image_provider.capabilities = fixtures.ProviderCapabilities(negative_mode="field")
        env = await self.plugin._env(fixtures.Event("看看自拍"))
        env["persona"].update(negative_prompt="模糊")
        await self.plugin._generate_job(env, "红裙")
        self.assertEqual(self.image_provider.calls[0]["negative"], "blur")
        self.assertEqual(len(self.calls), 2)

    async def test_invalid_translation_stops_before_drawing(self):
        self.image_provider.config = {"prompt_language": "en"}
        result = await self.plugin._image_test({"generate_image": True, "prompt": "红裙"})
        self.assertFalse(result["ok"])
        self.assertFalse(self.image_provider.calls)
