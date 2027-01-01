import asyncio
import json
import types
import unittest

import test_core as fixtures
from test_schedule_link import Schedule


class ChatScheduleTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    async def asyncSetUp(self):
        await fixtures.RuntimeTests.asyncSetUp(self)
        self.schedule = Schedule()
        self.context.get_registered_star = lambda name: types.SimpleNamespace(activated=True, star_cls=self.schedule)
        data = {"activity": {"title": "河畔慢跑", "note": "沿着木栈道", "adaptive": "private"},
                "events": ["未来计划"], "summary": "全天摘要"}
        self.schedule.state["prompt"] = "[角色日程资料，仅作生活背景]\n" + json.dumps(data, ensure_ascii=False) + "\n说明"
        self.event = fixtures.Event("看看自拍")
        self.env = await self.plugin._env(self.event)

    async def test_native_selfie(self):
        await self.plugin.tool_photo(self.event, "portrait")
        await asyncio.gather(*list(self.plugin._tasks))
        positive = self.image_provider.calls[0]["positive"]
        for item in ("河畔慢跑", "木栈道", "服装", "自然姿势", "所在场景"):
            self.assertIn(item, positive)
        for item in ("未来计划", "全天摘要", "private"):
            self.assertNotIn(item, positive)
        self.assertNotIn("河畔慢跑", str(self.store.session(self.env["key"]).get("state")))

    async def test_override_and_refresh(self):
        visual = await self.plugin._chat_visual_env(self.env)
        self.assertIn("河畔慢跑", self.plugin.dialogue.visual_prompt(visual))
        self.schedule.state.update(status="busy", allowed=False, activity={
            "title": "排练", "pose": "站立", "outfit": "演出服", "scene": "礼堂"})
        result = await self.plugin._prepare_generation(self.env, "portrait", patch={"pose": "坐着"}, source="chat")
        self.assertEqual(result["patch"], {"pose": "坐着"})
        self.assertNotIn("站立", result["positive"])
        self.assertIn("演出服", result["positive"])
        self.assertIn("礼堂", result["positive"])
        self.assertNotIn("河畔慢跑", result["positive"])
        self.assertNotIn("符合当前活动", result["positive"])

    async def test_fallback(self):
        for change in ({"cid": "other"}, {"persona_id": "other"}, {"applicable": False},
                       {"enabled": False}, {"prompt": "broken"}, {"status": "unavailable"}):
            original = self.schedule.state
            self.schedule.state = {**original, **change}
            self.assertEqual(await self.plugin._chat_activity(self.env), {})
            self.schedule.state = original
        self.schedule.error = RuntimeError("offline")
        self.assertEqual(await self.plugin._chat_activity(self.env), {})

    async def test_non_selfies(self):
        for source, mode in (("chat", "scene"), ("webui", "persona")):
            result = await self.plugin._prepare_generation(self.env, "landscape", mode, source=source)
            self.assertNotIn("河畔慢跑", result["positive"])
        self.assertFalse(self.schedule.calls)
