"""Chat delivery records follow retries and rejections; intent and no-tool diagnostics."""

import json
import types
import unittest

import test_core as fixtures
import test_tool_failures as group_fixtures
from test_core import Event
from canvas_test.intent import photo_request
from canvas_test.providers.base import ProviderError

UMO = "qq:FriendMessage:123"


def chat_key(message_id):
    return f"chat:{UMO}:{message_id}"


class DocumentRequestIntent(unittest.TestCase):
    def test_document_generation_is_not_a_photo_request(self):
        for text in (
            "回答这个问题，生成一份文件",
            "帮我们组生成一份",
            "生成一份文件，还是不要任何装饰",
            "帮我生成一份周报",
            "给我生成个表格",
            "麻烦发个消息给他",
        ):
            with self.subTest(text=text):
                self.assertFalse(photo_request(text))

    def test_image_generation_and_sending_stay_photo_requests(self):
        for text in ("帮我生成一张图", "给我生成一张你的自拍", "生成一幅海边的画", "再发一张", "发张自拍", "给我画一只猫"):
            with self.subTest(text=text):
                self.assertTrue(photo_request(text))


class DeliveryClaims(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown
    request_hook = group_fixtures.GroupConfirmationTests.request_hook
    settle_jobs = group_fixtures.GroupConfirmationTests.settle_jobs

    async def event(self, text, message_id):
        event = Event(text, UMO)
        event.message_obj = types.SimpleNamespace(message_id=message_id)
        await self.request_hook(event)
        return event

    async def failed_photo(self, message_id):
        async def fail(*args, **kwargs):
            raise ProviderError("上游超时")

        self.image_provider.generate = fail
        event = await self.event("拍张照", message_id)
        first = json.loads(await self.plugin.tool_photo(event, "portrait", request_summary="用户本轮要一张图片，我愿意"))
        self.assertTrue(first["ok"], first)
        await self.settle_jobs()
        self.image_provider.generate = fixtures.ImageProvider.generate.__get__(self.image_provider)
        self.assertEqual(self.store.job(first["job_id"])["status"], "failed")
        self.assertEqual(self.store.delivery(chat_key(message_id))["status"], "failed")
        return first["job_id"]

    async def test_chat_retry_sends_under_the_retry_messages_delivery(self):
        failed = await self.failed_photo("m1")
        event = await self.event("再试一次", "m2")
        retried = json.loads(await self.plugin.tool_control(event, "retry", "用户要求重试", job_id=failed))
        self.assertTrue(retried["ok"], retried)
        await self.settle_jobs()
        job = self.store.job(retried["job_id"])
        self.assertEqual((job["status"], job["delivery_key"]), ("sent", chat_key("m2")))
        delivery = self.store.delivery(chat_key("m2"))
        self.assertEqual((delivery["status"], delivery["job_id"]), ("sent", job["id"]))

        again = await self.event("再试一次", "m3")
        reused = json.loads(await self.plugin.tool_control(again, "retry", "用户要求重试", job_id=failed))
        self.assertTrue(reused.get("reused"), reused)
        closed = self.store.delivery(chat_key("m3"))
        self.assertEqual(closed["status"], "skipped")
        self.assertIn("原请求已有重试任务", closed["reason"])
        self.assertFalse(closed["retryable"])

    async def test_failed_chat_retry_marks_the_retry_messages_delivery_failed(self):
        failed = await self.failed_photo("m1")

        async def fail(*args, **kwargs):
            raise ProviderError("上游超时")

        self.image_provider.generate = fail
        event = await self.event("再试一次", "m2")
        retried = json.loads(await self.plugin.tool_control(event, "retry", "用户要求重试", job_id=failed))
        self.assertTrue(retried["ok"], retried)
        await self.settle_jobs()
        self.assertEqual(self.store.job(retried["job_id"])["status"], "failed")
        delivery = self.store.delivery(chat_key("m2"))
        self.assertEqual((delivery["status"], delivery["error"]), ("failed", "上游超时"))
        self.assertNotIn(chat_key("m2"), {item["key"] for item in self.store.deliveries_for_recovery()})

    async def test_photo_rejected_after_the_claim_closes_the_delivery(self):
        event = await self.event("你能穿这身衣服拍张照吗", "m4")
        result = json.loads(
            await self.plugin.tool_photo(
                event, "portrait", use_message_image=True, request_summary="用户本轮要一张图片，我愿意"
            )
        )
        self.assertFalse(result["ok"])
        delivery = self.store.delivery(chat_key("m4"))
        self.assertEqual(delivery["status"], "skipped")
        self.assertIn("图片附件", delivery["reason"])
        self.assertFalse(self.store.deliveries_for_recovery())
        self.assertFalse(self.image_provider.calls)

    async def test_second_tool_call_in_the_same_turn_keeps_the_queued_jobs_delivery(self):
        event = await self.event("拍张照", "m5")
        first = json.loads(await self.plugin.tool_photo(event, "portrait", request_summary="用户本轮要一张图片，我愿意"))
        self.assertTrue(first["ok"], first)
        second = json.loads(await self.plugin.tool_photo(event, "portrait", request_summary="用户本轮要一张图片，我愿意"))
        self.assertFalse(second["ok"])
        self.assertNotEqual(self.store.delivery(chat_key("m5"))["status"], "skipped")
        await self.settle_jobs()
        self.assertEqual(self.store.delivery(chat_key("m5"))["status"], "sent")

    async def test_restart_does_not_promise_retries_for_chat_photos(self):
        key = chat_key("interrupted")
        self.store.reserve_delivery(key)
        self.store.update_delivery(key, {"kind": "chat", "umo": UMO, "status": "decided"})
        self.store.reserve_delivery("active:qq:FriendMessage:123:1")
        self.store.update_delivery("active:qq:FriendMessage:123:1", {"kind": "active", "status": "generating"})
        await self.plugin.initialize()
        chat = self.store.delivery(key)
        self.assertEqual(chat["status"], "failed")
        self.assertIn("不会自动重试", chat["error"])
        self.assertIsNone(chat.get("retry_at"))
        scheduled = self.store.delivery("active:qq:FriendMessage:123:1")
        self.assertEqual(scheduled["status"], "failed")
        self.assertIsNotNone(scheduled.get("retry_at"))


class NoToolDiagnostics(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    async def test_missing_tool_names_refusals_and_questions_before_configuration(self):
        event = Event("看看自拍")
        await self.plugin.remember_conditions(event, types.SimpleNamespace(completion_text="才、才不给你看呢！"))
        item = (await self.plugin.web_diagnostics())["items"][0]
        self.assertEqual(item["status"], "no_tool")
        detail = item["trace"][-1]["detail"]
        self.assertIn("角色婉拒", detail)
        self.assertIn("追问", detail)
        self.assertLess(detail.index("角色婉拒"), detail.index("工具开关"))

    async def test_document_request_is_not_recorded_as_a_missing_photo_tool(self):
        event = Event("帮我生成一份周报")
        await self.plugin.remember_conditions(event, types.SimpleNamespace(completion_text="好的，周报已经整理好了。"))
        self.assertFalse((await self.plugin.web_diagnostics())["items"])


if __name__ == "__main__":
    unittest.main()
