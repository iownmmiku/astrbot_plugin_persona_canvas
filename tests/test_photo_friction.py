"""Content refusals, stale confirmation ids and scene drawings beside pending conditions."""

import json
import time
import unittest
from unittest.mock import patch

import test_core as fixtures
import test_tool_failures as group_fixtures
from test_core import Event
import test_providers
from test_providers import provider
from canvas_test.main import CONTENT_RETRY_REASON
from canvas_test.providers.base import CONTENT_REJECTED, ProviderError


def http_reply(status, body):
    class Content:
        async def iter_chunked(self, size):
            yield body

    class Reply:
        headers = {"Content-Type": "application/json"}
        content = Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    Reply.status = status

    class Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def request(self, *args, **kwargs):
            return Reply()

    return Session


class ContentRefusalDetection(unittest.IsolatedAsyncioTestCase):
    def test_refusal_wording_is_recognised_without_matching_ordinary_errors(self):
        refusals = [
            {"error": {"message": "非常抱歉，生成的图片可能违反了我们的内容政策。如果你认为此判断有误，请重试或修改提示语。"}},
            {"error": {"message": "抱歉，我无法生成这类涉及未成年角色的形象。"}},
            {"error": {"message": "Your request was rejected as a result of our safety system.", "code": "moderation_blocked"}},
            {"error": {"message": "The prompt was filtered.", "code": "content_policy_violation"}},
        ]
        ordinary = [
            {"error": {"message": "Unknown parameter: 'safety_identifier'."}},
            {"error": {"message": "Invalid size 9999x9999", "code": "invalid_value"}},
            {"message": "upstream timeout"},
        ]
        for body in refusals:
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.assertTrue(test_providers.ImageProvider._content_rejected(raw, body.get("error", {}).get("message", "")), body)
        for body in ordinary:
            raw = json.dumps(body, ensure_ascii=False).encode()
            message = body.get("error", {}).get("message", "") if "error" in body else body["message"]
            self.assertFalse(test_providers.ImageProvider._content_rejected(raw, message), body)

    async def test_http_refusal_is_reported_as_content_review_not_configuration(self):
        item = provider()
        del item._post
        body = json.dumps({"error": {"message": "生成的图片可能违反了我们的内容政策"}}, ensure_ascii=False).encode()
        with patch("aiohttp.ClientSession", http_reply(400, body)):
            with self.assertRaises(test_providers.ProviderError) as refused:
                await item.generate("portrait", "")
        self.assertEqual(str(refused.exception), CONTENT_REJECTED)
        self.assertTrue(refused.exception.content_rejected)
        self.assertIn("内容政策", refused.exception.detail)
        plain = json.dumps({"error": {"message": "Invalid size"}}).encode()
        with patch("aiohttp.ClientSession", http_reply(400, plain)):
            with self.assertRaises(test_providers.ProviderError) as failed:
                await item.generate("portrait", "")
        self.assertEqual(str(failed.exception), "HTTP 400：检查接口地址及参数")
        self.assertFalse(failed.exception.content_rejected)


class PhotoFriction(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown
    request_hook = group_fixtures.GroupConfirmationTests.request_hook
    seed_pending = group_fixtures.GroupConfirmationTests.seed_pending
    settle_jobs = group_fixtures.GroupConfirmationTests.settle_jobs

    async def photo(self, text, prompt, **kwargs):
        event = Event(text)
        await self.request_hook(event)
        kwargs.setdefault("request_summary", "用户本轮要一张图片，我愿意")
        return event, json.loads(await self.plugin.tool_photo(event, prompt, **kwargs))

    async def test_refused_photo_is_marked_and_the_role_cannot_resend_it_unchanged(self):
        async def refuse(*args, **kwargs):
            raise ProviderError(CONTENT_REJECTED, detail="内容政策", content_rejected=True)

        self.image_provider.generate = refuse
        _event, first = await self.photo("拍张泳装照", "swimsuit portrait")
        self.assertTrue(first["ok"], first)
        await self.settle_jobs()
        job = self.store.job(first["job_id"])
        self.assertEqual((job["status"], job["error"]), ("failed", CONTENT_REJECTED))
        self.assertTrue(job["content_rejected"])
        self.assertIn("内容审核", str(self.context.sent[-1][1].chain))

        retry_event = Event("再试一次")
        await self.request_hook(retry_event)
        blocked = json.loads(await self.plugin.tool_control(retry_event, "retry", "用户要求重试", job_id=job["id"]))
        self.assertFalse(blocked["ok"])
        self.assertIn(CONTENT_RETRY_REASON, json.dumps(blocked, ensure_ascii=False))
        self.assertFalse(retry_event.extras.get("persona_canvas:photo_attempted"), "a blocked retry must not use up the turn")

        self.image_provider.generate = fixtures.ImageProvider.generate.__get__(self.image_provider)
        event, same = await self.photo("再拍一次", "swimsuit portrait")
        self.assertFalse(same["ok"])
        self.assertEqual(same["reason"], CONTENT_RETRY_REASON)
        changed = json.loads(
            await self.plugin.tool_photo(event, "summer dress portrait", request_summary="用户本轮要一张图片，我愿意")
        )
        self.assertTrue(changed["ok"], changed)
        await self.settle_jobs()
        self.assertEqual(self.store.job(changed["job_id"])["status"], "sent")

    async def test_webui_can_still_retry_a_refused_job(self):
        async def refuse(*args, **kwargs):
            raise ProviderError(CONTENT_REJECTED, content_rejected=True)

        self.image_provider.generate = refuse
        _event, first = await self.photo("拍张照", "portrait")
        await self.settle_jobs()
        self.image_provider.generate = fixtures.ImageProvider.generate.__get__(self.image_provider)
        retried = await self.plugin.web_retry_job({"id": first["job_id"]})
        self.assertIn(retried["status"], {"queued", "generating", "deciding"})
        await self.settle_jobs()

    async def test_stale_confirmation_id_explains_how_to_call_again_in_the_same_turn(self):
        event = Event("要全身照")
        key, pending = await self.seed_pending(event)
        session = self.store.session(key)
        session["pending"]["expires_at"] = time.time() - 1
        self.store.save_session(key, session)
        await self.request_hook(event)
        stale = json.loads(
            await self.plugin.tool_photo(
                event, "full body", request_summary="用户要全身照", confirmed_request_id=pending["request_id"]
            )
        )
        self.assertFalse(stale["ok"])
        self.assertIn("不填 confirmed_request_id 重新调用", stale["reason"])
        again = json.loads(await self.plugin.tool_photo(event, "full body", request_summary="用户要全身照"))
        self.assertTrue(again["ok"], again)
        await self.settle_jobs()
        self.assertEqual(self.store.job(again["job_id"])["status"], "sent")

    async def test_mismatched_id_names_the_current_conditions(self):
        event = Event("好，按你说的拍")
        _key, pending = await self.seed_pending(event)
        await self.request_hook(event)
        result = json.loads(
            await self.plugin.tool_photo(event, "portrait", request_summary="用户确认条件", confirmed_request_id="old-id")
        )
        self.assertFalse(result["ok"])
        self.assertIn(pending["request_id"], result["reason"])
        self.assertIn("white dress", result["reason"])
        self.assertFalse(self.image_provider.calls)

    async def test_scene_drawing_is_not_blocked_by_the_roles_pending_photo_conditions(self):
        event = Event("先画一张大海给我看看")
        key, pending = await self.seed_pending(event)
        await self.request_hook(event)
        portrait = json.loads(await self.plugin.tool_photo(event, "portrait", request_summary="用户要照片"))
        self.assertFalse(portrait["ok"])
        self.assertIn("已有待确认条件", portrait["reason"])
        scene = json.loads(
            await self.plugin.tool_photo(event, "the open sea at dusk", mode="scene", request_summary="用户要一张大海的普通绘图")
        )
        self.assertTrue(scene["ok"], scene)
        await self.settle_jobs()
        job = self.store.job(scene["job_id"])
        self.assertEqual((job["mode"], job["status"]), ("scene", "sent"))
        self.assertNotIn("white dress", self.image_provider.calls[-1]["positive"])
        self.assertEqual(self.store.session(key)["pending"]["request_id"], pending["request_id"])
        self.assertFalse(self.store.session(key)["pending"].get("execution_job_id"))


if __name__ == "__main__":
    unittest.main()
