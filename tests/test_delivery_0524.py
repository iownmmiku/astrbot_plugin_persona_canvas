"""Photos survive ordinary chat, held-back photos are announced, lighter prompts and sends."""

import asyncio
import io
import json
import os
import time
import types
import unittest
from unittest.mock import patch

from PIL import Image

import test_core as fixtures
import test_tool_failures as group_fixtures
from test_core import Event
from canvas_test import main
from canvas_test.common import without_emotion_tags
from canvas_test.companion import visual_revision
from canvas_test.intent import BRIEF_RULES, CONTENT_BOUNDARY, DECISION_RULES, validated_decision
from canvas_test.providers.base import CONTENT_REJECTED, GeneratedImage
from canvas_test.storage import StorageConflictError

UMO = "qq:FriendMessage:123"


def large_png(mode="RGB", size=(1000, 1000)):
    """Fine grain on mid grey: a PNG above the JPEG threshold, like a real photo."""
    grain = os.urandom(size[0] * size[1] * len(mode)).translate(bytes(112 + value % 32 for value in range(256)))
    buffer = io.BytesIO()
    Image.frombytes(mode, size, grain).save(buffer, "PNG")
    return buffer.getvalue()


class PhotoCase(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown
    consume = fixtures.RuntimeTests.consume
    request_hook = group_fixtures.GroupConfirmationTests.request_hook
    settle_jobs = group_fixtures.GroupConfirmationTests.settle_jobs

    def event(self, text, message_id="m1", *, umo=UMO, sender="123"):
        event = Event(text, umo)
        event.message_obj = types.SimpleNamespace(message_id=message_id)
        event.get_sender_id = lambda: sender
        return event

    async def start(self, text="给我拍一张自拍", message_id="m1", *, prompt="portrait", sender="123", **arguments):
        """Queue a photo and wait until the drawing request is on its way."""
        if self.image_provider.pause is None:
            self.image_provider.pause = asyncio.Event()
        calls = len(self.image_provider.calls)
        event = self.event(text, message_id, sender=sender)
        await self.request_hook(event)
        arguments.setdefault("request_summary", "用户本轮要图片，我愿意")
        result = json.loads(await self.plugin.tool_photo(event, prompt, **arguments))
        self.assertTrue(result["ok"], result)
        for _ in range(400):
            if len(self.image_provider.calls) > calls:
                return result["job_id"]
            await asyncio.sleep(0.001)
        self.fail("the drawing request was not submitted")

    async def finish(self):
        self.image_provider.pause.set()
        await self.settle_jobs()

    async def turn(self, text, reply, message_id="m2"):
        event = self.event(text, message_id)
        await self.request_hook(event)
        await self.plugin.remember_conditions(event, types.SimpleNamespace(completion_text=reply))
        return event

    def sent(self, kind):
        return [value for _, chain in self.context.sent for name, value in chain.chain if name == kind]

    async def session(self):
        return (await self.plugin.dialogue.environment(UMO))["session"]


class ChatDuringGeneration(PhotoCase):
    async def test_reply_wording_does_not_hold_back_the_photo(self):
        for index, (text, reply) in enumerate(
            (
                ("快让我看看照片", "马上就好，再等一下好吗？"),
                ("嗯嗯", "等下给你看照片好不好？"),
                ("今天天气不错", "是呀。"),
            )
        ):
            with self.subTest(reply=reply):
                self.image_provider.pause = None
                job_id = await self.start(message_id=f"a{index}")
                await self.turn(text, reply, f"b{index}")
                self.assertFalse((await self.session()).get("pending"))
                await self.finish()
                job = self.store.job(job_id)
                self.assertEqual((job["status"], job["state_committed"]), ("sent", True))
                self.assertEqual(len(self.sent("image")), index + 1)

    async def test_impatient_message_is_not_reported_as_a_missing_tool_call(self):
        await self.start()
        await self.turn("快让我看看自拍", "再等一下下。")
        decision = next(item for item in self.store.recent_actions() if item.get("kind") == "decision")
        self.assertEqual(decision["status"], "chat")
        await self.finish()

    async def test_reply_conditions_are_still_recorded_when_nothing_is_running(self):
        await self.turn("给我拍一张自拍", "拍远一点，可以吗？")
        self.assertIn("拍远", (await self.session())["pending"]["conditions"])

    async def test_state_expiring_midway_does_not_hold_back_the_photo(self):
        env = await self.plugin.dialogue.environment(UMO)
        session = env["session"]
        lifetime = self.store.settings["state_lifetimes"]["expression_sec"]
        session["state"]["expression"] = "shy"
        session["state_times"] = {"expression": {"updated_at": time.time() - lifetime + 0.4}}
        self.store.save_session(env["key"], session)
        job_id = await self.start()
        self.assertEqual((await self.session())["state"]["expression"], "shy")
        await asyncio.sleep(0.45)
        await self.turn("今天天气不错", "是呀。")
        self.assertNotEqual((await self.session())["state"]["expression"], "shy")
        await self.finish()
        self.assertEqual(self.store.job(job_id)["status"], "sent")

    async def test_two_people_asking_at_once_both_get_their_photo(self):
        first = await self.start(message_id="a", sender="1", outfit="white dress")
        second = await self.start(message_id="b", sender="2", outfit="coat")
        await self.finish()
        self.assertEqual([self.store.job(item)["status"] for item in (first, second)], ["sent", "sent"])
        self.assertEqual(len(self.sent("image")), 2)

    async def test_scene_drawing_survives_the_role_photo_being_confirmed(self):
        self.store.settings["moderation"]["max_concurrency"] = 2
        event = self.event("看一下你的自拍", "ask")
        _, pending = await group_fixtures.GroupConfirmationTests.seed_pending(self, event)
        scene = await self.start("给我画一只猫", "scene", prompt="a cat", mode="scene")
        portrait = await self.start("可以，发吧", "yes", confirmed_request_id=pending["request_id"])
        await self.finish()
        self.assertEqual([self.store.job(item)["status"] for item in (scene, portrait)], ["sent", "sent"])

    async def test_conditions_expiring_midway_still_belong_to_the_running_photo(self):
        event = self.event("看一下你的自拍", "ask")
        key, pending = await group_fixtures.GroupConfirmationTests.seed_pending(self, event)
        job_id = await self.start("可以，发吧", "yes", confirmed_request_id=pending["request_id"])
        with patch.object(main, "valid_pending", return_value=False):
            await self.turn("今天天气不错", "是呀。")
        self.assertEqual(self.store.read_session(key)["pending"]["request_id"], pending["request_id"])
        await self.finish()
        self.assertEqual(self.store.job(job_id)["status"], "sent")
        self.assertFalse(self.store.read_session(key)["pending"])

    async def test_compatibility_chat_and_refusal_leave_the_running_photo_alone(self):
        self.store.settings["integration"]["mode"] = "compatibility"
        event = self.event("看一下你的自拍", "ask")
        key, _ = await group_fixtures.GroupConfirmationTests.seed_pending(self, event)
        self.image_provider.pause = asyncio.Event()
        self.context.llm.next = {"decision": "photo", "reply": "好。", "prompt": "portrait"}
        confirmed = self.event("可以，发吧", "yes")
        running = asyncio.create_task(self.consume(self.plugin.natural_route(confirmed)))
        while not self.image_provider.calls:
            await asyncio.sleep(0.001)
        await self.consume(self.plugin.natural_route(self.event("今天天气不错", "chat")))
        for decision in ({"decision": "refuse", "reply": "不拍了。"}, {"decision": "chat", "reply": "等一下。"}):
            self.context.llm.next = decision
            await self.consume(self.plugin.command_generate(self.event("/生图 海边", decision["decision"]), "海边"))
        self.assertTrue(self.store.read_session(key)["pending"])
        self.image_provider.pause.set()
        await running
        self.assertEqual(self.store.recent_jobs()[0]["status"], "sent")
        self.assertEqual([kind for kind, _ in confirmed.sent[-1].chain], ["text", "image"])


class HeldBackPhotos(PhotoCase):
    async def test_real_changes_still_hold_the_photo_back_and_tell_the_user_once(self):
        job_id = await self.start()
        changed = self.event("换上白裙", "state")
        await self.request_hook(changed)
        state = json.loads(await self.plugin.tool_state(changed, outfit="white dress"))
        self.assertTrue(state["ok"], state)
        await self.finish()

        job = self.store.job(job_id)
        self.assertEqual((job["status"], job["delivery_blocked"]), ("succeeded", True))
        self.assertTrue(self.store.asset(job["asset"]).is_file())
        self.assertFalse(self.sent("image"))
        self.assertEqual(len(self.sent("text")), 1)
        self.assertIn("没有发出", self.sent("text")[0])
        self.assertIn("条件已改变", self.sent("text")[0])
        self.assertEqual(job["notification_state"], "accepted")
        self.assertEqual(self.store.delivery(f"chat:{UMO}:m1")["status"], "skipped")
        await self.plugin._notify_photo_failure(job)
        self.assertEqual(len(self.sent("text")), 1)

        # The role learns the same reason instead of believing it was sent.
        env = await self.plugin.dialogue.environment(UMO)
        record = self.plugin.dialogue.visual_data(env)["photo_records"][0]
        self.assertIn("条件已改变", record["error"])

    async def test_new_conditions_recorded_by_the_tool_hold_the_photo_back(self):
        job_id = await self.start()
        event = self.event("换成外套再拍", "revise")
        await self.request_hook(event)
        asked = json.loads(await self.plugin.tool_conditions(event, "换外套拍，可以吗？", outfit="coat", request_summary="用户要改衣服"))
        self.assertTrue(asked["ok"], asked)
        await self.finish()
        self.assertTrue(self.store.job(job_id)["delivery_blocked"])
        self.assertFalse(self.sent("image"))

    async def test_no_notice_when_chat_access_is_off_or_the_user_cancelled(self):
        await self.start()
        self.store.settings["integration"]["enabled"] = False
        await self.finish()
        self.assertFalse(self.context.sent)
        self.store.settings["integration"]["enabled"] = True
        self.image_provider.pause = None
        job_id = await self.start(message_id="m3")
        await self.consume(self.plugin.cancel_photo(self.event("不拍了", "m4")))
        self.image_provider.pause.set()
        await asyncio.gather(*list(self.plugin._tasks), return_exceptions=True)
        self.assertEqual(self.store.job(job_id)["status"], "cancelled")
        self.assertFalse(self.context.sent)

    async def test_neutral_saves_keep_conflict_checks(self):
        env = await self.plugin.dialogue.environment(UMO)
        before = self.store.read_session(env["key"])
        saved = self.store.save_session(env["key"], before, neutral=True)
        self.assertEqual(saved["revision"], before["revision"] + 1)
        self.assertEqual(visual_revision(saved), visual_revision(before))
        with self.assertRaises(StorageConflictError):
            self.store.save_session(env["key"], before)
        changed = self.store.save_session(env["key"], {**saved, "neutral_saves": 99})
        self.assertEqual(visual_revision(changed), visual_revision(saved) + 1)


class Captions(PhotoCase):
    def test_only_emotion_tags_are_removed(self):
        for text, expected in (
            ("只能看这一张哦……&&shy&&", "只能看这一张哦……"),
            ("&&害羞&& 给你。", "给你。"),
            ("给你 &&meme:0123456789abcdef", "给你"),
            ("&&shy&&", ""),
            ("a && b && c", "a && b && c"),
            ("R&D && QA", "R&D && QA"),
            (None, ""),
        ):
            with self.subTest(text=text):
                self.assertEqual(without_emotion_tags(text), expected)

    def test_direct_decision_replies_are_clean(self):
        self.assertEqual(validated_decision('{"decision":"chat","reply":"好呀&&happy&&"}')["reply"], "好呀")
        photo = validated_decision('{"decision":"photo","reply":"&&shy&&","prompt":"portrait"}')
        self.assertEqual(photo["reply"], "")
        for reply in ("", "&&shy&&"):
            with self.assertRaises(ValueError):
                validated_decision(json.dumps({"decision": "chat", "reply": reply}))

    async def test_sent_caption_and_history_have_no_tag_even_for_older_jobs(self):
        job_id = await self.start(caption="只有这一次哦……&&shy&&")
        await self.finish()
        self.assertEqual(self.sent("text"), ["只有这一次哦……\n"])
        self.assertEqual(self.store.recent_history()[0]["caption"], "只有这一次哦……")
        self.store.update_job(job_id, {"caption": "旧记录&&shy&&", "status": "delivery_failed"})
        await self.plugin._resend_job({"id": job_id})
        self.assertEqual(self.sent("text")[-1], "旧记录\n")

    async def test_tag_only_caption_sends_just_the_image(self):
        await self.start(caption="&&shy&&")
        await self.finish()
        self.assertEqual((len(self.sent("image")), self.sent("text")), (1, []))


class SendFormat(PhotoCase):
    async def send(self, data):
        async def generate(*_args, **_kwargs):
            return GeneratedImage(data, "png", "default", "mock")

        self.image_provider.generate = generate
        env = await self.plugin.dialogue.environment(UMO)
        job = await self.plugin._generate_job(env, "portrait", source="chat", is_admin=True)
        await self.plugin._send_job(job, umo=UMO)
        return self.store.job(job["id"]), self.sent("image")[-1]

    async def test_large_png_goes_out_as_jpeg_and_the_original_is_kept(self):
        data = large_png()
        job, path = await self.send(data)
        self.assertTrue(path.endswith(".jpg"))
        with Image.open(path) as picture:
            self.assertEqual((picture.format, picture.size), ("JPEG", (1000, 1000)))
        self.assertLess(os.path.getsize(path), len(data) * 0.8)
        self.assertTrue(job["asset"].endswith(".png"))
        self.assertEqual(self.store.asset(job["asset"]).read_bytes(), data)
        # The copy is temporary; the original stays with its history record.
        self.store.cleanup_assets(grace_sec=3600)
        self.assertTrue(os.path.exists(path))
        os.utime(path, (time.time() - 7200,) * 2)
        os.utime(self.store.asset(job["asset"]), (time.time() - 7200,) * 2)
        self.store.cleanup_assets(grace_sec=3600)
        self.assertFalse(os.path.exists(path))
        self.assertTrue(self.store.asset(job["asset"]).is_file())

    async def test_originals_are_sent_when_asked_small_transparent_or_unconvertible(self):
        async def expect_original(data):
            job, path = await self.send(data)
            self.assertEqual(os.path.basename(path), job["asset"])

        with self.subTest("small"):
            await expect_original(fixtures.image_bytes())
        with self.subTest("transparent"):
            await expect_original(large_png("RGBA"))
        with self.subTest("conversion failure"), patch.object(main, "delivery_jpeg", side_effect=OSError("disk")):
            with self.assertLogs("canvas-tests", "WARNING"):
                await expect_original(large_png())
        with self.subTest("setting"):
            self.store.settings["generation"]["send_format"] = "original"
            await expect_original(large_png())

    async def test_setting_is_validated_and_defaults_to_jpeg(self):
        self.assertEqual(self.store.settings["generation"]["send_format"], "jpeg")
        await self.plugin.web_save_settings({"generation": {"send_format": "original"}})
        self.assertEqual(self.store.settings["generation"]["send_format"], "original")
        with self.assertRaises(ValueError):
            await self.plugin.web_save_settings({"generation": {"send_format": "webp"}})


class LighterContext(PhotoCase):
    async def detail(self, text):
        event = self.event(text)
        env = await self.plugin.dialogue.environment(UMO)
        self.plugin._prepare_request(env, text)
        return self.plugin._visual_detail(event, env)

    async def test_everyday_wording_keeps_the_brief_rules(self):
        for text in (
            "看看日志吧",
            "换个端口试试呢",
            "记得中英对照",
            "我重新安装了一遍",
            "你看看有什么是可以清理的内存",
            "能帮我穿越回七天前吗",
            "你能扮演妈妈吗",
            "如何制作一张矢量图",
            "动画好看吗",
            "拍卖会几点开始",
        ):
            with self.subTest(text=text):
                self.assertEqual(await self.detail(text), "brief")

    async def test_picture_and_appearance_wording_keeps_the_full_rules(self):
        for text in (
            "照片嘞",
            "还没拍出来吗",
            "怎么没拍全身呢",
            "你今天穿的什么",
            "看看今天的穿搭",
            "我想看你穿睡衣的样子",
            "生图失败了吗",
            "需要画图吗",
            "能画出来吗",
            "为什么没有按照我的参考图",
            "你的头发换个发型吧",
            "还没换好吗",
            "你长什么样",
            "我想看jk",
        ):
            with self.subTest(text=text):
                self.assertEqual(await self.detail(text), "full")

    async def test_photo_records_are_short_and_only_the_latest_keeps_details(self):
        env = await self.plugin.dialogue.environment(UMO)
        for index in range(5):
            self.store.record_action(
                {
                    "kind": "photo",
                    "session_key": env["key"],
                    "persona_id": env["persona"]["id"],
                    "status": "sent",
                    "mode": "persona",
                    "summary": f"photo {index} " + "long description " * 80,
                    "visual_state": {"outfit": "dress", "pose": ""},
                    "requirements": {"camera": "wide shot", "notes": "角色原话" * 50},
                    "error": "",
                },
                f"photo:{index}",
            )
            self.store._db.execute("UPDATE actions SET updated_at=? WHERE id=?", (1000 + index, f"photo:{index}"))
        records = self.plugin.dialogue.visual_data(env)["photo_records"]
        self.assertEqual(len(records), 4)
        self.assertTrue(records[0]["summary"].startswith("photo 4"))
        self.assertEqual(records[0]["visual_state"], {"outfit": "dress"})
        self.assertEqual(records[0]["requirements"], {"camera": "wide shot"})
        for record in records[1:]:
            self.assertLessEqual(len(record["summary"]), 81)
            self.assertFalse({"visual_state", "requirements", "error"} & set(record))
        self.assertLess(len(json.dumps(records, ensure_ascii=False)), 1100)


class ContentBoundary(PhotoCase):
    async def test_every_path_tells_the_role_to_decline_and_never_to_reword(self):
        self.assertIn(CONTENT_BOUNDARY, DECISION_RULES)
        self.assertIn(CONTENT_BOUNDARY, BRIEF_RULES)
        self.context.llm.next = {"decision": "refuse", "reply": "这个不能拍。"}
        env = await self.plugin.dialogue.environment(UMO)
        await self.plugin.dialogue.decide(env, "海边")
        self.assertIn(CONTENT_BOUNDARY, self.context.llm.calls[-1]["system_prompt"])
        self.context.llm.next = {"decision": "skip"}
        await self.plugin.reply_images._decide(env, "你好", "你好呀")
        self.assertIn(CONTENT_BOUNDARY, self.context.llm.calls[-1]["system_prompt"])
        for text in (DECISION_RULES, main.CONTENT_RETRY_REASON, CONTENT_REJECTED):
            self.assertNotIn("可以改写", text)
            self.assertNotIn("请改写", text)
            self.assertNotIn("换一种描述", text)


if __name__ == "__main__":
    unittest.main()
