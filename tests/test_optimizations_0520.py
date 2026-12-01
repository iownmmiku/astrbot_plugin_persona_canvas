"""0.5.20: pruning idle sessions and targets, fewer writes per photo, WAL NORMAL sync."""

import asyncio
import json
import time
import unittest
from unittest.mock import patch

import test_core as fixtures
from test_core import Event
from canvas_test.providers.base import ProviderError
from canvas_test.storage import SESSION_MAX_IDLE_SEC, TARGET_MAX_IDLE_SEC

DAY = 86400


class Pruning0520(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    def age_session(self, key, seconds):
        session = self.store.session(key)
        with self.store._db:
            self.store._db.execute("UPDATE sessions SET updated_at=? WHERE umo=?", (time.time() - seconds, key))
        return session

    async def test_idle_sessions_are_pruned_unless_conditions_or_jobs_need_them(self):
        old = SESSION_MAX_IDLE_SEC + DAY
        for key in ("stale", "recent", "pending", "busy"):
            self.store.session(key)
        session = self.store.read_session("pending")
        session["pending"] = {"request_id": "r", "session_key": "pending", "persona_id": "default", "request_kind": "photo", "expires_at": time.time() + 600}
        self.store.save_session("pending", session)
        self.store.create_job({"status": "uncertain", "session_key": "busy", "persona_id": "default"})
        for key, age in (("stale", old), ("recent", DAY), ("pending", old), ("busy", old)):
            self.age_session(key, age)
        result = self.store.maintenance(100)
        self.assertEqual(result["sessions_deleted"], 1)
        self.assertIsNone(self.store.read_session("stale"))
        for key in ("recent", "pending", "busy"):
            self.assertIsNotNone(self.store.read_session(key), key)

    async def test_never_configured_quiet_targets_are_dropped_and_saved(self):
        old = time.time() - TARGET_MAX_IDLE_SEC - DAY
        self.store.targets["items"] = [
            {"umo": "quiet", "enabled": False, "reply_image_enabled": False, "last_inbound": old},
            {"umo": "saved-once", "enabled": False, "reply_image_enabled": False, "persona_id": "", "last_inbound": old},
            {"umo": "proactive", "enabled": True, "last_inbound": old},
            {"umo": "images", "reply_image_enabled": True, "last_inbound": old},
            {"umo": "active-chat", "enabled": False, "last_inbound": time.time() - DAY},
            {"umo": "no-timestamps", "enabled": False},
        ]
        self.assertEqual(self.store.prune_targets(TARGET_MAX_IDLE_SEC), 1)
        kept = {item["umo"] for item in self.store.targets["items"]}
        self.assertEqual(kept, {"saved-once", "proactive", "images", "active-chat", "no-timestamps"})
        self.assertEqual({item["umo"] for item in self.store._read_document("targets")["items"]}, kept)
        self.assertEqual(self.store.prune_targets(TARGET_MAX_IDLE_SEC), 0)

    async def test_console_lists_recent_sessions_once(self):
        for index in range(60):
            self.store.session(f"chat-{index}")
        self.assertEqual(len((await self.plugin.web_sessions())["items"]), 50)
        self.assertNotIn("sessions", await self.plugin.web_state())


class Writes0520(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    async def test_photo_uses_fewer_commits_and_keeps_every_trace_step(self):
        commits = []
        self.store._db.set_trace_callback(lambda sql: commits.append(sql) if sql.lstrip().upper().startswith("COMMIT") else None)
        result = json.loads(await self.plugin.tool_photo(Event("看看自拍"), "portrait"))
        await asyncio.gather(*list(self.plugin._tasks))
        self.store._db.set_trace_callback(None)
        job = self.store.job(result["job_id"])
        self.assertEqual(job["status"], "sent")
        self.assertLessEqual(len(commits), 20, "one photo used to take 32 commits")
        self.assertEqual([step["stage"] for step in job["trace"]], ["request", "role", "conditions", "reference", "quota", "provider", "generation", "delivery"])
        self.assertTrue(job["request_summary"])

    async def test_claim_records_the_confirmed_request_on_the_job(self):
        env = await self.plugin.dialogue.environment("qq:FriendMessage:123")
        session = self.store.read_session(env["key"])
        session["pending"] = {"request_id": "req-1", "session_key": env["key"], "persona_id": env["persona"]["id"], "request_kind": "photo", "expires_at": time.time() + 600}
        self.store.save_session(env["key"], session)
        job = self.store.create_job({"status": "queued", "session_key": env["key"], "persona_id": env["persona"]["id"]})
        self.assertTrue(self.store.claim_photo_request(env["key"], env["persona"]["id"], "req-1", job["id"])["claimed"])
        self.assertEqual(self.store.job(job["id"])["confirmed_request_id"], "req-1")

    async def test_failure_stage_comes_from_the_step_that_failed(self):
        env = await self.plugin.dialogue.environment("qq:FriendMessage:123")
        job = self.store.create_job({"status": "queued", "session_key": env["key"], "persona_id": env["persona"]["id"]})

        def missing(name=None):
            raise ProviderError("找不到指定的生图接口")

        self.plugin._provider = missing
        with self.assertRaises(ProviderError):
            await self.plugin._generate_job(env, "portrait", job_id=job["id"])
        failed = self.store.job(job["id"])
        self.assertEqual((failed["status"], failed["failure_stage"]), ("failed", "provider"))
        self.assertEqual(failed["trace"][-1]["stage"], "provider")

    async def test_unchanged_photo_notes_are_not_rewritten(self):
        job = self.store.create_job({"status": "queued", "session_key": "s", "persona_id": "default"})
        with patch.object(self.store, "record_action", wraps=self.store.record_action) as record:
            self.plugin._photo_note(job)
            self.plugin._photo_note({**job, "trace": [{"stage": "x"}]})
            self.plugin._photo_note({**job, "status": "generating"})
        self.assertEqual(record.call_count, 2)

    async def test_wal_uses_normal_sync(self):
        self.assertEqual(self.store._db.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
        self.assertEqual(self.store._db.execute("PRAGMA synchronous").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
