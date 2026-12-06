"""Scene drawing wording: the role is told ordinary drawing may show other people."""

import inspect
import unittest

import test_core as fixtures
from canvas_test.intent import BRIEF_RULES, DECISION_RULES, Intent, prompt_bundle
from canvas_test.main import PersonaCanvasPlugin
from canvas_test.reply_images import ReplyImages

OTHERS = "可以画别人"


class SceneWording(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixtures.RuntimeTests.asyncSetUp
    asyncTearDown = fixtures.RuntimeTests.asyncTearDown

    def test_tool_and_chat_rules_say_scene_can_draw_other_people(self):
        doc = PersonaCanvasPlugin.tool_photo.__doc__
        mode_line = next(line for line in doc.splitlines() if line.strip().startswith("mode (string):"))
        self.assertIn(OTHERS, mode_line)
        self.assertIn("不加入你的形象", mode_line)
        self.assertIn("画别人", BRIEF_RULES.strip().splitlines()[0])
        self.assertIn("不要因为画的不是你就说做不到", DECISION_RULES)
        self.assertIn("愿不愿意画仍由你决定", DECISION_RULES)

    async def test_role_decision_explains_scene_but_proactive_contact_does_not(self):
        env = await self.plugin.dialogue.environment("qq:FriendMessage:123")
        await self.plugin.dialogue.decide(env, "帮我画一个在雨里等车的小女孩")
        self.assertIn(OTHERS, self.context.llm.calls[-1]["system_prompt"])
        await self.plugin.dialogue.decide(env, "", proactive=True)
        self.assertNotIn(OTHERS, self.context.llm.calls[-1]["system_prompt"])

    def test_reply_image_choice_mentions_people_in_scene(self):
        self.assertIn("对话相关的场景、人物或插画，不加入你的形象", inspect.getsource(ReplyImages))

    def test_scene_prompt_leaves_out_the_role_appearance(self):
        persona = {"style_prompt": "anime", "positive_prompt": "rabbit ears", "negative_prompt": "bad hands", "state": {"outfit": "coat"}}
        positive, negative = prompt_bundle(persona, Intent(mode="scene", use_persona=False, scene_prompt="a girl waiting for a bus in the rain"), "lowres")
        self.assertEqual((positive, negative), ("a girl waiting for a bus in the rain", "lowres"))


if __name__ == "__main__":
    unittest.main()
