"""Strict request eligibility; only a role decision may authorize generation."""

from __future__ import annotations
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

STATE_KEYS = ("outfit", "pose", "expression", "scene")

# These acknowledgements grant no permission on their own. Request eligibility
# uses them only while the matching photo/state conditions are still pending.
CONFIRMATION_ACK = r"(?:好的?[啊呀]?|可以(?:的|啊|呀)?|行(?:的|啊|呀)?|嗯{1,3}|同意(?:你的条件|这些条件|以上条件|了)?|就这样|按你说的|就按你说的|按你说的来|没问题|(?:我)?(?:听懂|明白|懂|知道)(?:了|啦)|(?:我)?保证)"
PHOTO_CONFIRMATION = rf"(?:{CONFIRMATION_ACK}|我要看|我想看|我想看看|想看|想看看|给我看|让我看|让我看看|发吧|发给我吧|来吧|拍吧|拍一张吧|可以拍|可以发|就按你说的拍|就这样拍|好就按你说的拍)"


def message_text(text: str) -> str:
    """Remove leading platform At/CQ metadata, never quoted or inline text."""
    value = str(text or "").strip()
    return re.sub(r"^(?:(?:\[At:(?:\d+|all)\]|\[CQ:(?:at|reply),[^\]\r\n]+\])\s*)+", "", value, flags=re.I).strip()


def confirmation_text(text: str, *, kind: str = "photo") -> bool:
    # Do not strip quotations/code: quoted consent is not the user's consent.
    clean = re.sub(r"\s", "", message_text(text)).strip("。！!，,、")
    pattern = PHOTO_CONFIRMATION if kind == "photo" else CONFIRMATION_ACK
    clauses = re.split(r"[。！!，,、]+", clean)
    return bool(clean) and all(re.fullmatch(pattern, clause) for clause in clauses)


@dataclass
class Intent:
    mode: str = "none"
    use_persona: bool = False
    prompt_delta: str = ""
    scene_prompt: str = ""
    state_patch: dict[str, str] = field(default_factory=dict)
    caption: str = ""
    raw: str = ""


def parse_json(text: str) -> dict:
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text).strip(), flags=re.I)
    try:
        value = json.loads(clean)
    except ValueError:
        raise ValueError("角色没有返回有效的决策 JSON，请重试或检查聊天模型") from None
    if not isinstance(value, dict):
        raise ValueError("角色决策必须是对象")
    return value


def state_patch(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {key: str(value[key]).strip()[:600] for key in STATE_KEYS if key in value and isinstance(value[key], str)}


# Lookahead: an image word follows within the same clause ("生成一张图", not "生成一份文件").
_IMAGE_CUE = r"(?=[^，。！？,!?\n]{0,8}(?:张|幅|图|照|像|画|自拍))"


def photo_request(text: str, pending: dict | None = None) -> bool:
    text = message_text(text)
    if not text:
        return False
    pending_photo = bool(
        pending and pending.get("request_kind") == "photo" and float(pending.get("expires_at", 0)) > time.time()
    )
    if pending_photo and confirmation_text(text):
        return True
    clean = re.sub(r'```[\s\S]*?```|[“「『"][\s\S]*?[”」』"]', "", text).strip()
    if re.search(r"(?:讲解|讲讲|解释|教程|教学|科普|原理|过程|习惯|为什么|如何使用|怎么使用)", clean):
        return False
    if re.search(
        r"(?:不要|别再?|不用|不想|不需要|不许|禁止)[^，。！？,!?.\n]{0,16}(?:拍|画|生成|发图|照片|图片|自拍)", clean
    ):
        return False
    if re.search(
        r"(?:昨天|昨晚|之前|刚才|曾经|已经).{0,10}(?:我|他|她|我们)?(?:拍|画|生成)了?", clean
    ) and not re.search(r"(?:给我|帮我|再拍|再画|发我)", clean):
        return False
    if re.search(r"(?:假如|假设|想象一下|比如|举例|引用|讨论).{0,30}(?:拍|画|照片|图片)", clean):
        return False
    # Short requests to see a picture are explicit too. Match the whole request
    # so mentions, narration and questions about photography remain ordinary chat.
    if re.fullmatch(
        r"(?:请|麻烦)?\s*(?:(?:我)?(?:能不能|可以|能)\s*)?(?:让我|给我|我想|想)?\s*"
        r"(?:看看|看一?下|看一眼)\s*"
        r"(?:(?:你(?:的)?|您(?:的)?|一张|几张|张|最新的|最近的|今天的|新的|刚拍的)\s*){0,3}"
        r"(?:自拍(?:照)?|照片|图片)(?:吧|呗|嘛|吗|啊|呀|好吗|可以吗|行吗|好不好)?[。！？!?,，\s]*",
        clean,
    ):
        return True
    # "生成"/"发" also cover documents and messages; count them only with an image cue.
    if re.search(r"(?:给我|帮我|发我|让我看看|我想看|我想要).{0,30}(?:拍|画|生成" + _IMAGE_CUE + r"|照片|自拍|图片)", clean):
        return True
    if re.search(r"(?:能不能|可以|能|愿意).{0,12}(?:拍|画|生成|发).{0,12}(?:张|幅|照片|图片|自拍|图)", clean):
        return True
    if re.search(
        r"(?:^|[，。！？,!?:：])\s*(?:请|麻烦|帮我|给我|你|再|就这样)?\s*(?:拍|画|(?:生成|发)" + _IMAGE_CUE + r")(?:一|两|几|张|个|幅|下|只|条|座|片)",
        clean,
    ):
        return True
    if re.search(r"(?:把|将).{0,20}(?:这张|那张|刚才的|上张|图片|照片|图).{0,25}(?:改|换|编辑|重绘)", clean):
        return True
    if re.search(r"(?:再来|再拍|再画).{0,8}(?:张|幅|次)", clean):
        return bool(pending and (pending.get("last_image") or pending.get("request")))
    if re.fullmatch(r"(?:请|再|那就|你)?拍(?:近|远)一?[点些](?:吧|好吗)?[。！!，,\s]*", clean):
        return True
    if pending_photo:
        # A changed camera request is eligible for negotiation, not consent;
        # _prepare_request keeps the old conditions and requires confirmation.
        if re.fullmatch(
            rf"(?:{PHOTO_CONFIRMATION}[，,\s]*(?:但是|不过|但)?[，,\s]*)?(?:那|那就|请)?(?:镜头|构图)(?:再|改|改成|换成)?(?:近|远)一?[点些](?:吧|好吗)?[。！!，,\s]*",
            text,
        ):
            return True
    return False


def state_request(text: str, pending: dict | None = None) -> bool:
    text = message_text(text)
    if (
        pending
        and pending.get("request_kind") == "state"
        and float(pending.get("expires_at", 0)) > time.time()
        and confirmation_text(text, kind="state")
    ):
        return True
    clean = re.sub(r'```[\s\S]*?```|[“「『"][\s\S]*?[”」』"]', "", text).strip()
    if re.search(
        r"(?:假如|假设|想象|比如|引用|讨论|她说|他说|我说|我正|我坐|我站|我穿|昨天|刚才).{0,20}(?:换|穿|坐|站|摆)",
        clean,
    ) or clean.startswith(("我坐", "我站", "我穿")):
        return False
    text = clean
    if re.search(r"(?:不要|别|不想|不用).{0,12}(?:换|穿|摆|坐|站)", text):
        return False
    return bool(re.search(r"(?:换成|换上|穿上|换衣|换个姿势|摆个|坐在|站在|笑一个)", text))


def prompt_bundle(persona: dict, intent: Intent, global_negative: str = "") -> tuple[str, str]:
    if intent.use_persona:
        state = {**(persona.get("state") or {}), **intent.state_patch}
        positive = [
            persona.get("style_prompt", ""),
            persona.get("positive_prompt", ""),
            *(state.get(key, "") for key in STATE_KEYS),
            intent.prompt_delta,
        ]
        negative = [persona.get("negative_prompt", ""), global_negative]
    else:
        positive, negative = [intent.scene_prompt or intent.prompt_delta or intent.raw], [global_negative]
    return ", ".join(str(x).strip() for x in positive if str(x).strip())[:12000], ", ".join(
        str(x).strip() for x in negative if str(x).strip()
    )[:8000]


# One wording for every path that may submit a picture. Rewording a refused
# picture until it passes is not an option the role is ever given.
CONTENT_BOUNDARY = (
    "性化、裸露或带性暗示的画面一律直接婉拒，不调用拍照工具，也不换成委婉的描述提交；"
    "人物外形或设定可能未成年时没有例外，包括你自己。"
)

DECISION_RULES = (
    """
你仍然是原人格；下面只是拍摄工具的行为约定。照片请求必须先经过你的真实意愿决定。
可以害羞、拒绝、询问或提出条件，不要为了调用工具而默认答应。反应由人格和当前对话决定，不使用随机拒绝。
提及照片、讨论、假设、引用、否定都不是拍摄指令；普通聊天不要调用生图工具。
提出条件并询问用户是否同意时，本轮不能拍照；等用户明确回应后再决定。
只有你愿意且用户明确要照片/画图或已确认拍摄条件时才调用 persona_canvas_photo。
普通绘图（mode=scene）不加入你的形象，可以画其他人物、故事情节、插画或风景；不要因为画的不是你就说做不到，愿不愿意画仍由你决定。
原生拍照、状态和条件工具支持 request_summary：根据本轮消息及上下文简述用户意图，使用这个参数直接调用，不要求用户说固定关键词。不要把普通聊天、叙述、假设或引用当作真实请求。
原生执行工具确认已有条件时，填写 confirmed_request_id=pending_conditions.request_id，并用 request_summary 说明用户确认的是原条件。用户改了要求先调用 persona_canvas_conditions 更新条件并再次询问；不要把修改当确认，不要编造请求编号。
“看看自拍”“看下你的照片”也是明确的图片请求，可以答应、拒绝或提条件。愿意实际给用户看照片时必须调用拍摄工具，不能用文字动作描写或描述一张虚构照片代替发图。
没有调用工具或工具不可用时，不得声称已拍摄、已发送或用户已经看到图片；可以如实说明目前无法完成。本地预检通过、queued 或 local_queued 只表示本地任务已创建，不能声称上游已经受理或正在生成；实际进度与发送状态以记录和明确凭据为准。
你自己的照片里，固定长相不可被临时衣服/场景覆盖；害羞、姿势和镜头选择要落实进照片描述。
单独换装可以调用 persona_canvas_state，不会自动拍照。图片编辑必须提供实际参考图。
提拍摄条件时使用 persona_canvas_conditions 记录具体衣服、镜头和禁止内容。待确认要求被修改后重新询问，不得直接拍。
photo_records 是实际拍摄记录：queued 为本地等待，generating/dispatching 为请求处理中，不证明上游已受理；succeeded 仅表示图片生成完成，sent 表示发送调用已完成，不能证明终端收到。WebChat 缺少投递或历史保存确认时为 uncertain，不能声称用户已看到图片。cancelled 不得继续发送。submitted 只标记开始请求尝试，不代表服务已经接受或用户已经收到；以记录为准，不声称看过未生成的画面。
succeeded 且带 error 表示图片已保存但没有发出，error 是原因，如实告诉用户。只有最近一张保留较完整的描述，更早的记录仅有简短摘要。
记录中的 summary 和 visual_state 是生成时的描述与状态快照，不是视觉模型对图片的识别结论。mode 为 scene 时是普通绘图，不是你的自拍。
一次请求只拍一次。工具返回失败时如实说明，不能声称图片已完成。工具已发送图片时简短回应即可。
照片被上游内容审核拒绝后，这次请求到此为止：不要重试，也不要改写或弱化描述再提交；直接告诉用户这张不能拍。
工具返回后不要再次调用拍摄工具或把失败当成新的请求。不要向用户展示内部 JSON 或配置。
"""
    + CONTENT_BOUNDARY
    + "\n"
)


# Ordinary addressed chat gets these core rules instead of DECISION_RULES; the
# full block returns whenever the turn looks image related.
BRIEF_RULES = (
    """
你仍然是原人格；随想画卷提供拍照工具：persona_canvas_photo 拍你自己的照片，或用 mode=scene 普通绘图画别人、故事画面和插画（画里不必有你），persona_canvas_state 换装或改姿势，persona_canvas_conditions 提出拍摄条件，persona_canvas_control 确认、修改、撤回、重试或补发。
只有用户确实想要图片或换装、你也愿意时才调用；可以害羞、拒绝或先提条件。提及、讨论、假设、引用和否定都不是请求。意图按上下文判断，不要求固定关键词，调用时在 request_summary 写明依据。
没有调用工具时，不要声称已经拍摄、发送图片或换装。
"""
    + CONTENT_BOUNDARY
    + "\n"
)
# Turns where the tools refuse to act (e.g. the bot was not addressed).
STATE_ONLY_NOTE = "本轮不能拍照或换装；不要声称已经拍摄、发送图片或换装。"


def validated_decision(text: str, *, allow_silent_refusal: bool = False) -> dict:
    value = parse_json(text)
    action = str(value.get("decision") or value.get("action") or "")
    if action not in {"photo", "scene", "edit", "state", "ask", "refuse", "chat", "skip"}:
        raise ValueError("角色决策类型无效")
    from .common import aspect_ratio, without_emotion_tags

    # Decision replies are sent directly, without other plugins' reply step.
    said = str(value.get("reply") or "").strip()
    reply = without_emotion_tags(said)[:1000]
    prompt = str(value.get("prompt") or "").strip()[:5000]
    if action in {"photo", "scene", "edit"} and not prompt:
        raise ValueError("角色同意拍摄但没有给出完整描述")
    # A photo may go out without words when its caption was only an emotion tag.
    wordless = said and action in {"photo", "scene", "edit"}
    if action != "skip" and not (action == "refuse" and allow_silent_refusal) and not reply and not wordless:
        raise ValueError("角色决策缺少回复")
    from .companion import requirements

    return {
        "decision": action,
        "reply": reply,
        "prompt": prompt,
        "state_patch": state_patch(value.get("state_patch")),
        "requirements": requirements(value.get("requirements")),
        "needs_reference": action == "edit" or bool(value.get("needs_reference")),
        # Empty when missing or unusable; generation then uses the default 2:3.
        "aspect_ratio": aspect_ratio(value.get("aspect_ratio")) if action in {"photo", "scene", "edit"} else "",
    }
