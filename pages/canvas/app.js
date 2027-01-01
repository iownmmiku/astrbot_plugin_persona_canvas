"use strict";

const $ = (id) => document.getElementById(id);
const model = {
  state: {},
  personas: [],
  providers: [],
  targets: [],
  jobs: [],
  sessions: [],
  history: [],
  llms: [],
  astrbotPersonas: [],
  diagnostics: {},
};
const selection = {
  persona: null,
  provider: null,
  target: null,
  reference: "",
  references: [],
  referencePreview: "",
  previewJob: "",
};
const dirty = new Set();
let bridge = null,
  token = "",
  loading = false,
  polling = false,
  connected = false;
const pageNames = {
  overview: ["总览", "当前角色、配置检查与最近动态"],
  studio: ["生图", "构图、生成任务与角色判断预演"],
  history: ["历史", "生成记录与每一步的动作诊断"],
  persona: ["角色", "外观、判断规则与参考图"],
  providers: ["接口", "绘画接口与动作判断模型"],
  active: ["聊天", "聊天目标、对话配图与主动消息"],
  settings: ["设置", "对话集成、生成默认值与配额"],
};
const statusNames = {
  queued: "本地排队",
  pending: "等待中",
  generating: "请求处理中",
  running: "请求处理中",
  processing: "请求处理中",
  sending: "发送中",
  sent: "已发送",
  delivery_failed: "生成成功，发送失败",
  uncertain: "发送结果待确认",
  succeeded: "已完成",
  success: "已完成",
  done: "已完成",
  completed: "已完成",
  failed: "失败",
  error: "失败",
  interrupted: "已中断",
  cancelled: "已取消",
};
const finished = (job) => ["succeeded", "success", "done", "completed", "sent"].includes(job.status);
const failed = (job) => ["failed", "error", "interrupted", "cancelled", "uncertain"].includes(job.status);
const fullImages = new Map(),
  imageRequests = new Set();
const referenceImages = new Map(),
  resending = new Set();
const thumbnailImages = new Map(),
  thumbnailRequests = new Map();
let historyCursor = null,
  historyHasMore = false,
  historyExpanded = false,
  targetInspectionSeq = 0;
function syncRows(container, rows) {
  const previous = new Map(Array.from(container.children).map((el) => [el.dataset.key, el]));
  rows.forEach((row, index) => {
    const old = previous.get(row.dataset.key);
    if (old && old.dataset.signature === row.dataset.signature) row = old;
    else if (old) {
      const expanded = Array.from(old.querySelectorAll("details")).map((el) => el.open);
      row.querySelectorAll("details").forEach((el, n) => {
        el.open = Boolean(expanded[n]);
      });
    }
    if (container.children[index] !== row) container.insertBefore(row, container.children[index] || null);
  });
  while (container.children.length > rows.length) {
    container.lastElementChild
      .querySelectorAll("img[data-thumbnail]")
      .forEach((image) => previewObserver.unobserve(image));
    container.lastElementChild.remove();
  }
  container.querySelectorAll("img[data-thumbnail]:not([data-observed])").forEach((image) => {
    image.dataset.observed = "true";
    previewObserver.observe(image);
  });
}
async function thumbnail(descriptor) {
  const key = `${descriptor.asset}:${descriptor.version}`;
  if (thumbnailImages.has(key)) {
    const result = thumbnailImages.get(key);
    thumbnailImages.delete(key);
    thumbnailImages.set(key, result);
    return result;
  }
  if (!thumbnailRequests.has(key))
    thumbnailRequests.set(
      key,
      api(`reference/preview/${encodeURIComponent(descriptor.asset)}`)
        .then((result) => {
          if (result.thumbnail && result.thumbnail.version !== descriptor.version) return "";
          const image = safeImage(result.image);
          if (image) thumbnailImages.set(key, image);
          while (
            thumbnailImages.size > 96 ||
            Array.from(thumbnailImages.values()).reduce((sum, value) => sum + value.length, 0) > 8 * 1024 * 1024
          )
            thumbnailImages.delete(thumbnailImages.keys().next().value);
          return image;
        })
        .finally(() => thumbnailRequests.delete(key)),
    );
  return thumbnailRequests.get(key);
}
const previewObserver = new IntersectionObserver(
  (entries) => {
    for (const entry of entries)
      if (entry.isIntersecting) {
        const image = entry.target;
        previewObserver.unobserve(image);
        thumbnail(JSON.parse(image.dataset.thumbnail))
          .then((src) => {
            if (src && image.isConnected) image.src = src;
          })
          .catch(() => {
            image.alt = "缩略图暂不可用，可查看原图";
          });
      }
  },
  { rootMargin: "200px" },
);
function lazyPreview(image, descriptor) {
  image.dataset.thumbnail = JSON.stringify(descriptor);
}
const decisionNames = {
  photo: "同意拍摄",
  scene: "场景绘图",
  edit: "图片编辑",
  state: "更新状态",
  ask: "等待确认",
  refuse: "角色拒绝",
  chat: "文字回复",
  skip: "暂不联系",
  no_tool: "未调用拍照工具",
  blocked: "请求被拦截",
  corrected: "已按当前时间修正",
};
const stageNames = {
  request: "请求检查",
  preflight: "本地预检",
  notification: "失败通知",
  role: "角色判断",
  tool: "工具调用",
  conditions: "拍摄条件",
  reference: "参考图",
  quota: "额度",
  provider: "接口请求",
  generation: "生成结果",
  delivery: "平台发送",
  cancel: "撤回",
  schedule: "主动机会",
  time: "时间依据",
  time_validation: "回复时间校验",
};
const conditionNames = {
  outfit: "服装",
  camera: "镜头",
  pose: "姿势",
  expression: "表情",
  scene: "场景",
  avoid: "避免",
  notes: "约定",
};
const negativeModes = { disabled: "不自动发送角色负面词", natural_language: "自然语言约束", field: "独立负面字段" };
const referenceSources = {
  persona: "角色参考图库",
  persona_gallery: "角色参考图库",
  explicit: "指定参考图",
  explicit_reference: "指定参考图",
  attachment: "聊天附件",
  message_attachment: "聊天附件",
  last_image: "上一张图片",
  none: "无参考图",
};
const activeJob = (job) => !finished(job) && !failed(job) && job.status !== "delivery_failed";
const jobId = (job) => String(job.id || job.job_id || "");
const value = (id) => $(id).value.trim();
const num = (id) => Number($(id).value);
const check = (id) => $(id).checked;
const set = (id, val) => {
  $(id).value = val ?? "";
};
const setCheck = (id, val) => {
  $(id).checked = Boolean(val);
};
const setText = (id, val) => {
  $(id).textContent = val ?? "";
};
const available = (id, enabled) => {
  $(id).disabled = !enabled;
  $(id).dataset.unavailable = enabled ? "false" : "true";
};
const date = (timestamp) => {
  if (!timestamp) return "—";
  const d = new Date(typeof timestamp === "number" ? timestamp * 1000 : timestamp);
  return Number.isNaN(d.getTime()) ? "—" : d.toLocaleString("zh-CN", { hour12: false });
};
function node(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text != null) el.textContent = String(text);
  return el;
}
function button(label, action, className = "button outline small") {
  const el = node("button", className, label);
  el.type = "button";
  el.addEventListener("click", () => run(el, action));
  return el;
}
function empty(container, message) {
  container.replaceChildren(node("div", "empty", message));
}
function notice(message, error = false) {
  setText("notice", message);
  $("notice").hidden = !message;
  $("notice").className = `notice${error ? " error" : ""}`;
}
function connection(ok, message) {
  connected = ok;
  setText("status-label", message);
  $("status-dot").className = `dot ${ok ? "online" : "error"}`;
}
function markDirty(form, enabled = true) {
  enabled ? dirty.add(form) : dirty.delete(form);
  const count = Array.from(dirty).filter((id) => !["generate-form", "simulate-form"].includes(id)).length;
  setText("dirty-label", count ? `${count} 个表单有未保存修改` : "");
}
async function run(el, action) {
  if (el.disabled) return;
  el.disabled = true;
  // Restore the original nodes, not just text, so icon buttons keep their SVG.
  const content = Array.from(el.childNodes),
    iconOnly = el.classList.contains("icon");
  if (!iconOnly) el.textContent = "处理中…";
  try {
    return await action();
  } catch (error) {
    notice(error.message || "操作失败", true);
  } finally {
    el.disabled = el.dataset.unavailable === "true";
    if (!iconOnly) el.replaceChildren(...content);
  }
}
function unwrap(result) {
  if (result?.status === "error" || (result?.error && result?.ok !== false))
    throw new Error(result.message || result.error || "请求失败");
  return result?.status === "ok" && Object.hasOwn(result, "data") ? result.data : result;
}
async function api(path, method = "GET", body) {
  if (bridge)
    return unwrap(
      method === "POST" ? await bridge.apiPost(`page/${path}`, body || {}) : await bridge.apiGet(`page/${path}`),
    );
  if (!token) throw new Error("请先输入控制台访问令牌");
  const response = await fetch(`/api/page/${path}`, {
    method,
    headers: { Authorization: `Bearer ${token}`, ...(method === "POST" ? { "Content-Type": "application/json" } : {}) },
    ...(method === "POST" ? { body: JSON.stringify(body || {}) } : {}),
    cache: "no-store",
  });
  let result;
  try {
    result = await response.json();
  } catch {
    throw new Error(`服务器没有返回有效 JSON（${response.status}）`);
  }
  if (response.status === 401) {
    connection(false, "令牌已失效");
    $("token-dialog").showModal();
  }
  if (!response.ok) throw new Error(result.message || result.error || `请求失败（${response.status}）`);
  return unwrap(result);
}
async function confirmAction(title, message, { requireUncertainCheck = false } = {}) {
  const dialog = $("confirm-dialog");
  setText("confirm-title", title);
  setText("confirm-message", message);
  const checked = $("confirm-uncertain"),
    confirm = $("confirm-ok");
  checked.checked = false;
  $("confirm-uncertain-row").hidden = !requireUncertainCheck;
  confirm.disabled = requireUncertainCheck;
  checked.onchange = () => {
    confirm.disabled = requireUncertainCheck && !checked.checked;
  };
  return new Promise((resolve) => {
    const finish = (answer) => {
      dialog.close();
      confirm.onclick = null;
      confirm.disabled = false;
      checked.onchange = null;
      checked.checked = false;
      $("confirm-uncertain-row").hidden = true;
      $("confirm-cancel").onclick = null;
      dialog.oncancel = null;
      resolve(answer);
    };
    $("confirm-ok").onclick = () => finish(true);
    $("confirm-cancel").onclick = () => finish(false);
    dialog.oncancel = (event) => {
      event.preventDefault();
      finish(false);
    };
    dialog.showModal();
  });
}
async function canReplace(form) {
  return (
    !dirty.has(form) ||
    (await confirmAction("放弃未保存的修改？", "切换后，这个表单尚未保存的内容会被已保存的数据替换。"))
  );
}
function openTab(group, tab) {
  const buttons = Array.from(document.querySelectorAll(`[data-tabs="${group}"] [data-tab]`));
  if (!buttons.length) return;
  if (!buttons.some((el) => el.dataset.tab === tab)) tab = buttons[0].dataset.tab;
  for (const el of buttons) {
    const selected = el.dataset.tab === tab;
    el.classList.toggle("active", selected);
    el.setAttribute("aria-selected", String(selected));
  }
  document.querySelectorAll(`[data-tab-group="${group}"]`).forEach((el) => {
    el.hidden = el.dataset.tabPanel !== tab;
  });
  try {
    localStorage.setItem(`persona-canvas-tab:${group}`, tab);
  } catch {
    // Storage may be unavailable in embedded or private views.
  }
}
function setupTabs() {
  document.querySelectorAll("[data-tabs]").forEach((list) => {
    list.addEventListener("click", (event) => {
      const tab = event.target.closest("[data-tab]");
      if (tab) openTab(list.dataset.tabs, tab.dataset.tab);
    });
    let saved = "";
    try {
      saved = localStorage.getItem(`persona-canvas-tab:${list.dataset.tabs}`) || "";
    } catch {
      saved = "";
    }
    openTab(list.dataset.tabs, saved);
  });
}
function setPage(page, updateHash = true, tab = "") {
  if (!Object.hasOwn(pageNames, page)) page = "overview";
  if (tab) openTab(page, tab);
  document.querySelectorAll("[data-panel]").forEach((el) => {
    el.hidden = el.dataset.panel !== page;
  });
  document.querySelectorAll("[data-page]").forEach((el) => {
    el.classList.toggle("active", el.dataset.page === page);
    el.setAttribute("aria-current", el.dataset.page === page ? "page" : "false");
  });
  // On narrow screens the nav scrolls sideways; keep the current page visible.
  const activeNav = document.querySelector(`.nav[data-page="${page}"]`),
    navList = activeNav?.parentElement;
  if (navList && navList.scrollWidth > navList.clientWidth)
    navList.scrollTo({ left: activeNav.offsetLeft - (navList.clientWidth - activeNav.offsetWidth) / 2 });
  setText("page-title", pageNames[page][0]);
  setText("page-subtitle", pageNames[page][1]);
  if (updateHash && location.hash !== `#${page}`) history.replaceState(null, "", `#${page}`);
  window.scrollTo({ top: 0, behavior: "instant" });
}
function fillSelect(id, items, selected, emptyLabel = "") {
  const select = $(id),
    old = selected ?? select.value;
  select.replaceChildren();
  if (emptyLabel) {
    const option = node("option", "", emptyLabel);
    option.value = "";
    select.append(option);
  }
  for (const item of items) {
    const option = node("option", "", item.label);
    option.value = item.value;
    select.append(option);
  }
  if (Array.from(select.options).some((option) => option.value === String(old))) select.value = String(old);
}
function renderSelectors() {
  const personas = model.personas.map((p) => ({ value: p.id, label: p.name || p.id }));
  for (const id of ["g-persona", "s-persona", "t-persona"])
    fillSelect(id, personas, null, id === "t-persona" ? "默认视觉角色" : "");
  fillSelect(
    "g-provider",
    model.providers.map((p) => ({ value: p.name, label: `${p.name} · ${p.model || "未设模型"}` })),
  );
  fillSelect(
    "r-provider",
    model.providers.map((p) => ({ value: p.name, label: p.name })),
    null,
    "使用默认绘画接口",
  );
  const astrbot = model.astrbotPersonas.map((p) => ({
    value: p.persona_id || p.id,
    label: p.name || p.persona_id || p.id,
  }));
  fillSelect("p-astrbot", astrbot, null, "不绑定，作为默认视觉角色");
  $("session-options").replaceChildren(
    ...model.sessions.map((s) => {
      const el = node("option");
      el.value = s.umo || s.unified_msg_origin || "";
      return el;
    }),
  );
}
function renderPersonas() {
  const container = $("persona-list");
  container.replaceChildren();
  if (!model.personas.length) return empty(container, "还没有角色，点击新建开始。");
  for (const p of model.personas) {
    const el = button(
      "",
      async () => {
        if (await canReplace("persona-form")) fillPersona(p);
      },
      `select-item${p.id === selection.persona?.id ? " active" : ""}`,
    );
    el.replaceChildren(
      node("strong", "", p.name || p.id),
      node(
        "small",
        "",
        `${p.id === model.state.settings?.current_persona ? "默认 · " : ""}${p.astrbot_persona_id ? `绑定 ${p.astrbot_persona_id}` : "独立视觉角色"}`,
      ),
    );
    container.append(el);
  }
}
function fillPersona(p) {
  selection.persona = structuredClone(p);
  selection.references = [...new Set([p.reference_asset, ...(p.reference_assets || [])].filter(Boolean))];
  if (p.reference_image && p.reference_asset) referenceImages.set(p.reference_asset, safeImage(p.reference_image));
  for (const [id, key] of [
    ["p-name", "name"],
    ["p-description", "description"],
    ["p-consent", "consent_prompt"],
    ["p-positive", "positive_prompt"],
    ["p-negative", "negative_prompt"],
    ["p-style", "style_prompt"],
  ])
    set(id, p[key]);
  for (const key of ["outfit", "pose", "expression", "scene"]) set(`p-${key}`, p.state?.[key]);
  fillSelect(
    "p-astrbot",
    model.astrbotPersonas.map((x) => ({ value: x.persona_id || x.id, label: x.name || x.persona_id || x.id })),
    p.astrbot_persona_id,
    "不绑定，作为默认视觉角色",
  );
  if (p.astrbot_persona_id && !Array.from($("p-astrbot").options).some((x) => x.value === p.astrbot_persona_id)) {
    const el = node("option", "", p.astrbot_persona_id);
    el.value = p.astrbot_persona_id;
    $("p-astrbot").append(el);
    $("p-astrbot").value = p.astrbot_persona_id;
  }
  set("p-pool", (p.outfit_pool || []).join("\n"));
  setCheck("p-reference-enabled", p.reference_enabled);
  setCheck("p-set-current", p.id === model.state.settings?.current_persona);
  setText("persona-current", p.id === model.state.settings?.current_persona ? "当前默认" : "视觉档案");
  available("delete-persona", p.id !== "default" && model.personas.some((x) => x.id === p.id));
  renderReference();
  renderPrompt();
  markDirty("persona-form", false);
  renderPersonas();
}
function readPersona() {
  return {
    id: selection.persona?.id || `persona-${Date.now()}`,
    name: value("p-name"),
    description: value("p-description"),
    astrbot_persona_id: value("p-astrbot"),
    consent_prompt: value("p-consent"),
    positive_prompt: value("p-positive"),
    negative_prompt: value("p-negative"),
    style_prompt: value("p-style"),
    state: Object.fromEntries(["outfit", "pose", "expression", "scene"].map((key) => [key, value(`p-${key}`)])),
    outfit_pool: $("p-pool")
      .value.split(/\r?\n/)
      .map((x) => x.trim())
      .filter(Boolean),
    reference_enabled: check("p-reference-enabled"),
    reference_asset: selection.reference,
    reference_assets: selection.references,
    set_current: check("p-set-current"),
  };
}
function renderPrompt() {
  const p = readPersona();
  setText(
    "prompt-preview",
    `正面\n${[p.style_prompt, p.positive_prompt, ...Object.values(p.state)].filter(Boolean).join(", ")}\n\n负面\n${p.negative_prompt || "未设置"}`,
  );
}
function renderReference() {
  selection.reference = selection.references[0] || "";
  selection.referencePreview = referenceImages.get(selection.reference) || "";
  setText("p-reference-name", selection.reference || "尚未上传");
  const img = $("p-reference-preview");
  img.hidden = !selection.referencePreview;
  if (selection.referencePreview) img.src = selection.referencePreview;
  else img.removeAttribute("src");
  if (selection.reference && !selection.referencePreview && (bridge || token)) {
    const name = selection.reference;
    api(`reference/preview/${encodeURIComponent(name)}`)
      .then((result) => {
        referenceImages.set(name, safeImage(result.image));
        if (selection.reference === name) {
          selection.referencePreview = safeImage(result.image);
          img.src = selection.referencePreview;
          img.hidden = !selection.referencePreview;
        }
      })
      .catch(() => {});
  }
  const gallery = $("reference-gallery");
  gallery.replaceChildren();
  selection.references.forEach((name, index) => {
    const card = node("div", "reference-item"),
      image = node("img");
    image.alt = `参考图 ${index + 1}`;
    if (referenceImages.get(name)) image.src = referenceImages.get(name);
    else
      api(`reference/preview/${encodeURIComponent(name)}`)
        .then((result) => {
          referenceImages.set(name, safeImage(result.image));
          image.src = safeImage(result.image);
        })
        .catch(() => {
          image.hidden = true;
        });
    card.append(image, node("small", "", index === 0 ? "主参考图" : `辅助参考图 ${index + 1}`));
    if (index > 0)
      card.append(
        button("设为主图", async () => {
          selection.references = [name, ...selection.references.filter((x) => x !== name)];
          markDirty("persona-form");
          renderReference();
        }),
      );
    card.append(
      button(
        "移除",
        async () => {
          selection.references = selection.references.filter((x) => x !== name);
          if (!selection.references.length) setCheck("p-reference-enabled", false);
          markDirty("persona-form");
          renderReference();
        },
        "link-button danger-text",
      ),
    );
    gallery.append(card);
  });
}

function actionDetail(item) {
  const detail = node("details", "action-detail");
  detail.append(node("summary", "", "查看拍摄条件与执行过程"));
  const conditions = Object.entries(item.requirements || {})
    .filter(([, val]) => val)
    .map(([key, val]) => `${conditionNames[key] || key}：${val}`);
  if (conditions.length) detail.append(node("p", "conditions", conditions.join("\n")));
  if (item.reference_warning) detail.append(node("p", "danger-text", item.reference_warning));
  for (const step of item.trace || []) {
    const row = node("div", "trace-row");
    row.append(
      node("strong", "", stageNames[step.stage] || step.stage),
      node(
        "span",
        "",
        `${decisionNames[step.status] || statusNames[step.status] || (step.status === "ok" ? "通过" : step.status || "")} ${step.detail || ""}`,
      ),
    );
    detail.append(row);
  }
  if (!conditions.length && !item.trace?.length) detail.append(node("p", "muted", "这条早期记录没有保存执行过程。"));
  return detail;
}
function requestDetail(item) {
  const request = item.request_summary;
  if (!request || typeof request !== "object" || Array.isArray(request) || !Object.keys(request).length) return null;
  const preparedOnly = request.submitted === false,
    submitted = request.submitted === true;
  const detail = node("details", "request-detail");
  detail.append(
    node(
      "summary",
      "",
      preparedOnly ? "查看请求准备摘要" : submitted ? "查看最终请求摘要" : "查看请求摘要（早期记录）",
    ),
  );
  if (request.notes)
    detail.append(
      node("p", "request-note", Array.isArray(request.notes) ? request.notes.join("\n") : String(request.notes)),
    );
  detail.append(
    node(
      "p",
      "muted",
      preparedOnly
        ? "此摘要是本地准备阶段快照，记录时尚未发起绘图请求；当前执行以任务状态为准。"
        : submitted
          ? "已开始请求尝试，不代表上游已受理或图片已生成。"
          : "早期记录未标明请求是否已发起。",
    ),
  );
  const mode = request.negative_mode || "disabled";
  const negativeSource =
    request.negative_source === "extra_body"
      ? "手动附加请求体"
      : request.negative_source === "plugin"
        ? "插件独立负面字段"
        : mode === "natural_language"
          ? "插件自然语言约束，编入正面描述"
          : request.negative_prompt_field
            ? "独立字段，早期记录未标明来源"
            : "无独立负面字段";
  const rows = [
    ["绘图模型", request.model || "接口默认"],
    ["负面处理", negativeModes[mode] || mode],
    ["负面来源", negativeSource],
    ["负面字段", request.negative_prompt_field || "未使用独立字段"],
    [
      "参考图",
      `${request.reference_count ?? 0} 张 · ${referenceSources[request.reference_source] || request.reference_source || "未记录来源"}`,
    ],
    ["接口超时", request.provider_timeout_sec != null ? `${request.provider_timeout_sec} 秒` : "未记录"],
    ["任务超时", request.task_timeout_sec != null ? `${request.task_timeout_sec} 秒` : "未记录"],
    [
      "有效生成超时",
      request.effective_timeout_sec != null ? `${request.effective_timeout_sec} 秒（两者取较短）` : "未记录",
    ],
  ];
  if (request.workflow_prompt_id) rows.push(["本地任务编号", request.workflow_prompt_id]);
  if (request.output_node) rows.push(["输出节点", request.output_node]);
  const info = node("div", "info-list request-info");
  for (const [label, content] of rows) {
    const row = node("div", "info-row");
    row.append(node("span", "", label), node("span", "", content));
    info.append(row);
  }
  detail.append(
    info,
    node("h4", "", preparedOnly ? "准备阶段正面提示词" : submitted ? "最终正面提示词" : "记录的正面提示词"),
    node("pre", "request-prompt", request.prompt || "未提交"),
    node("h4", "", preparedOnly ? "准备阶段独立负面提示词" : submitted ? "实际独立负面提示词" : "记录的独立负面提示词"),
    node(
      "pre",
      "request-prompt",
      request.negative_prompt ||
        (mode === "natural_language"
          ? preparedOnly
            ? "尚未提交；自然语言约束将在适配器处理时加入正面描述。"
            : "未使用独立字段；约束已写入正面描述。"
          : "未记录独立负面词。"),
    ),
    node("h4", "", preparedOnly ? "准备阶段生成参数" : submitted ? "实际生成参数" : "记录的生成参数"),
    node("pre", "request-options", JSON.stringify(request.options || {}, null, 2)),
  );
  if (mode === "disabled")
    detail.append(
      node(
        "p",
        "muted",
        request.negative_prompt_field
          ? "插件未自动发送角色负面词；此请求的独立负面字段来自手动附加请求体。"
          : "插件未自动发送角色负面词。可在模型接口设置自然语言约束，或确认接口支持后启用独立字段。",
      ),
    );
  if (item.failure_stage || item.error_stage)
    detail.append(
      node(
        "p",
        "danger-text",
        `失败阶段：${stageNames[item.failure_stage || item.error_stage] || item.failure_stage || item.error_stage}`,
      ),
    );
  return detail;
}
function renderDiagnostics() {
  const data = model.diagnostics || {},
    setup = $("setup-list");
  setup.replaceChildren();
  for (const step of data.setup || []) {
    const row = node("div", "setup-row"),
      body = node("div");
    body.append(
      node("strong", "", `${step.ok === true ? "✓" : step.ok === false ? "○" : "◇"} ${step.name}`),
      node("small", "", step.message),
    );
    row.append(
      body,
      button("前往设置", async () => setPage(step.page, true, step.name === "聊天模型" ? "llm" : "")),
    );
    setup.append(row);
  }
  const budget = data.budget || {};
  $("budget-status").replaceChildren(
    ...[
      ["messages", "主动消息"],
      ["photos", "主动照片"],
      ["llm", "角色判断"],
    ].map(([key, label]) => node("span", "", `${label} ${budget[key]?.used ?? 0} / ${budget[key]?.limit ?? "—"}`)),
    node("small", "", `${budget.day || ""} · ${budget.timezone || ""}`),
  );
  const container = $("diagnostic-list"),
    query = value("diagnostic-filter").toLowerCase(),
    rows = [];
  const items = (data.items || [])
    .filter((item) => !query || JSON.stringify(item).toLowerCase().includes(query))
    .slice(0, 40);
  if (!items.length) return empty(container, "暂无匹配的动作记录。可先预演角色反应，再发起一次请求。");
  for (const item of items) {
    const row = node("article", "diagnostic-row");
    row.dataset.key = item.id || `${item.umo}:${item.at}:${rows.length}`;
    row.dataset.signature = JSON.stringify(item);
    row.append(
      node("span", `badge ${item.status}`, decisionNames[item.status] || statusNames[item.status] || item.status),
      node("p", "", item.summary || item.request || item.reply || "主动联系机会"),
      node("small", "muted", `${item.umo || ""} · ${date(item.updated_at || item.at)}`),
    );
    if (item.error) row.append(node("p", "danger-text", item.error));
    if (item.reply && item.reply !== item.request) row.append(node("p", "", item.reply));
    const request = requestDetail(item);
    if (request) row.append(request);
    row.append(actionDetail(item));
    rows.push(row);
  }
  syncRows(container, rows);
}
function renderProviders() {
  const container = $("provider-list");
  container.replaceChildren();
  if (!model.providers.length) return empty(container, "请新增绘画接口。");
  for (const p of model.providers) {
    const el = button(
      "",
      async () => {
        if (await canReplace("provider-form")) fillProvider(p);
      },
      `select-item${p.name === selection.provider?.name ? " active" : ""}`,
    );
    el.replaceChildren(
      node("strong", "", p.name),
      node(
        "small",
        "",
        `${p.name === model.state.settings?.default_provider ? "默认 · " : ""}${p.kind} / ${p.model || "未设模型"}`,
      ),
    );
    if (p.error) el.append(node("small", "danger-text", p.error));
    container.append(el);
  }
}
function authDefaults(kind) {
  return kind === "gemini"
    ? { header: "x-goog-api-key", prefix: "" }
    : kind === "comfyui"
      ? { header: "Authorization", prefix: "" }
      : { header: "Authorization", prefix: "Bearer " };
}
let providerKind = "openai";
function defaultProviderAuth() {
  const defaults = authDefaults(value("v-kind"));
  set("v-header", defaults.header);
  set("v-prefix", defaults.prefix);
  markDirty("provider-form");
}
function changeProviderKind() {
  const before = authDefaults(providerKind),
    kind = value("v-kind"),
    next = authDefaults(kind);
  if (value("v-header") === before.header && $("v-prefix").value === before.prefix) {
    set("v-header", next.header);
    set("v-prefix", next.prefix);
  }
  const mode = value("v-negative-mode");
  if (providerKind === "novelai" && kind !== "novelai") set("v-negative-mode", "disabled");
  renderProviderFields(providerKind !== "novelai" ? mode : "disabled");
  providerKind = kind;
}
function providerNegativeMode(p) {
  if (p.kind === "novelai") return "field";
  if (p.kind === "comfyui") return p.workflow_fields?.negative_prompt ? "field" : "disabled";
  return (
    p.negative_mode ||
    p.capabilities?.negative_mode ||
    (p.kind === "custom" && p.negative_prompt === true ? "field" : "disabled")
  );
}
function renderProviderFields(selectedMode = value("v-negative-mode")) {
  const kind = value("v-kind");
  let workflowFields = {};
  try {
    workflowFields = JSON.parse(value("v-workflow-fields") || "{}");
  } catch {
    /* Editable JSON may be incomplete. */
  }
  const modes =
    kind === "comfyui"
      ? [workflowFields?.negative_prompt ? "field" : "disabled"]
      : kind === "novelai"
        ? ["field"]
        : kind === "gemini"
          ? ["disabled", "natural_language"]
          : ["disabled", "natural_language", "field"];
  fillSelect(
    "v-negative-mode",
    modes.map((mode) => ({ value: mode, label: negativeModes[mode] })),
    modes.includes(selectedMode) ? selectedMode : modes[0],
  );
  $("v-negative-mode").disabled = ["novelai", "comfyui"].includes(kind);
  const field = value("v-negative-mode") === "field" && !["novelai", "comfyui"].includes(kind);
  $("v-negative-field-row").hidden = !field;
  $("v-negative-field").disabled = !field;
  setText(
    "v-negative-help",
    kind === "comfyui"
      ? workflowFields?.negative_prompt
        ? "按 negative_prompt 映射写入工作流的负面节点，不会追加到正面提示词。"
        : "未配置 negative_prompt 映射：保留工作流原有负面内容，不自动发送角色负面词，也不会追加到正面提示词。"
      : kind === "novelai"
        ? "NovelAI 固定使用原生独立负面通道；负面词不会拼入正面标签。"
        : value("v-negative-mode") === "field"
          ? kind === "openai"
            ? "仅适用于明确支持独立负面字段的中转接口。OpenAI 原生 Images 没有通用负面字段，请先核对接口文档。"
            : "按指定字段路径发送负面词，不再拼入正面提示词。"
          : value("v-negative-mode") === "natural_language"
            ? "将负面词转为自然语言约束加入正面描述。仅适用于理解自然语言指令的模型；标签模型应使用独立负面字段。"
            : "负面词不发送，也不会追加到正面提示词；可避免标签模型把禁止内容画进图片。",
  );
  setText("v-model-label", kind === "comfyui" ? "工作流显示名称" : "模型");
  $("v-model").placeholder = kind === "comfyui" ? "例如：角色自拍 SDXL；不替换工作流模型节点" : "可手动输入模型名";
  $("v-endpoint").placeholder = kind === "comfyui" ? "http://127.0.0.1:8188" : "https://api.example.com";
  $("v-prefix").placeholder = kind === "comfyui" ? "无前缀；可按本地服务鉴权设置" : "Bearer ";
  setText(
    "provider-auth-help",
    kind === "comfyui"
      ? "ComfyUI 本地服务通常无需 API Key。如服务配置了鉴权，可在这里设置请求头与前缀。"
      : "Gemini 原生接口默认使用 x-goog-api-key；中转服务可保留自定义认证头。切换类型时保留自定义值。",
  );
  $("v-edit-row").hidden = kind === "comfyui";
  $("v-edit").disabled = kind === "comfyui";
  for (const id of [
    "v-extra",
    "v-response",
    "v-generation-path",
    "v-edit-path",
    "v-models-path",
    "v-allow-urls",
    "v-image-hosts",
  ]) {
    $(id).closest("label").hidden = kind === "comfyui";
    $(id).disabled = kind === "comfyui";
  }
  document.querySelectorAll("[data-provider-kinds]").forEach((el) => {
    const enabled = el.dataset.providerKinds.split(" ").includes(kind);
    el.hidden = !enabled;
    el.querySelectorAll("input,select,textarea").forEach((input) => {
      input.disabled = !enabled;
    });
  });
  renderProviderTimeout();
}
function renderProviderTimeout() {
  const providerTimeout = num("v-timeout") || 180,
    taskTimeout = model.state.settings?.generation?.timeout_sec || 180;
  setText(
    "v-timeout-summary",
    `接口超时 ${providerTimeout} 秒；已保存的任务生成超时 ${taskTimeout} 秒。有效生成超时为 ${Math.min(providerTimeout, taskTimeout)} 秒，聊天、工作台与测试图共用此限制。`,
  );
}
function fillProvider(p) {
  selection.provider = structuredClone(p);
  for (const [id, key] of [
    ["v-name", "name"],
    ["v-kind", "kind"],
    ["v-endpoint", "endpoint"],
    ["v-model", "model"],
    ["v-response", "response_path"],
  ])
    set(id, p[key] || (key === "kind" ? "openai" : ""));
  providerKind = p.kind || "openai";
  const auth = authDefaults(providerKind);
  set("v-key", "");
  set("v-header", p.auth_header ?? auth.header);
  set("v-prefix", p.auth_prefix ?? auth.prefix);
  set("v-timeout", p.timeout || p.timeout_sec || 180);
  set("v-extra", JSON.stringify(p.extra_body || {}, null, 2));
  setCheck("v-edit", p.supports_image_edit);
  setCheck("v-set-default", p.name === model.state.settings?.default_provider);
  set("v-negative-field", p.negative_prompt_field ?? "negative_prompt");
  setText("provider-default", p.name === model.state.settings?.default_provider ? "默认绘画接口" : "独立接口");
  setText(
    "v-key-state",
    p.has_api_key || p.api_key_set ? "已保存密钥；留空保留，密钥不回显。" : "密钥不回显，填写后保存。",
  );
  for (const [id, key] of [
    ["v-generation-path", "generation_path"],
    ["v-edit-path", "edit_path"],
    ["v-models-path", "models_path"],
  ])
    set(id, p[key]);
  for (const [id, key] of [
    ["v-prompt-field", "prompt_field"],
    ["v-model-field", "model_field"],
    ["v-reference-field", "reference_field"],
    ["v-reference-mime", "reference_mime_field"],
    ["v-models-response", "models_response_path"],
  ])
    set(id, p[key]);
  set("v-prompt-language", p.prompt_language || "original");
  set("v-reference-format", p.reference_format || "data_url");
  set("v-supported-sizes", Array.isArray(p.supported_sizes) ? p.supported_sizes.join("\n") : p.supported_sizes || "");
  setCheck("v-seed", p.supports_seed);
  setCheck("v-sampler", p.supports_sampler);
  set("v-options", p.option_fields ? JSON.stringify(p.option_fields, null, 2) : "");
  setCheck("v-allow-urls", p.allow_image_urls);
  setCheck("v-clear-key", false);
  set(
    "v-image-hosts",
    Array.isArray(p.allowed_image_hosts) ? p.allowed_image_hosts.join("\n") : p.allowed_image_hosts || "",
  );
  set("v-workflow", p.workflow ? JSON.stringify(p.workflow, null, 2) : "");
  set("v-workflow-fields", p.workflow_fields ? JSON.stringify(p.workflow_fields, null, 2) : "");
  set("v-output-node", p.output_node);
  setText("v-workflow-import-status", "");
  renderProviderFields(providerNegativeMode(p));
  $("v-name").readOnly = model.providers.some((x) => x.name === p.name);
  available("delete-provider", model.providers.length > 1 && model.providers.some((x) => x.name === p.name));
  $("image-model-options").replaceChildren();
  $("provider-test-result").replaceChildren();
  if (p.error) $("provider-test-result").append(node("p", "danger-text", `当前配置无法使用，请修正后保存：${p.error}`));
  markDirty("provider-form", false);
  renderProviders();
}
function readProvider() {
  let extra;
  try {
    extra = value("v-kind") === "comfyui" ? {} : JSON.parse(value("v-extra") || "{}");
  } catch {
    throw new Error("附加请求体需要是有效 JSON");
  }
  if (!extra || typeof extra !== "object" || Array.isArray(extra)) throw new Error("附加请求体需要是 JSON 对象");
  const kind = value("v-kind"),
    mode = kind === "novelai" ? "field" : value("v-negative-mode");
  let fields;
  if (kind === "custom" && value("v-options")) {
    try {
      fields = JSON.parse(value("v-options"));
    } catch {
      throw new Error("参数字段映射需要是有效 JSON");
    }
    if (!fields || typeof fields !== "object" || Array.isArray(fields)) throw new Error("参数字段映射需要是 JSON 对象");
  }
  const data = {
    name: value("v-name"),
    kind,
    endpoint: value("v-endpoint"),
    model: value("v-model"),
    prompt_language: value("v-prompt-language"),
    api_key: value("v-key"),
    auth_header: value("v-header"),
    auth_prefix: $("v-prefix").value,
    timeout: num("v-timeout"),
    extra_body: extra,
    response_path: value("v-response"),
    generation_path: value("v-generation-path"),
    edit_path: value("v-edit-path"),
    models_path: value("v-models-path"),
    allow_image_urls: check("v-allow-urls"),
    allowed_image_hosts: $("v-image-hosts")
      .value.split(/\r?\n/)
      .map((x) => x.trim())
      .filter(Boolean),
    clear_api_key: check("v-clear-key"),
    supports_image_edit: check("v-edit"),
    negative_mode: mode,
    negative_prompt: mode === "field",
    set_default: check("v-set-default"),
  };
  if (mode === "field" && kind !== "novelai")
    data.negative_prompt_field = value("v-negative-field") || "negative_prompt";
  if (kind === "custom") {
    data.supports_seed = check("v-seed");
    data.supports_sampler = check("v-sampler");
    if (fields !== undefined) data.option_fields = fields;
    else data.reset_option_fields = true;
    for (const [id, key] of [
      ["v-prompt-field", "prompt_field"],
      ["v-model-field", "model_field"],
      ["v-reference-field", "reference_field"],
      ["v-reference-mime", "reference_mime_field"],
      ["v-models-response", "models_response_path"],
    ])
      if (value(id) || Object.hasOwn(selection.provider || {}, key)) data[key] = value(id);
    data.reference_format = value("v-reference-format");
  }
  if (kind === "openai" || kind === "custom") {
    const sizes = $("v-supported-sizes")
      .value.split(/\r?\n/)
      .map((x) => x.trim())
      .filter(Boolean);
    if (sizes.length) data.supported_sizes = sizes;
    else if (Object.hasOwn(selection.provider || {}, "supported_sizes")) data.supported_sizes = null;
  }
  if (kind === "comfyui") {
    data.workflow = parseWorkflow(value("v-workflow"));
    data.workflow_fields = parseJsonObject(value("v-workflow-fields"), "工作流字段映射");
    if (typeof data.workflow_fields.prompt !== "string" || !data.workflow_fields.prompt.trim())
      throw new Error("请填写 prompt 的工作流字段映射，例如 6.inputs.text；节点 ID 需要与导入的工作流一致");
    data.output_node = value("v-output-node");
    data.negative_mode = data.workflow_fields.negative_prompt ? "field" : "disabled";
    data.negative_prompt = Boolean(data.workflow_fields.negative_prompt);
    data.supports_image_edit = Boolean(data.workflow_fields.reference);
    delete data.negative_prompt_field;
  }
  return data;
}
function parseJsonObject(text, label) {
  let result;
  try {
    result = JSON.parse(text || "{}");
  } catch {
    throw new Error(`${label}需要是有效 JSON`);
  }
  if (!result || typeof result !== "object" || Array.isArray(result)) throw new Error(`${label}需要是 JSON 对象`);
  return result;
}
function parseWorkflow(text) {
  const workflow = parseJsonObject(text, "API 工作流");
  if (Array.isArray(workflow.nodes) || Array.isArray(workflow.links))
    throw new Error("这是 ComfyUI 前端画布格式，请在 ComfyUI 中导出 API 格式工作流 JSON");
  if (
    !Object.keys(workflow).length ||
    !Object.values(workflow).every(
      (item) =>
        item &&
        typeof item === "object" &&
        typeof item.class_type === "string" &&
        item.inputs &&
        typeof item.inputs === "object" &&
        !Array.isArray(item.inputs),
    )
  )
    throw new Error("API 工作流应以节点 ID 为键，每个节点包含 class_type 和 inputs");
  return workflow;
}
function renderLlmOptions(selected) {
  fillSelect(
    "l-provider",
    model.llms.map((p) => ({ value: p.id, label: `${p.id} · ${p.model || p.type || "聊天模型"}` })),
    selected ?? null,
    "沿用当前会话模型",
  );
  renderLlmModels();
}
function renderLlmModels() {
  const llm = model.llms.find((p) => p.id === value("l-provider"));
  $("llm-model-options").replaceChildren(
    ...(llm?.models || []).map((m) => {
      const el = node("option");
      el.value = typeof m === "string" ? m : m.id || m.name;
      return el;
    }),
  );
}
function fillLlm() {
  const s = model.state.settings?.llm || {};
  renderLlmOptions(s.provider_id || "");
  set("l-model", s.model);
  set("l-timeout", s.timeout_sec || 60);
  setCheck("l-fallback", s.fallback_to_current !== false);
  markDirty("llm-form", false);
}
async function loadLlm() {
  const result = await api("llm/providers");
  model.llms = result.items || [];
  model.astrbotPersonas = result.personas || [];
  renderSelectors();
  if (!dirty.has("llm-form")) fillLlm();
  else renderLlmOptions();
  if (!dirty.has("persona-form") && selection.persona)
    fillPersona(model.personas.find((p) => p.id === selection.persona.id) || selection.persona);
}
function fillActive() {
  const a = model.state.settings?.active || {},
    m = model.state.settings?.good_morning || {};
  setCheck("a-enabled", a.enabled);
  set("a-timezone", a.timezone || "Asia/Shanghai");
  set("a-start", a.default_start || "09:00");
  set("a-end", a.default_end || "22:00");
  set("a-interval", a.check_interval_sec ?? 30);
  set("a-gap", a.min_gap_sec ?? 3600);
  set("a-idle", a.min_idle_sec ?? 1800);
  set("a-silence", a.silence_after ?? 3);
  set("a-silence-hours", a.silence_hours ?? 24);
  set("a-concurrency", a.max_concurrent_targets ?? 3);
  setCheck("m-enabled", m.enabled);
  set("m-timezone", m.timezone || "Asia/Shanghai");
  set("m-start", m.start || "07:00");
  set("m-end", m.end || "10:00");
  set("m-attempts", m.max_attempts ?? 3);
  set("m-retry-interval", m.retry_interval_sec ?? 900);
  set("m-image-mode", ["prefer_photo", "auto", "text_only"].includes(m.image_mode) ? m.image_mode : "prefer_photo");
  set("a-jitter", a.jitter_percent ?? 15);
  const b = model.state.settings?.proactive_budget || {};
  for (const [key, fallback] of [
    ["messages", 10],
    ["photos", 2],
    ["llm", 24],
  ])
    set(`b-${key}`, b[key] ?? fallback);
  set("b-timezone", b.timezone || "Asia/Shanghai");
  markDirty("active-form", false);
}
function fillReplyImages() {
  const config = model.state.settings?.reply_images || {};
  setCheck("r-enabled", config.enabled);
  set("r-probability", config.default_probability ?? 20);
  set("r-interval", config.min_interval_sec ?? 300);
  set("r-max-wait", config.max_wait_sec ?? 30);
  fillSelect(
    "r-provider",
    model.providers.map((p) => ({ value: p.name, label: p.name })),
    config.provider || "",
    "使用默认绘画接口",
  );
  if (config.provider && !model.providers.some((p) => p.name === config.provider)) {
    const option = node("option", "", `${config.provider}（接口已移除，请重新选择）`);
    option.value = config.provider;
    $("r-provider").append(option);
    $("r-provider").value = config.provider;
  }
  markDirty("reply-images-form", false);
}
const targetScope = (t) =>
  t?.scope === "group" || (!t?.scope && /:GroupMessage:/.test(t?.umo || "")) ? "group" : "private";
function renderTargets() {
  const container = $("target-list");
  container.replaceChildren();
  const filter = value("target-scope-filter"),
    targets = model.targets.filter((t) => filter === "all" || targetScope(t) === filter);
  if (!targets.length)
    return empty(
      container,
      model.targets.length ? "这个范围下暂无聊天目标。" : "尚未发现聊天目标，先让机器人在所需私聊或群聊中回复一次。",
    );
  for (const t of targets) {
    const group = targetScope(t) === "group",
      el = button(
        "",
        async () => {
          if (await canReplace("target-form")) fillTarget(t);
        },
        `select-item${t.umo === selection.target?.umo ? " active" : ""}`,
      );
    el.replaceChildren(
      node("strong", "", t.name || t.sender_id || t.umo),
      node(
        "small",
        "",
        `${group ? "群聊" : "私聊"} · 配图${t.reply_image_enabled ? ` ${t.reply_image_probability ?? model.state.settings?.reply_images?.default_probability ?? 20}%` : "关闭"}${group ? "" : ` · 主动${t.enabled ? "开启" : "关闭"}`}`,
      ),
    );
    container.append(el);
  }
}
function fillTarget(t) {
  selection.target = structuredClone(t);
  const a = model.state.settings?.active || {},
    m = model.state.settings?.good_morning || {},
    group = targetScope(t) === "group";
  set("t-umo", t.umo);
  $("t-umo").readOnly = true;
  fillSelect(
    "t-persona",
    model.personas.map((p) => ({ value: p.id, label: p.name || p.id })),
    t.persona_id || "",
    "默认视觉角色",
  );
  set("t-timezone", t.timezone || "");
  set("t-start", t.start || a.default_start || "09:00");
  set("t-end", t.end || a.default_end || "22:00");
  set("t-gap", t.min_gap_sec ?? a.min_gap_sec ?? 3600);
  set("t-idle", t.min_idle_sec ?? a.min_idle_sec ?? 1800);
  set("t-silence", t.silence_after ?? a.silence_after ?? 3);
  setCheck("t-enabled", !group && t.enabled);
  setCheck("t-image", !group && t.with_image);
  setCheck("t-morning", !group && t.morning_enabled !== false);
  set("t-morning-start", t.morning_start || m.start || "07:00");
  set("t-morning-end", t.morning_end || m.end || "10:00");
  setCheck("t-reply-enabled", t.reply_image_enabled);
  set(
    "t-reply-probability",
    t.reply_image_probability ?? model.state.settings?.reply_images?.default_probability ?? 20,
  );
  setText(
    "target-status",
    !t.umo
      ? "等待发现会话"
      : group
        ? "群聊 · 回复配图"
        : t.silent_until && t.silent_until > Date.now() / 1000
          ? `静默至 ${date(t.silent_until)}`
          : t.enabled
            ? "私聊 · 主动已开启"
            : "私聊 · 主动未开启",
  );
  setText(
    "t-scope-help",
    group
      ? "群聊：仅在机器人正常回复时才可能配图；不会主动联系或发送早安。"
      : "私聊：可分别开启回复配图、主动联系和早安。使用 AstrBot 完整 unified_msg_origin。",
  );
  setText(
    "t-proactive-help",
    group
      ? "群聊不支持主动联系与每日早安。以下设置已停用，不影响上方回复配图。"
      : "仅在开启私聊主动联系后执行，早安与普通主动策略分别控制。",
  );
  const clocks = t.clock || {};
  setText(
    "t-clock",
    group
      ? ""
      : t.clock_error
        ? `后台时钟读取失败：${t.clock_error}`
        : clocks.active && clocks.morning
          ? `后台读取时刻（刷新页面更新）：普通主动 ${clocks.active.now} · ${clocks.active.timezone}；早安 ${clocks.morning.now} · ${clocks.morning.timezone}`
          : "保存后刷新，可查看后台采用的当前时间与时区。",
  );
  renderTargetDiagnostics(t);
  if (t.umo && !group)
    inspectTarget(t.umo).catch((error) => {
      if (value("t-umo") === t.umo) setText("target-diagnostics", `只读检查暂不可用：${error.message}`);
    });
  $("target-proactive-fields")
    .querySelectorAll("input,select,textarea")
    .forEach((input) => {
      input.disabled = group;
    });
  setText(
    "t-reply-help",
    model.state.settings?.reply_images?.enabled
      ? "全局配图已开启；开启本聊天后按这里的概率抽取，再由角色决定是否配图。"
      : "全局配图当前关闭。可以先保存本聊天设置，再打开上方全局开关。",
  );
  const exists = model.targets.some((x) => x.umo === t.umo);
  available("delete-target", exists);
  available("test-target", exists && !group);
  const save = $("target-form").querySelector('[type="submit"]');
  save.disabled = !exists;
  save.dataset.unavailable = exists ? "false" : "true";
  available("refresh-target-diagnostics", exists && !group);
  $("target-test-result").replaceChildren();
  markDirty("target-form", false);
  renderTargets();
}
function renderTargetDiagnostics(target) {
  const container = $("target-diagnostics");
  container.replaceChildren();
  if (targetScope(target) === "group") return;
  const diagnostics = target.diagnostics;
  if (!diagnostics) return empty(container, "刷新可读取已保存配置的主动检查结果。");
  container.append(
    node(
      "p",
      "muted",
      `只读检查 · ${date(diagnostics.checked_at)}。使用已保存设置，不消耗模型或生图预算；检查机会不保证发送。`,
    ),
  );
  for (const [key, label] of [
    ["active", "普通主动"],
    ["morning", "每日早安"],
  ]) {
    const state = diagnostics[key];
    if (!state) continue;
    const card = node("div", "diagnostic-row");
    card.append(node("strong", "", `${label} · ${state.eligible ? "可进入角色判断" : "当前不触发"}`));
    for (const blocker of state.blockers || []) card.append(node("p", "", blocker.message));
    card.append(
      node(
        "p",
        "muted",
        state.image_allowed
          ? "图片条件允许，是否拍照由角色决定。"
          : `本轮不允许图片：${state.image_reason || "条件未满足"}`,
      ),
    );
    card.append(
      node(
        "small",
        "",
        `下次可检查：${date(state.next_check_at)}${state.retry_at ? ` · 重试最早 ${date(state.retry_at)}` : ""}${key === "morning" ? ` · 今日尝试 ${state.attempts ?? 0}/${state.max_attempts ?? "—"}` : ""}`,
      ),
    );
    const details = node("details");
    details.append(node("summary", "", "查看生效设置与来源"));
    const labels = {
      timezone: "时区",
      start: "开始时间",
      end: "结束时间",
      min_idle_sec: "最小空闲秒数",
      min_gap_sec: "最小间隔秒数",
      silence_after: "未回复次数上限",
      enabled: "策略开关",
      target_enabled: "目标开关",
      with_image: "允许图片",
      morning_enabled: "允许早安",
    };
    for (const [name, item] of Object.entries(state.effective || {}))
      details.append(
        node(
          "p",
          "muted",
          `${labels[name] || name}：${String(item.value)}（${item.source === "target" ? "本聊天" : item.source === "good_morning" ? "全局早安" : "全局主动"}）`,
        ),
      );
    card.append(details);
    container.append(card);
  }
}
async function inspectTarget(umo) {
  const sequence = ++targetInspectionSeq,
    diagnostics = await api("targets/inspect", "POST", { umo });
  if (sequence !== targetInspectionSeq || value("t-umo") !== umo) return;
  const target = model.targets.find((item) => item.umo === umo);
  if (target) {
    target.diagnostics = diagnostics;
    renderTargetDiagnostics(target);
  }
}
function readTarget() {
  const patch = {
    persona_id: value("t-persona"),
    reply_image_enabled: check("t-reply-enabled"),
    reply_image_probability: num("t-reply-probability"),
  };
  if (targetScope(selection.target) === "group")
    return { ...patch, enabled: false, with_image: false, morning_enabled: false };
  return {
    ...patch,
    enabled: check("t-enabled"),
    timezone: value("t-timezone"),
    start: value("t-start"),
    end: value("t-end"),
    min_gap_sec: num("t-gap"),
    min_idle_sec: num("t-idle"),
    silence_after: num("t-silence"),
    with_image: check("t-image"),
    morning_enabled: check("t-morning"),
    morning_start: value("t-morning-start"),
    morning_end: value("t-morning-end"),
  };
}
function fillSettings() {
  const s = model.state.settings || {},
    c = s.integration || {},
    d = s.dialogue || {},
    q = s.moderation || {},
    g = s.generation || {};
  setCheck("c-enabled", c.enabled !== false);
  set("c-mode", c.mode || "native_tools");
  setCheck("c-strict", true);
  set("c-timeout", d.timeout_sec ?? 60);
  set("c-context", d.context_turns ?? 12);
  set("c-confirmation", d.confirmation_ttl_sec ?? 1800);
  setCheck("q-enabled", q.enabled !== false);
  set("q-daily", q.daily_limit ?? 5);
  set("q-interval", q.min_interval_sec ?? 20);
  set("q-concurrency", q.max_concurrency ?? 1);
  set("q-timezone", q.timezone || "Asia/Shanghai");
  set("d-concurrency", g.max_concurrency ?? 2);
  set("d-timeout", g.timeout_sec ?? 180);
  set("d-resolution", g.resolution || "1K");
  set("d-send-format", g.send_format || "jpeg");
  for (const [id, key, fallback] of [
    ["d-steps", "steps", 28],
    ["d-scale", "scale", 5],
    ["d-sampler", "sampler", "k_euler_ancestral"],
    ["d-seed", "seed", -1],
    ["d-history", "max_history", 100],
  ])
    set(id, g[key] ?? fallback);
  const lifetimes = s.state_lifetimes || {};
  for (const [key, fallback] of [
    ["outfit", 0],
    ["pose", 1800],
    ["expression", 1800],
    ["scene", 14400],
  ])
    set(`s-${key}-life`, lifetimes[key + "_sec"] ?? fallback);
  markDirty("settings-form", false);
}
// Mirrors common.canvas_size: about edge² pixels, sides multiples of 64, ≤ 4096.
function canvasSize(ratio, tier) {
  const edge = { "1K": 1024, "2K": 2048, "4K": 4096 }[tier] || 1024;
  const [w, h] = ratio.split(":").map(Number),
    value = w / h;
  let width = edge * Math.sqrt(value),
    height = edge / Math.sqrt(value);
  const scale = Math.min(1, 4096 / Math.max(width, height));
  // Round first so 3072.0 computed as 3071.9999 does not drop a 64-step.
  const side = (v) => Math.max(64, Math.floor(Math.floor(Math.round(v * scale * 1e6) / 1e6) / 64) * 64);
  width = side(width);
  height = side(height);
  return [width, height];
}
function fillGenerationDefaults() {
  if (dirty.has("generate-form")) return;
  const g = model.state.settings?.generation || {};
  const [width, height] = canvasSize("2:3", g.resolution);
  set("g-width", width);
  set("g-height", height);
  for (const [id, key, fallback] of [
    ["g-steps", "steps", 28],
    ["g-scale", "scale", 5],
    ["g-seed", "seed", -1],
  ])
    set(id, g[key] ?? fallback);
  set("g-aspect-ratio", g.aspect_ratio || "");
  set("g-image-size", g.image_size || "");
  if (!selection.previewJob) {
    set("g-persona", model.state.settings?.current_persona);
    set("s-persona", model.state.settings?.current_persona);
    set("g-provider", model.state.settings?.default_provider);
  }
  renderGenerationCapabilities();
}
function renderGenerationCapabilities() {
  const provider = model.providers.find((p) => p.name === value("g-provider")),
    cap = provider?.capabilities || {};
  const override = check("g-override"),
    dimensions = provider?.kind !== "gemini";
  const mapped = (key) =>
    provider?.kind === "comfyui"
      ? Boolean(provider.workflow_fields?.[key])
      : provider?.kind !== "custom" || !provider.option_fields || Boolean(provider.option_fields[key]);
  for (const id of ["g-width", "g-height"]) {
    $(id).disabled = !override || !dimensions || !mapped(id.slice(2));
    $(id).step = provider?.kind === "openai" ? "16" : "64";
    $(id).closest("label").hidden = !dimensions;
  }
  for (const id of ["g-steps", "g-scale"]) $(id).disabled = !override || !cap.sampler || !mapped(id.slice(2));
  $("g-seed").disabled = !override || !cap.seed || !mapped("seed");
  for (const id of ["g-aspect-ratio", "g-image-size"]) {
    $(id).disabled = !override || provider?.kind !== "gemini";
    $(id).closest("label").hidden = provider?.kind !== "gemini";
  }
  const submit = $("generate-form").querySelector('[type="submit"]');
  submit.disabled = cap.text_to_image === false;
  submit.dataset.unavailable = cap.text_to_image === false ? "true" : "false";
  const providerTimeout = provider?.timeout || provider?.timeout_sec || 180,
    taskTimeout = model.state.settings?.generation?.timeout_sec || 180;
  setText(
    "g-capabilities",
    provider?.error
      ? `接口配置错误：${provider.error}。请到模型接口修正后保存。`
      : `${cap.dimensions || "尺寸取决于模型"}。${override ? "只提交接口支持的参数。" : "使用已保存默认参数，由适配器按模型能力处理。"}${cap.identity_reference ? ` ${cap.identity_reference}` : ""} 参考图上限：${cap.max_reference_images || 1} 张。负面处理：${cap.negative_prompt_mode || negativeModes[providerNegativeMode(provider || {})]}。有效生成超时：${Math.min(providerTimeout, taskTimeout)} 秒（接口 ${providerTimeout} / 任务 ${taskTimeout} 秒）。`,
  );
}
function readGenerationOptions() {
  if (!check("g-override")) return {};
  const options = {};
  for (const [id, key] of [
    ["g-width", "width"],
    ["g-height", "height"],
    ["g-steps", "steps"],
    ["g-scale", "scale"],
    ["g-seed", "seed"],
  ])
    if (!$(id).disabled) options[key] = num(id);
  for (const [id, key] of [
    ["g-aspect-ratio", "aspect_ratio"],
    ["g-image-size", "image_size"],
  ])
    if (!$(id).disabled && value(id)) options[key] = value(id);
  return options;
}
function renderOverview() {
  const state = model.state,
    p = state.persona || {},
    s = state.settings || {},
    inflight = model.jobs.filter(activeJob),
    total = model.jobs.length;
  setText("overview-name", p.name || "默认人设");
  setText("overview-description", p.description || "先在“角色”页填写固定外观与参考图，再开始第一张画面。");
  setText("app-version", state.integration?.version ? `v${state.integration.version}` : "");
  $("overview-chips").replaceChildren(
    ...[
      `绘画 ${s.default_provider || "未配置"}`,
      `参考图 ${p.reference_asset ? "已保存" : "未设置"}`,
      s.integration?.mode === "compatibility" ? "兼容动作模式" : "原生工具模式",
    ].map((x) => node("span", "", x)),
  );
  setText(
    "overview-state",
    Object.values(p.state || {})
      .filter(Boolean)
      .join(" · ") || "尚未设置",
  );
  setText("overview-jobs", inflight.length);
  setText("overview-job-detail", `等待 / 进行中 · 共 ${total} 条任务`);
  setText("overview-targets", model.targets.filter((t) => t.enabled).length);
  setText("overview-target-detail", `已启用 · 共 ${model.targets.length} 个目标`);
  const integration = state.integration || {},
    capabilities = state.capabilities || {};
  const rows = [
    ["对话动作", s.integration?.enabled === false ? "已关闭" : "已开启"],
    ["集成方式", s.integration?.mode === "compatibility" ? "兼容消息解析" : "AstrBot 原生工具"],
    ["当前会话模型", integration.provider_id || integration.chat_provider || "沿用 AstrBot 配置"],
    ["页面连接", bridge ? "AstrBot 内嵌管理页" : "兼容控制台"],
    ["能力状态", integration.message || capabilities.message || "以实际 Provider 与平台支持为准"],
  ];
  if (integration.provider_error) rows.push(["绘画配置错误", integration.provider_error]);
  $("integration-summary").replaceChildren(
    ...rows.map(([key, val]) => {
      const el = node("div", "info-row");
      el.append(node("span", "", key), node("span", key === "绘画配置错误" ? "danger-text" : "", val));
      return el;
    }),
  );
  const tasks = $("overview-task-list");
  tasks.replaceChildren();
  if (!model.jobs.length) empty(tasks, "暂无任务，去“生图”页提交一次生成。");
  for (const job of model.jobs.slice(0, 4)) {
    const row = node("div", "compact-row"),
      body = node("div");
    body.append(
      node("span", "", String(job.caption || job.raw || job.request?.text || job.text || jobId(job)).slice(0, 55)),
      node("small", "", date(job.updated_at || job.created_at || job.at)),
    );
    row.append(body, node("span", `badge ${job.status}`, statusNames[job.status] || job.status));
    tasks.append(row);
  }
  setText("capability-detail", JSON.stringify({ capabilities, integration }, null, 2));
  renderSessions();
}
function renderSessions() {
  const container = $("session-list");
  container.replaceChildren();
  if (!model.sessions.length) return empty(container, "对话产生视觉动作后，会话状态会显示在这里。");
  for (const s of model.sessions.slice(0, 30)) {
    const row = node("div", "session-row"),
      identity = node("div");
    identity.append(
      node("strong", "", s.umo || s.unified_msg_origin || "会话"),
      node("small", "", `${s.persona_id || "默认人设"} · ${date(s.updated_at)}`),
    );
    const state = s.state || s.visual_state || {};
    row.append(
      identity,
      node(
        "div",
        "",
        Object.values(state)
          .filter((x) => typeof x === "string" && x)
          .join(" · ") || "尚无动态状态",
      ),
      button("用于生图", async () => {
        set("g-umo", s.umo || s.unified_msg_origin);
        if (s.persona_id) set("g-persona", s.persona_id);
        setPage("studio");
      }),
    );
    container.append(row);
  }
}
function safeImage(source) {
  return typeof source === "string" && /^data:image\/(png|jpeg|webp|gif|avif);base64,/i.test(source) ? source : "";
}
function jobImage(job) {
  return safeImage(
    job.image ||
      job.image_url ||
      job.result?.image ||
      model.history.find((h) => h.job_id === jobId(job) || h.id === jobId(job))?.image,
  );
}
function canResendImage(job) {
  if (
    !jobId(job) ||
    !job.asset ||
    job.cancel_requested ||
    typeof job.umo !== "string" ||
    !/^[^:\s]+:[^:\s]+:.+$/.test(job.umo) ||
    job.umo.startsWith("webui:")
  )
    return false;
  if (["delivery_failed", "uncertain"].includes(job.status)) return true;
  return job.status === "sent" && ["chat", "active", "morning", "reply_image"].includes(job.source);
}
async function resendImage(job) {
  const id = jobId(job);
  if (resending.has(id) || !canResendImage(job)) return;
  resending.add(id);
  renderJobs();
  renderHistory();
  try {
    const needsConfirmation = ["uncertain", "sent"].includes(job.status);
    const message =
      job.status === "sent"
        ? "状态已发送不保证实际收到。请先检查目标聊天记录，确认未收到后再补发同一张原图；补发可能造成重复消息。"
        : "先检查目标聊天记录。确认没有收到这张图片后，再补发同一张原图；补发可能造成重复消息。";
    if (
      needsConfirmation &&
      !(await confirmAction(job.status === "sent" ? "确认未收到后补发原图" : "核对后补发原图", message, {
        requireUncertainCheck: true,
      }))
    )
      return;
    const result = await api("jobs/resend", "POST", { id, confirm_uncertain: needsConfirmation });
    notice(result.message || result.error || "原图补发操作已完成，请查看任务的发送状态。", result.ok === false);
    await refreshJobs();
  } finally {
    resending.delete(id);
    renderJobs();
    renderHistory();
  }
}
function deliveryActions(actions, body, job) {
  if (job.status === "delivery_failed")
    body.append(node("p", "danger-text", "图片已生成并保存，补发将发送同一张原图，不会重新生图。"));
  if (job.status === "uncertain")
    body.append(node("p", "danger-text", "请先检查目标聊天记录，确认原图尚未收到，再补发。"));
  if (job.delivery_evidence === "unverified")
    body.append(node("p", "danger-text", "平台未提供可核对的发送回执，发送状态不保证实际收到，请检查目标聊天记录。"));
  if (job.delivery_evidence === "call_completed")
    body.append(node("p", "muted", "发送调用已完成，终端送达未知；请核对目标聊天记录。"));
  if (canResendImage(job)) {
    const resend = button(
      resending.has(jobId(job))
        ? "正在补发原图…"
        : job.status === "sent"
          ? "确认未收到后补发原图"
          : job.status === "uncertain"
            ? "核对后补发原图"
            : "补发原图",
      () => resendImage(job),
    );
    resend.disabled = resending.has(jobId(job));
    actions.append(resend);
  }
  if (job.status === "sending") {
    const pending = button("正在发送原图…", () => {});
    pending.disabled = true;
    actions.append(pending);
  }
}
function renderJobs() {
  const container = $("job-list"),
    rows = [];
  if (!model.jobs.length) empty(container, "暂无生成任务。");
  for (const job of model.jobs.slice(0, 40)) {
    const row = node("article", "task-row"),
      body = node("div"),
      actions = node("div", "actions");
    row.dataset.key = jobId(job);
    row.dataset.signature = JSON.stringify([job, resending.has(jobId(job))]);
    body.append(
      node("span", `badge ${job.status}`, statusNames[job.status] || job.status),
      node("p", "", job.caption || job.request?.text || job.text || "生成任务"),
      node(
        "small",
        "",
        `${jobId(job)} · ${job.provider || job.request?.provider || "默认接口"} · ${date(job.created_at || job.at)}`,
      ),
    );
    if (job.error) body.append(node("pre", "", job.error));
    if (job.status === "queued" && job.phase === "local_queued")
      body.append(node("p", "muted", "本地预检通过，等待后台提交，尚无上游受理凭据。"));
    if (job.notification_state) {
      const labels = {
        sending: "正在发送失败通知",
        accepted: "失败通知发送调用已完成，终端送达未知",
        failed: "失败通知未发送",
        uncertain: "失败通知结果不确定",
      };
      body.append(
        node(
          "p",
          ["failed", "uncertain"].includes(job.notification_state) ? "danger-text" : "muted",
          `${labels[job.notification_state] || job.notification_state}${job.notification_error ? `：${job.notification_error}` : ""}`,
        ),
      );
    }
    if (finished(job) || job.asset || jobImage(job))
      actions.append(
        button("查看画面", async () => {
          selection.previewJob = jobId(job);
          renderPreview(job);
        }),
      );
    if (
      ["failed", "cancelled"].includes(job.status) &&
      !job.cancel_requested &&
      !job.recovery?.submitted &&
      !job.recovery?.prompt_id
    )
      actions.append(
        button("重试", async () => {
          const result = await api("jobs/retry", "POST", { id: jobId(job) });
          selection.previewJob = result.job_id;
          notice("已提交重试任务");
          await refreshJobs();
        }),
      );
    if (
      job.recovery?.kind === "comfyui" &&
      job.recovery.prompt_id &&
      !job.asset &&
      !["queued", "deciding", "generating", "sending"].includes(job.status)
    )
      actions.append(
        button("检查原任务结果", async () => {
          const result = await api("jobs/recover", "POST", { id: jobId(job) });
          notice(
            result.note || (result.image_saved ? "原图已取回并保存，没有自动发送。" : "原任务尚无可取回的图片。"),
            result.ok === false,
          );
          await refreshJobs();
        }),
      );
    if (job.recovery?.phase)
      body.append(
        node(
          "p",
          "muted",
          `ComfyUI 原任务：${{ submitting: "已尝试提交，受理未确认", accepted: "已受理", queued: "排队中", running: "执行中", fetching: "正在读取原图", completed: "已完成", missing: "暂无记录", recovered: "原图已取回" }[job.recovery.phase] || job.recovery.phase}；检查原结果不会重新提交工作流。`,
        ),
      );
    if (job.recovery?.submitted && !job.recovery.prompt_id && !job.asset)
      body.append(
        node(
          "p",
          "muted",
          "没有可靠任务编号，暂时无法查询。请先检查 ComfyUI 队列或历史，确认后如需重画，再提交新的绘图请求。",
        ),
      );
    deliveryActions(actions, body, job);
    if (["queued", "deciding", "generating", "succeeded"].includes(job.status) && !job.cancel_requested)
      actions.append(
        button("取消拍摄", async () => {
          await api("jobs/cancel", "POST", { id: jobId(job) });
          notice("已停止等待与发送；上游已受理的任务可能仍计费。");
          await refreshJobs();
        }),
      );
    const request = requestDetail(job);
    if (request) body.append(request);
    body.append(actionDetail(job));
    row.append(body, actions);
    rows.push(row);
  }
  if (rows.length) syncRows(container, rows);
  const current =
    model.jobs.find((j) => jobId(j) === selection.previewJob) || model.jobs.find(finished) || model.jobs[0];
  if (current) renderPreview(current);
}
function renderPreview(job) {
  setText("preview-status", statusNames[job.status] || job.status);
  $("preview-status").className = `badge ${job.status}`;
  setText("preview-caption", job.caption || job.request?.text || job.text || "");
  const image = fullImages.get(jobId(job)) || jobImage(job),
    stage = $("studio-preview");
  const signature = JSON.stringify([
    jobId(job),
    job.status,
    job.thumbnail,
    Boolean(fullImages.get(jobId(job))),
    image?.slice(-48),
    job.error,
  ]);
  if (stage.dataset.signature !== signature) {
    stage.querySelectorAll("img[data-thumbnail]").forEach((img) => previewObserver.unobserve(img));
    stage.dataset.signature = signature;
    if (image || job.thumbnail) {
      const img = node("img");
      img.alt = job.caption || "生成结果";
      if (image) img.src = image;
      else lazyPreview(img, job.thumbnail);
      stage.replaceChildren(img);
      if (job.thumbnail && !image) previewObserver.observe(img);
    } else {
      const generated = Boolean(job.asset),
        el = node("div", "empty");
      el.append(
        node("span", "", !generated && failed(job) ? "×" : "✧"),
        node(
          "p",
          "",
          generated
            ? "原图已保存，正在读取预览…"
            : failed(job)
              ? job.error || "生成失败，可在任务列表重试"
              : finished(job)
                ? "任务已完成，刷新历史查看画面"
                : "任务正在处理，完成后自动显示",
        ),
      );
      stage.replaceChildren(el);
    }
  }
  if (
    (finished(job) || job.asset) &&
    selection.previewJob === jobId(job) &&
    !fullImages.has(jobId(job)) &&
    !imageRequests.has(jobId(job))
  ) {
    const id = jobId(job);
    imageRequests.add(id);
    api(`jobs/${encodeURIComponent(id)}`)
      .then((result) => {
        if (safeImage(result.image)) {
          fullImages.set(id, result.image);
          if (fullImages.size > 3) fullImages.delete(fullImages.keys().next().value);
          if (selection.previewJob === id) renderPreview(result);
        }
      })
      .catch((error) => notice(`原图读取失败：${error.message}`, true))
      .finally(() => imageRequests.delete(id));
  }
}
function renderHistory() {
  const filter = value("history-filter"),
    container = $("history-list"),
    rows = [];
  $("load-more-history").hidden = !historyHasMore;
  const list = model.history.filter(
    (h) => filter === "all" || (filter === "success" ? h.ok === true || finished(h) : h.ok === false || failed(h)),
  );
  if (!list.length) return empty(container, "这个筛选条件下暂无记录。");
  for (const h of list) {
    const el = node("article", "history-item"),
      media = node("div", "history-image"),
      content = node("div", "history-content"),
      ok = h.ok === true || finished(h);
    el.dataset.key = String(h.history_id || h.job_id || h.id || `${h.at}:${rows.length}`);
    el.dataset.signature = JSON.stringify([h, model.jobs.find((j) => jobId(j) === h.job_id), resending.has(h.job_id)]);
    if (safeImage(h.image) || h.thumbnail) {
      const img = node("img");
      if (safeImage(h.image)) img.src = h.image;
      else lazyPreview(img, h.thumbnail);
      img.alt = h.caption || "生成结果";
      img.loading = "lazy";
      media.append(img);
    } else media.append(node("span", "", ok ? "图片不可用" : "生成未完成"));
    content.append(
      node("span", `badge ${ok ? "success" : "failed"}`, ok ? "生成成功" : "生成失败"),
      node("h4", "", h.caption || h.raw || h.request?.text || "生成请求"),
      node("small", "", `${h.provider || "默认接口"} / ${h.model || "默认模型"} · ${date(h.at || h.created_at)}`),
    );
    if (h.error) content.append(node("p", "danger-text", h.error));
    const request = requestDetail(h);
    if (request) content.append(request);
    const detail = node("details");
    detail.append(
      node("summary", "", request ? "查看状态修改与任务信息" : "查看历史提示词与任务信息"),
      node(
        "pre",
        "",
        JSON.stringify(
          {
            ...(request
              ? {}
              : {
                  prompt: h.prompt || "",
                  negative_prompt: h.negative_prompt || h.negative || "",
                  note: "早期记录未保存最终请求摘要，以下提示词不代表适配器实际提交内容。",
                }),
            mode: h.mode,
            state_patch: h.state_patch,
            job_id: h.job_id,
          },
          null,
          2,
        ),
      ),
    );
    content.append(detail, actionDetail(h));
    const activeRecord = model.jobs.find((j) => jobId(j) === h.job_id) || h,
      recovery = activeRecord.recovery || {};
    const actions = node("div", "actions");
    if (
      !ok &&
      h.job_id &&
      ["failed", "cancelled"].includes(activeRecord.status) &&
      !activeRecord.cancel_requested &&
      !recovery.submitted &&
      !recovery.prompt_id
    )
      actions.append(
        button("重试任务", async () => {
          const result = await api("jobs/retry", "POST", { id: h.job_id });
          selection.previewJob = result.job_id;
          setPage("studio");
          await refreshJobs();
        }),
      );
    deliveryActions(actions, content, { ...h, ...(model.jobs.find((j) => jobId(j) === h.job_id) || {}), id: h.job_id });
    if ((safeImage(h.image) || h.thumbnail) && h.job_id)
      actions.append(
        button("保存原图", async () => {
          const job = await api(`jobs/${encodeURIComponent(h.job_id)}`);
          if (!safeImage(job.image)) throw new Error("原图不可用");
          const a = node("a");
          a.href = job.image;
          a.download = `persona-canvas-${h.job_id}.${job.image.startsWith("data:image/jpeg") ? "jpg" : job.image.startsWith("data:image/webp") ? "webp" : "png"}`;
          document.body.append(a);
          a.click();
          a.remove();
        }),
      );
    content.append(actions);
    el.append(media, content);
    rows.push(el);
  }
  syncRows(container, rows);
}
async function reload() {
  if (loading) return;
  loading = true;
  try {
    const [state, personas, providers, targets, jobs, sessions, historyResult, diagnostics] = await Promise.all([
      api("state"),
      api("personas"),
      api("providers"),
      api("targets"),
      api("jobs/query", "POST"),
      api("sessions"),
      api("history/query", "POST", { limit: 20 }),
      api("diagnostics"),
    ]);
    model.diagnostics = diagnostics;
    model.state = state;
    model.personas = personas.items || [];
    model.providers = providers.items || [];
    model.targets = targets.items || [];
    model.jobs = sortJobs(jobs.items);
    model.sessions = sessions.items || [];
    model.history = (historyResult.items || [])
      .slice()
      .sort((a, b) => (b.at || b.created_at || 0) - (a.at || a.created_at || 0));
    historyExpanded = false;
    historyCursor = historyResult.next_cursor ?? null;
    historyHasMore = Boolean(historyResult.has_more);
    renderSelectors();
    if (!dirty.has("persona-form"))
      fillPersona(
        model.personas.find((p) => p.id === selection.persona?.id) ||
          model.personas.find((p) => p.id === state.settings?.current_persona) ||
          model.personas[0] || { id: `persona-${Date.now()}`, state: {} },
      );
    if (!dirty.has("provider-form"))
      fillProvider(
        model.providers.find((p) => p.name === selection.provider?.name) ||
          model.providers.find((p) => p.name === state.settings?.default_provider) ||
          model.providers[0] || { name: "default", kind: "openai" },
      );
    if (!dirty.has("target-form"))
      fillTarget(model.targets.find((t) => t.umo === selection.target?.umo) || model.targets[0] || {});
    if (!dirty.has("active-form")) fillActive();
    if (!dirty.has("reply-images-form")) fillReplyImages();
    if (!dirty.has("settings-form")) fillSettings();
    if (!dirty.has("llm-form")) fillLlm();
    fillGenerationDefaults();
    renderPersonas();
    renderProviders();
    renderTargets();
    renderOverview();
    renderJobs();
    renderHistory();
    renderDiagnostics();
    connection(true, bridge ? "AstrBot 已连接" : "兼容控制台已连接");
  } finally {
    loading = false;
  }
}
const sortJobs = (items) =>
  (items || []).slice().sort((a, b) => (b.created_at || b.at || 0) - (a.created_at || a.at || 0));
// Background polling reads only the job list. History, sessions and
// diagnostics change when a job does, so those are fetched only then.
async function pollJobs() {
  const items = sortJobs((await api("jobs/query", "POST")).items);
  const progress = (list) => JSON.stringify(list.map((job) => [jobId(job), job.status, job.asset || ""]));
  if (progress(items) !== progress(model.jobs)) return refreshJobs();
  if (JSON.stringify(items) !== JSON.stringify(model.jobs)) {
    model.jobs = items;
    renderOverview();
    renderJobs();
  }
}
async function refreshJobs() {
  const [jobs, historyResult, sessions, diagnostics] = await Promise.all([
    api("jobs/query", "POST"),
    api("history/query", "POST", { limit: 20 }),
    api("sessions"),
    api("diagnostics"),
  ]);
  model.diagnostics = diagnostics;
  model.jobs = sortJobs(jobs.items);
  model.sessions = sessions.items || [];
  const first = historyResult.items || [],
    lastId = first.at(-1)?.history_id;
  model.history = [
    ...first,
    ...(historyExpanded && lastId ? model.history.filter((item) => item.history_id < lastId) : []),
  ];
  if (!historyExpanded || !lastId) {
    historyCursor = historyResult.next_cursor ?? null;
    historyHasMore = Boolean(historyResult.has_more);
  }
  renderOverview();
  renderJobs();
  renderHistory();
  renderDiagnostics();
}
function bindForm(id, handler) {
  $(id).addEventListener("submit", (event) => {
    event.preventDefault();
    const el = $(id).querySelector('[type="submit"]');
    run(el, handler);
  });
  $(id).addEventListener("input", () => markDirty(id));
  $(id).addEventListener("change", () => markDirty(id));
}
function bind(id, action) {
  $(id).addEventListener("click", () => run($(id), action));
}
function testResult(id, result) {
  const container = $(id);
  container.replaceChildren(
    node(
      "p",
      result.ok === false ? "danger-text" : "",
      result.message ||
        result.error ||
        `${result.ok === false ? "失败" : "成功"}${result.elapsed_ms != null ? ` · ${result.elapsed_ms} ms` : ""}${result.model ? ` · ${result.model}` : ""}${result.text ? ` · ${result.text}` : ""}`,
    ),
  );
  if (safeImage(result.image)) {
    const img = node("img");
    img.src = result.image;
    img.alt = "接口测试图片";
    container.append(img);
  }
  const request = requestDetail(result);
  if (request) container.append(request);
  if (!request && result.effective_timeout_sec != null)
    container.append(node("p", "muted", `有效生成超时：${result.effective_timeout_sec} 秒。`));
  if (result.trace?.length) container.append(actionDetail(result));
}
async function savedProvider() {
  const name = value("v-name");
  if (!model.providers.some((p) => p.name === name)) throw new Error("请先保存这个绘画接口");
  if (dirty.has("provider-form")) throw new Error("接口有未保存修改，请先保存后测试");
  return name;
}
// Models are listed before one can be chosen, and saving needs a model: these
// requests send the form as it is now, and nothing is saved.
async function probeProvider(route, extra = {}) {
  const config = readProvider(),
    provider = selection.provider;
  if (!config.endpoint) throw new Error("请先填写接口地址");
  const result = await api(route, "POST", { name: config.name, config, ...extra });
  if (selection.provider !== provider) throw new Error("读取期间切换了接口，请重新操作");
  return result;
}

document.querySelectorAll("[data-page]").forEach((el) => el.addEventListener("click", () => setPage(el.dataset.page)));
document.querySelectorAll("[data-goto]").forEach((el) => el.addEventListener("click", () => setPage(el.dataset.goto)));
window.addEventListener("hashchange", () => setPage(location.hash.slice(1), false));
setupTabs();
setPage(location.hash.slice(1) || "overview", false);
bind("refresh", async () => {
  await reload();
  notice(dirty.size ? "数据已刷新；未保存的表单内容已保留。" : "数据已刷新");
});
bind("new-persona", async () => {
  if (await canReplace("persona-form"))
    fillPersona({ id: `persona-${Date.now()}`, name: "新的角色", state: {}, outfit_pool: [] });
});
bind("restore-persona", async () =>
  fillPersona(model.personas.find((p) => p.id === selection.persona?.id) || selection.persona || { state: {} }),
);
bind("reset-state", async () => {
  for (const key of ["outfit", "pose", "expression", "scene"]) set(`p-${key}`, "");
  markDirty("persona-form");
  renderPrompt();
});
bind("clear-reference", async () => {
  selection.references = [];
  selection.reference = "";
  selection.referencePreview = "";
  setCheck("p-reference-enabled", false);
  markDirty("persona-form");
  renderReference();
});
$("persona-form").addEventListener("input", renderPrompt);
bindForm("persona-form", async () => {
  const saved = await api("personas", "POST", readPersona());
  selection.persona = saved;
  markDirty("persona-form", false);
  await reload();
  notice("角色已保存");
});
bind("delete-persona", async () => {
  if (
    await confirmAction("删除这个角色？", "这会移除视觉档案，历史图片保留。正在使用这个角色的会话会回退到默认角色。")
  ) {
    await api("personas/delete", "POST", { id: selection.persona.id });
    selection.persona = null;
    markDirty("persona-form", false);
    await reload();
    notice("角色已删除");
  }
});
$("p-reference-file").addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  if (!files.length) return;
  const personaId = selection.persona?.id;
  try {
    if (selection.references.length + files.length > 8) throw new Error("参考图库最多 8 张，请先移除多余图片");
    for (const file of files) {
      if (!/^image\/(png|jpeg|webp)$/.test(file.type)) throw new Error("请选择 PNG、JPEG 或 WebP 图片");
      if (file.size > 16 * 1024 * 1024) throw new Error("每张参考图不能超过 16 MB");
    }
    notice("正在上传参考图…");
    for (const file of files) {
      const preview = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
      const result = bridge?.upload
        ? unwrap(await bridge.upload("page/reference/upload", file))
        : await api("reference/upload", "POST", { data: preview.split(",")[1], name: file.name });
      if (selection.persona?.id !== personaId) throw new Error("上传期间切换了角色，请在所需角色下重新上传");
      const name = result.asset || result.reference_asset;
      if (!name) throw new Error("上传成功但没有返回图片资产标识");
      referenceImages.set(name, preview);
      if (!selection.references.includes(name)) selection.references.push(name);
      setCheck("p-reference-enabled", true);
      renderReference();
      markDirty("persona-form");
    }
    notice("参考图已上传，请保存角色使其生效。");
  } catch (error) {
    notice(error.message || "上传失败", true);
  } finally {
    event.target.value = "";
  }
});
bind("new-provider", async () => {
  if (await canReplace("provider-form")) fillProvider({ name: "", kind: "openai", extra_body: {} });
});
$("v-workflow-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const provider = selection.provider;
  try {
    if (file.size > 2 * 1024 * 1024) throw new Error("工作流 JSON 不能超过 2 MB");
    const text = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("工作流文件读取失败"));
      reader.readAsText(file, "utf-8");
    });
    const workflow = parseWorkflow(text.replace(/^\uFEFF/, ""));
    if (selection.provider !== provider) throw new Error("读取期间切换了接口，请在所需接口重新导入");
    set("v-workflow", JSON.stringify(workflow, null, 2));
    setText(
      "v-workflow-import-status",
      `已读取 ${file.name}，共 ${Object.keys(workflow).length} 个节点。请填写字段映射并保存接口。`,
    );
    markDirty("provider-form");
  } catch (error) {
    setText("v-workflow-import-status", error.message || "导入失败");
    notice(error.message || "导入失败", true);
  } finally {
    event.target.value = "";
  }
});
bind("restore-provider", async () =>
  fillProvider(
    model.providers.find((p) => p.name === selection.provider?.name) || selection.provider || { kind: "openai" },
  ),
);
bind("reset-provider-options", async () => {
  set("v-options", "");
  markDirty("provider-form");
  notice("已选择恢复默认参数映射，请保存接口使其生效。");
});
bindForm("provider-form", async () => {
  const saved = await api("providers", "POST", readProvider());
  selection.provider = saved;
  set("v-key", "");
  markDirty("provider-form", false);
  await reload();
  notice("绘画接口已保存");
});
bind("delete-provider", async () => {
  if (await confirmAction("删除绘画接口？", "已保存密钥也会移除。请确保保留至少一个可用接口。")) {
    await api("providers/delete", "POST", { name: selection.provider.name });
    selection.provider = null;
    markDirty("provider-form", false);
    await reload();
    notice("绘画接口已删除");
  }
});
bind("list-image-models", async () => {
  const result = await probeProvider("image/models");
  const models = result.models || result.items || [];
  $("image-model-options").replaceChildren(
    ...models.map((m) => {
      const el = node("option");
      el.value = typeof m === "string" ? m : m.id || m.name;
      return el;
    }),
  );
  const summary =
    result.automatic === false
      ? ""
      : models.length
        ? `已读取 ${models.length} 个模型，可在“模型”输入框中选择，选好后保存接口。`
        : "接口没有返回模型，请手动填写模型名。";
  testResult("provider-test-result", {
    ok: true,
    message: [summary, result.note || result.message].filter(Boolean).join("") || "这些是建议项，以测试结果为准。",
  });
  if (models.length && !value("v-model")) {
    notice(summary || "请在“模型”输入框中选择模型");
    $("v-model").focus();
  }
});
bind("test-image-connection", async () => {
  const result = await probeProvider("image/test", { generate_image: false });
  testResult("provider-test-result", result);
});
bind("test-image-generation", async () => {
  const name = await savedProvider();
  setText("provider-test-result", "正在生成测试图，接口可能需要一段时间…");
  try {
    const result = await api("image/test", "POST", { name, generate_image: true });
    testResult("provider-test-result", result);
  } catch (error) {
    testResult("provider-test-result", { ok: false, error: error.message || "测试图请求失败" });
    throw error;
  }
});
bind("refresh-llm", async () => {
  await loadLlm();
  notice("已读取 AstrBot 聊天 Provider 和人格");
});
$("l-provider").addEventListener("change", renderLlmModels);
bindForm("llm-form", async () => {
  await api("settings", "POST", {
    llm: {
      provider_id: value("l-provider"),
      model: value("l-model"),
      fallback_to_current: check("l-fallback"),
      timeout_sec: num("l-timeout"),
    },
  });
  markDirty("llm-form", false);
  await reload();
  notice("动作判断模型设置已保存");
});
bind("restore-llm", async () => fillLlm());
bind("test-llm", async () => {
  setText("llm-test-result", "正在测试…");
  testResult(
    "llm-test-result",
    await api("llm/test", "POST", { provider_id: value("l-provider"), model: value("l-model") }),
  );
});
bindForm("generate-form", async () => {
  const result = await api("generate", "POST", {
    text: value("g-prompt"),
    mode: value("g-mode"),
    persona_id: value("g-persona"),
    provider: value("g-provider"),
    umo: value("g-umo"),
    reference_asset: value("g-reference"),
    ...readGenerationOptions(),
  });
  if (!result.job_id) {
    setText("generate-result", result.reply || "角色未安排生成动作，请查看预演或补充描述。");
    await refreshJobs();
    notice("角色判断已完成");
    return;
  }
  selection.previewJob = result.job_id;
  setText(
    "generate-result",
    `本地任务 ${result.job_id} 已创建，等待后台提交；上游尚未确认受理。完成后自动显示结果。${result.caption ? `\n${result.caption}` : ""}`,
  );
  await refreshJobs();
  notice("本地生成任务已创建");
});
bind("use-persona-reference", async () => {
  const p = model.personas.find((x) => x.id === value("g-persona"));
  if (!p?.reference_asset) throw new Error("所选角色没有保存参考图，请在“角色”页上传并保存");
  set("g-reference", "");
  markDirty("generate-form");
  notice(`已使用角色参考图库，共 ${p.reference_assets?.length || 1} 张；实际使用数量取决于接口。`);
});
bind("refresh-jobs", refreshJobs);
bindForm("simulate-form", async () => {
  setText("simulate-result", "正在读取角色判断…");
  const result = await api("simulate", "POST", {
    text: value("s-text"),
    umo: value("s-umo"),
    persona_id: value("s-persona"),
    execute: false,
  });
  setText("simulate-result", JSON.stringify(result, null, 2));
});
bindForm("active-form", async () => {
  await api("settings", "POST", {
    active: {
      enabled: check("a-enabled"),
      timezone: value("a-timezone"),
      default_start: value("a-start"),
      default_end: value("a-end"),
      check_interval_sec: num("a-interval"),
      min_gap_sec: num("a-gap"),
      min_idle_sec: num("a-idle"),
      silence_after: num("a-silence"),
      silence_hours: num("a-silence-hours"),
      jitter_percent: num("a-jitter"),
      max_concurrent_targets: num("a-concurrency"),
    },
    proactive_budget: {
      messages: num("b-messages"),
      photos: num("b-photos"),
      llm: num("b-llm"),
      timezone: value("b-timezone"),
    },
    good_morning: {
      enabled: check("m-enabled"),
      timezone: value("m-timezone"),
      start: value("m-start"),
      end: value("m-end"),
      max_attempts: num("m-attempts"),
      retry_interval_sec: num("m-retry-interval"),
      image_mode: value("m-image-mode"),
    },
  });
  markDirty("active-form", false);
  await reload();
  notice("主动消息策略已保存");
});
bindForm("reply-images-form", async () => {
  await api("settings", "POST", {
    reply_images: {
      enabled: check("r-enabled"),
      default_probability: num("r-probability"),
      min_interval_sec: num("r-interval"),
      max_wait_sec: num("r-max-wait"),
      provider: value("r-provider"),
    },
  });
  markDirty("reply-images-form", false);
  await reload();
  notice("对话配图设置已保存");
});
bind("restore-reply-images", async () => fillReplyImages());
$("target-scope-filter").addEventListener("change", renderTargets);
bind("restore-active", async () => fillActive());
bind("restore-target", async () =>
  fillTarget(model.targets.find((t) => t.umo === selection.target?.umo) || selection.target || {}),
);
bindForm("target-form", async () => {
  const umo = value("t-umo"),
    patch = readTarget();
  await api("targets", "POST", { action: "save", umo, patch, ...patch });
  selection.target = { umo };
  markDirty("target-form", false);
  await reload();
  notice("会话目标已保存");
});
bind("test-target", async () => {
  const umo = value("t-umo");
  if (!model.targets.some((t) => t.umo === umo)) throw new Error("请先保存目标会话");
  if (await confirmAction("发送测试消息？", `这会向会话 ${umo} 立即发送一条测试消息。`)) {
    await api("targets", "POST", { action: "test", umo });
    setText("target-test-result", "测试消息已发送，请在目标会话中查看。");
  }
});
bind("delete-target", async () => {
  if (
    await confirmAction(
      "移除这个目标？",
      "移除后停用这个聊天的主动消息与回复配图；再次收到该聊天消息时会重新发现，默认停用。",
    )
  ) {
    await api("targets", "POST", { action: "remove", umo: value("t-umo") });
    selection.target = null;
    markDirty("target-form", false);
    await reload();
    notice("聊天目标已移除");
  }
});
bind("refresh-diagnostics", async () => {
  model.diagnostics = await api("diagnostics");
  renderDiagnostics();
});
$("diagnostic-filter").addEventListener("input", renderDiagnostics);
bind("reload-history", async () => {
  historyExpanded = false;
  await refreshJobs();
});
$("history-filter").addEventListener("change", renderHistory);
bind("load-more-history", async () => {
  if (!historyHasMore || historyCursor == null) return;
  const result = await api("history/query", "POST", { cursor: historyCursor, limit: 20 }),
    known = new Set(model.history.map((item) => item.history_id));
  model.history.push(...(result.items || []).filter((item) => !known.has(item.history_id)));
  historyExpanded = true;
  historyCursor = result.next_cursor ?? null;
  historyHasMore = Boolean(result.has_more);
  renderHistory();
});
bind("refresh-target-diagnostics", async () => {
  const umo = value("t-umo");
  if (!umo || targetScope(selection.target) === "group") return;
  await inspectTarget(umo);
  notice("已刷新已保存配置的只读检查；未保存的表单内容保持不变。");
});
bindForm("settings-form", async () => {
  await api("settings", "POST", {
    integration: { enabled: check("c-enabled"), mode: value("c-mode"), strict_trigger: true },
    dialogue: {
      timeout_sec: num("c-timeout"),
      context_turns: num("c-context"),
      confirmation_ttl_sec: num("c-confirmation"),
    },
    state_lifetimes: Object.fromEntries(
      ["outfit", "pose", "expression", "scene"].map((key) => [key + "_sec", num(`s-${key}-life`)]),
    ),
    moderation: {
      enabled: check("q-enabled"),
      daily_limit: num("q-daily"),
      min_interval_sec: num("q-interval"),
      max_concurrency: num("q-concurrency"),
      timezone: value("q-timezone"),
    },
    generation: {
      resolution: value("d-resolution"),
      steps: num("d-steps"),
      scale: num("d-scale"),
      sampler: value("d-sampler"),
      seed: num("d-seed"),
      max_history: num("d-history"),
      max_concurrency: num("d-concurrency"),
      timeout_sec: num("d-timeout"),
      send_format: value("d-send-format"),
    },
  });
  markDirty("settings-form", false);
  await reload();
  notice("运行设置已保存");
});
bind("restore-settings", async () => fillSettings());
bind("export-data", async () => {
  const data = await api("export"),
    blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    url = URL.createObjectURL(blob),
    a = node("a");
  a.href = url;
  a.download = `persona-canvas-backup-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  notice("安全备份已导出，密钥不包含在其中。");
});
bind("theme-toggle", async () => {
  // Without an explicit choice the page follows the system theme.
  const html = document.documentElement,
    dark = html.dataset.theme ? html.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  html.dataset.theme = dark ? "light" : "dark";
});
$("g-provider").addEventListener("change", renderGenerationCapabilities);
$("g-override").addEventListener("change", () => {
  if (check("g-override")) $("g-advanced").open = true;
  renderGenerationCapabilities();
});
$("v-kind").addEventListener("change", changeProviderKind);
bind("default-provider-auth", async () => defaultProviderAuth());
$("v-negative-mode").addEventListener("change", () => renderProviderFields());
$("v-timeout").addEventListener("input", renderProviderTimeout);
$("v-workflow-fields").addEventListener("input", () => {
  if (value("v-kind") === "comfyui") renderProviderFields();
});
$("token-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run($("token-form").querySelector('[type="submit"]'), async () => {
    token = value("access-token");
    try {
      await reload();
      $("token-dialog").close();
      set("access-token", "");
      setText("token-error", "");
      notice("");
      try {
        await loadLlm();
      } catch (error) {
        notice(`主体已连接，模型列表读取失败：${error.message}`, true);
      }
    } catch (error) {
      token = "";
      setText("token-error", error.message);
      throw error;
    }
  });
});
$("token-dialog").addEventListener("cancel", (event) => event.preventDefault());
bind("change-token", async () => {
  token = "";
  connection(false, "等待连接");
  $("token-dialog").showModal();
});
window.addEventListener("beforeunload", (event) => {
  if (Array.from(dirty).some((id) => !["generate-form", "simulate-form"].includes(id))) {
    event.preventDefault();
    event.returnValue = "";
  }
});

async function boot() {
  bridge = window.AstrBotPluginView || window.AstrBotPluginPage || null;
  if (!bridge) {
    $("change-token").hidden = false;
    $("token-dialog").showModal();
    return;
  }
  try {
    const context = await bridge.ready();
    if (context?.isDark != null) document.documentElement.dataset.theme = context.isDark ? "dark" : "light";
    bridge.onContext?.((context) => {
      if (context?.isDark != null) document.documentElement.dataset.theme = context.isDark ? "dark" : "light";
    });
    await reload();
    try {
      await loadLlm();
    } catch (error) {
      notice(`主体已连接，AstrBot 模型列表读取失败：${error.message}`, true);
    }
  } catch (error) {
    connection(false, "连接失败");
    notice(`控制台连接失败：${error.message}。可点击刷新重试。`, true);
  }
}
await boot();
setInterval(async () => {
  if (!connected || polling || loading || document.hidden || !model.jobs.some(activeJob)) return;
  polling = true;
  try {
    await pollJobs();
  } catch (error) {
    notice(`任务状态刷新失败：${error.message}`, true);
  } finally {
    polling = false;
  }
}, 4000);
