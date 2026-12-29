// Settings modal, canonical download state machine, ETag-aware adaptive polling, HF search, and model switcher.

import {
  $,
  state,
  escapeHtml,
  toast,
  apiFetch,
  copyTextWithFallback,
  createFocusTrap,
} from "./core.js";

const ACTIVE_DL_STATES = new Set(["queued", "downloading", "pausing", "verifying", "deleting", "starting"]);
const PAUSE_ICON_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>`;
const PLAY_ICON_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><polygon points="6,4 20,12 6,20"/></svg>`;

let settingsFocusTrap = null;
let dlPollTimer = null;
let dlLastSizeGb = 0;
let lastDlStatus = "idle";
let isDlCurrentlyActive = false;
let pendingInlineDeleteId = null;
let hfSearchAbort = null;
let lastModelsData = null;
let tunnelPollTimer = null;

let callbacks = {
  fetchStatus: () => {},
  onSettingsLoaded: () => {},
  onModelsCountChange: () => {},
};

export function configureModelsCallbacks(cbs) {
  callbacks = { ...callbacks, ...cbs };
}

function getFocusTrap() {
  if (!settingsFocusTrap) {
    settingsFocusTrap = createFocusTrap($("settingsModal"));
  }
  return settingsFocusTrap;
}

function selectModalTab(tabName) {
  document.querySelectorAll(".modal-tab").forEach((t) => {
    const isAct = t.getAttribute("data-tab") === tabName;
    t.classList.toggle("active", isAct);
    t.setAttribute("aria-selected", String(isAct));
  });
  document.querySelectorAll(".tab-pane").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

export function openSettingsModal(triggerEl = null, initialTab = null) {
  const modal = $("settingsModal");
  if (!modal) return;
  if (initialTab) selectModalTab(initialTab);
  modal.classList.add("open");
  getFocusTrap().activate(triggerEl);
  loadSettings();
  loadModels({ forceRender: true });
  loadApiHub();
}

export function closeSettingsModal() {
  const modal = $("settingsModal");
  if (!modal || !modal.classList.contains("open")) return;
  modal.classList.remove("open");
  if (tunnelPollTimer) {
    clearTimeout(tunnelPollTimer);
    tunnelPollTimer = null;
  }
  getFocusTrap().deactivate();
}

export function openModelsTab(opts = {}) {
  const { scrollToDownload = false, scrollToRecommended = false, runSearch = false, triggerEl = null } = opts;
  openSettingsModal(triggerEl, "models");
  if (scrollToDownload) {
    requestAnimationFrame(() => {
      const card = $("dlBarWrap");
      if (card && card.classList.contains("active")) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  } else if (scrollToRecommended) {
    requestAnimationFrame(() => {
      const rec = $("recommendedPresetsCard");
      if (rec) rec.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
  if (runSearch) searchHFModels();
}

export function closeModelSwitcherMenu() {
  const menu = $("modelSwitcherMenu");
  const btn = $("modelBadgeBtn");
  if (menu) menu.classList.remove("open");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function syncManualCapsDisabled() {
  const autoOpt = $("setAutoOpt");
  if (!autoOpt) return;
  const autoOn = autoOpt.checked;
  const hotCap = $("setHotCap");
  const warmCap = $("setWarmCap");
  if (hotCap) hotCap.disabled = autoOn;
  if (warmCap) warmCap.disabled = autoOn;
}

export async function loadSettings() {
  try {
    const res = await fetch("/api/settings", { cache: "no-store" });
    if (!res.ok) return;
    const s = await res.json();
    state.uiPrefs.showPlanner = !!s.show_planner;
    state.uiPrefs.showTelemetry = !!s.show_telemetry;
    $("optShowPlanner").checked = state.uiPrefs.showPlanner;
    $("optShowTelemetry").checked = state.uiPrefs.showTelemetry;
    $("setTopP").value = s.top_p;
    $("setTopK").value = s.top_k;
    $("setRepPen").value = s.repetition_penalty;
    $("setSystemPrompt").value = s.system_prompt || "You are a helpful AI assistant.";
    $("setAutoOpt").checked = !!s.auto_optimize;
    $("setLookahead").checked = !!s.lookahead;
    $("setHotCap").value = s.max_hot_cap ?? "";
    $("setWarmCap").value = s.max_warm_cap ?? "";
    state.currentPreset = s.opt_preset || "balanced";
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-preset") === state.currentPreset);
    });
    syncManualCapsDisabled();
    if (s.recommended) {
      $("optRecommendInfo").textContent =
        `Live hardware recommendation: ${s.recommended.hot_budget} Hot VRAM + ${s.recommended.warm_budget} Warm RAM ` +
        `(Free VRAM ${s.recommended.free_vram_gb} GB, Free RAM ${s.recommended.free_ram_gb} GB)`;
    }
    callbacks.onSettingsLoaded(s);
  } catch {
    // Ignore transient settings load failure
  }
}

function friendlyFitLabel(fit) {
  if (fit === "Fits Smoothly") return { label: "Best for your PC", cls: "fit-smooth" };
  if (fit === "3-Tier Streaming") return { label: "Runs (slower · uses SSD)", cls: "fit-stream" };
  if (fit === "Too Heavy") return { label: "Too big for your PC", cls: "fit-heavy" };
  return { label: fit || "Unknown", cls: "fit-stream" };
}

function scheduleModelsPoll(delayMs) {
  if (dlPollTimer) {
    clearTimeout(dlPollTimer);
    dlPollTimer = null;
  }
  if (document.hidden) return;
  dlPollTimer = setTimeout(() => loadModels(), delayMs);
}

export function handleModelsVisibilityChange() {
  if (document.hidden) {
    if (dlPollTimer) {
      clearTimeout(dlPollTimer);
      dlPollTimer = null;
    }
  } else {
    loadModels();
  }
}

function renderModelsUI(data) {
  lastModelsData = data;
  const dl = data.download || {};
  const rawStatus = dl.status || (dl.active ? "downloading" : "idle");
  const isDlActive = !!(dl.active || ACTIVE_DL_STATES.has(rawStatus));
  const isDlPaused = rawStatus === "paused" || rawStatus === "error";
  const isDlReady = rawStatus === "ready" && !!dl.filename;
  const showDlCard = isDlActive || isDlPaused || isDlReady;
  isDlCurrentlyActive = isDlActive;

  if (rawStatus === "ready" && ACTIVE_DL_STATES.has(lastDlStatus)) {
    toast(`Model ready to load: ${dl.filename || ""}`.trim(), { durationMs: 6000 });
  }
  lastDlStatus = rawStatus;

  const installedCount = (data.installed || []).length;
  state.installedModelsCount = installedCount;
  state.visionModels = Array.isArray(data.vision_models) ? data.vision_models : [];
  callbacks.onModelsCountChange(installedCount);
  if (typeof callbacks.onVisionModelsChange === "function") {
    callbacks.onVisionModelsChange(state.visionModels);
  }

  const diskBanner = $("diskFreeBanner");
  if (diskBanner && typeof data.free_disk_gb === "number") {
    const low = data.free_disk_gb < 15;
    diskBanner.classList.toggle("low", low);
    diskBanner.textContent = low
      ? `Low disk: ${data.free_disk_gb.toFixed(1)} GB free`
      : `Free disk: ${data.free_disk_gb.toFixed(1)} GB`;
  }

  const dlWrap = $("dlBarWrap");
  const dlNote = $("dlCardNote");
  const dlTitle = $("dlTitle");
  const dlMeta = $("dlMeta");
  const dlCancelBtn = $("dlCancelBtn");
  const dlResumeBtn = $("dlResumeBtn");
  const dlDeleteBtn = $("dlDeleteBtn");
  const dlDeleteConfirm = $("dlDeleteConfirm");
  const miniDlPill = $("miniDlPill");
  const miniDlText = $("miniDlText");

  dlWrap.classList.remove("active", "paused", "error", "downloading", "ready");
  if (showDlCard) {
    dlWrap.classList.add("active");
    if (rawStatus === "error") dlWrap.classList.add("error");
    else if (rawStatus === "paused") dlWrap.classList.add("paused");
    else if (rawStatus === "ready") dlWrap.classList.add("ready");
    else dlWrap.classList.add("downloading");

    const dlGb = ((dl.downloaded_bytes || 0) / (1024 ** 3)).toFixed(2);
    const totGb = ((dl.total_bytes || 0) / (1024 ** 3)).toFixed(2);
    dlLastSizeGb = Number(dlGb);
    const hasTotal = (dl.total_bytes || 0) > 0;
    const sizeTxt = hasTotal ? `${dlGb} / ${totGb} GB` : `${dlGb} GB`;

    const canPause = rawStatus === "downloading" || rawStatus === "queued" || rawStatus === "starting";
    const isBusyTransition = rawStatus === "pausing" || rawStatus === "verifying" || rawStatus === "deleting";

    dlCancelBtn.style.display = (canPause || rawStatus === "pausing") ? "inline-flex" : "none";
    dlCancelBtn.disabled = rawStatus === "pausing";
    dlCancelBtn.innerHTML = rawStatus === "pausing" ? "Pausing…" : `${PAUSE_ICON_SVG} Pause`;

    dlResumeBtn.style.display = (isDlPaused && dl.url) ? "inline-flex" : "none";
    dlResumeBtn.disabled = false;

    dlDeleteBtn.style.display = (isDlPaused && dl.filename) ? "inline-flex" : "none";
    dlDeleteBtn.disabled = isBusyTransition;
    dlDeleteBtn.setAttribute("data-dl-filename", dl.filename || "");

    if (rawStatus === "queued" || rawStatus === "starting") {
      dlTitle.textContent = `Queued… ${dl.filename || ""}`.trim();
      dlMeta.textContent = hasTotal ? `${dl.pct || 0}% • ${sizeTxt} • Waiting to start…` : "Preparing download…";
      dlNote.style.display = "none";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "pausing") {
      dlTitle.textContent = `Pausing safely…`;
      dlMeta.textContent = `${dl.filename || ""} • ${hasTotal ? `${dl.pct || 0}% • ${sizeTxt}` : sizeTxt}`;
      dlNote.style.display = "block";
      dlNote.textContent = "Finishing the current chunk so your partial file stays intact.";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "verifying") {
      dlTitle.textContent = `Verifying GGUF file…`;
      dlMeta.textContent = `${dl.filename || ""} • ${sizeTxt}`;
      dlNote.style.display = "block";
      dlNote.textContent = "Checking GGUF header before marking this model ready.";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "deleting") {
      dlTitle.textContent = `Removing partial file…`;
      dlMeta.textContent = `${dl.filename || ""}`;
      dlNote.style.display = "none";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "ready") {
      dlTitle.textContent = `Ready to load`;
      dlMeta.textContent = `${dl.filename || ""}${hasTotal ? ` • ${totGb} GB` : ""}`;
      dlNote.style.display = "block";
      dlNote.textContent = "Download verified. Click Load in Installed Models below to start using it.";
      dlDeleteConfirm.style.display = "none";
    } else if (rawStatus === "error") {
      dlTitle.textContent = `Download stopped: ${dl.filename || ""}`;
      dlMeta.textContent = `${dl.error || "Network error"} • ${sizeTxt}`;
      dlNote.style.display = "block";
      dlNote.textContent = dl.error_recoverable === false
        ? (dl.error_detail || "Please check the URL or free disk space before retrying.")
        : "Your progress is saved. Click Resume to continue, or Delete to remove the partial file.";
    } else if (rawStatus === "paused") {
      dlTitle.textContent = `Download paused — safe to close app and resume anytime`;
      dlMeta.textContent = `${dl.filename || ""} • ${hasTotal ? `${dl.pct || 0}% • ${sizeTxt}` : `${sizeTxt} saved`}`;
      dlNote.style.display = "none";
    } else {
      dlTitle.textContent = `Downloading ${dl.filename || ""}`;
      const archTag = dl.verified_arch ? `Verified ${dl.verified_arch} • ` : "";
      dlMeta.textContent = `${archTag}${dl.pct || 0}% • ${sizeTxt} • ${dl.speed_mbs || 0} MB/s • ETA ${dl.eta_min || 0} min`;
      dlNote.style.display = "none";
      dlDeleteConfirm.style.display = "none";
    }

    const barWidth = rawStatus === "ready" || rawStatus === "verifying"
      ? 100
      : hasTotal ? (dl.pct || 0) : (isDlActive ? 15 : 8);
    $("dlBarFill").style.width = `${barWidth}%`;

    // Mini top-bar status pill
    miniDlPill.classList.add("show");
    miniDlPill.classList.toggle("paused", isDlPaused);
    miniDlPill.classList.toggle("ready", rawStatus === "ready");
    const qCount = (data.download_queue || []).length;
    const qSuffix = qCount > 0 ? ` (+${qCount})` : "";
    if (rawStatus === "pausing") miniDlText.textContent = `Pausing…${qSuffix}`;
    else if (rawStatus === "verifying") miniDlText.textContent = `Verifying…${qSuffix}`;
    else if (rawStatus === "deleting") miniDlText.textContent = `Removing…${qSuffix}`;
    else if (rawStatus === "queued" || rawStatus === "starting") miniDlText.textContent = `Queued…${qSuffix}`;
    else if (rawStatus === "ready") miniDlText.textContent = "Ready to load";
    else if (isDlPaused) miniDlText.textContent = `Paused ${hasTotal ? `${dl.pct || 0}%` : `${dlGb} GB`}${qSuffix}`;
    else miniDlText.textContent = `DL ${dl.pct || 0}%${qSuffix}`;
  } else {
    miniDlPill.classList.remove("show", "paused", "ready");
    dlDeleteConfirm.style.display = "none";
    dlNote.style.display = "none";
  }

  // Persistent Download Queue UI
  const qItems = data.download_queue || [];
  const qIndexByName = new Map();
  qItems.forEach((q, idx) => qIndexByName.set(q.filename, idx + 1));
  const dlQueueCard = $("dlQueueCard");
  const dlQueueTitle = $("dlQueueTitle");
  const dlQueueList = $("dlQueueList");
  if (dlQueueCard && dlQueueTitle && dlQueueList) {
    if (qItems.length > 0) {
      dlQueueCard.style.display = "flex";
      dlQueueTitle.textContent = `Download Queue (${qItems.length})`;
      dlQueueList.innerHTML = qItems.map((q, idx) => `
        <div class="queue-item-row">
          <div style="min-width:0;">
            <span class="fit-badge fit-stream">#${idx + 1}</span>
            <strong style="margin-left:6px;">${escapeHtml(q.filename)}</strong>
            ${q.verified_arch ? `<span class="model-meta" style="margin-left:6px;">Verified ${escapeHtml(q.verified_arch)}</span>` : ""}
          </div>
          <button class="dl-icon-btn danger" type="button" data-remove-queue="${escapeHtml(q.queue_id || q.filename)}">Remove</button>
        </div>
      `).join("");
    } else {
      dlQueueCard.style.display = "none";
      dlQueueList.innerHTML = "";
    }
  }

  const instEl = $("installedModelsList");
  const installedHtml = (data.installed || []).map((m) => {
    const confirmId = `model:${m.path}`;
    const showConfirm = pendingInlineDeleteId === confirmId;
    const isCloud = m.backend === "cloud";
    const isOllama = m.backend === "ollama";
    const isLlamaCpp = m.backend === "llamacpp";
    const isVision = Boolean(m.vision);
    const isSplit = Boolean(m.is_split);
    const isMmproj = Boolean(m.is_mmproj || /mmproj/i.test(m.filename || "") || m.arch === "clip");
    const isUnsupported = !isMmproj && m.supported === false;
    const badgeHtml = isMmproj
      ? ` <span class="fit-badge fit-stream">Vision projector</span>`
      : isSplit
        ? ` <span class="fit-badge fit-heavy">Split shard (${escapeHtml(`${m.split_part || "?"}/${m.split_total || "?"}`)})</span>`
        : isVision
          ? ` <span class="fit-badge fit-smooth">Vision</span>`
          : isUnsupported
            ? ` <span class="fit-badge fit-heavy">Unsupported: ${escapeHtml(m.arch || "unknown")}</span>`
            : "";
    const cloudLabel = m.provider === "gemini" ? "Gemini API" : m.provider === "claude" ? "Claude API" : "OpenAI API";
    const runtimeBadge = isCloud
      ? ` <span class="fit-badge fit-stream">${escapeHtml(cloudLabel)}</span>`
      : isOllama
        ? ` <span class="fit-badge fit-stream">Ollama</span>`
        : isLlamaCpp
          ? ` <span class="fit-badge fit-stream">llama.cpp</span>`
          : "";
    const sizeLabel = isCloud ? "Cloud API" : `${m.size_gb} GB`;
    const metaExtra = isCloud
      ? ` · ${escapeHtml(m.desc || "Connected cloud model")}`
      : isMmproj
        ? " · Helper file (paired automatically with matching vision model)"
        : isSplit
          ? ` · ${escapeHtml(m.unsupported_reason || "Multi-part split GGUF shard — cannot load alone (safe to Delete)")}`
          : isLlamaCpp && isVision
            ? ` · Vision + Chat via llama.cpp (paired: ${escapeHtml(m.mmproj_name || "mmproj")})`
            : isLlamaCpp
              ? ` · Text chat via llama.cpp (${escapeHtml(m.arch || "gguf")})`
              : isOllama && isVision
                ? " · Local Vision + Chat (supports photos directly)"
                : isOllama
                  ? " · Local Ollama model"
                  : isUnsupported
                    ? ` · ${escapeHtml(m.unsupported_reason || "Unsupported architecture")}`
                    : "";
    return `
      <div class="model-item" style="flex-direction:column; align-items:stretch; gap:6px;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(m.filename)}${badgeHtml}${runtimeBadge}</div>
            <div class="model-meta">${escapeHtml(sizeLabel)}${metaExtra}</div>
          </div>
          <div style="display:flex; gap:6px; flex-shrink:0;">
            ${m.active
              ? `<span class="status-pill ready"><span class="status-dot"></span>Active</span>`
              : `${(isMmproj || isUnsupported) ? "" : `<button class="btn-mini" type="button" data-switch-model="${escapeHtml(m.path)}">Load</button>`}
                 ${(isOllama || isCloud) ? "" : `<button class="dl-icon-btn danger" type="button" data-ask-del-model="${escapeHtml(m.path)}" title="Delete model file">Delete</button>`}`}
          </div>
        </div>
        ${showConfirm ? `
          <div class="inline-confirm">
            <span>Delete ${escapeHtml(m.filename)} and free ${m.size_gb} GB?</span>
            <div style="display:flex; gap:6px; flex-shrink:0;">
              <button class="dl-icon-btn" type="button" data-cancel-inline-del="1">Cancel</button>
              <button class="dl-icon-btn danger" type="button" data-confirm-del-model="${escapeHtml(m.path)}">Confirm Delete</button>
            </div>
          </div>` : ""}
      </div>
    `;
  }).join("");

  const extraPartials = (data.partials || []).filter((p) => !showDlCard || p.filename !== dl.filename);
  const partialsHtml = extraPartials.map((p) => {
    const pSizeTxt = p.total_gb > 0 ? `${p.size_gb} / ${p.total_gb} GB (${p.pct}%)` : `${p.size_gb} GB downloaded`;
    const confirmId = `part:${p.filename}`;
    const showConfirm = pendingInlineDeleteId === confirmId;
    return `
      <div class="model-item" style="flex-direction:column; align-items:stretch; gap:8px; border-color:rgba(251,191,36,0.3);">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(p.filename)} <span class="fit-badge fit-stream">Paused</span></div>
            <div class="model-meta">${escapeHtml(pSizeTxt)}</div>
          </div>
          <div style="display:flex; gap:6px; flex-shrink:0;">
            ${(p.quant || p.url) ? `<button class="dl-icon-btn primary" type="button" data-resume-part="${escapeHtml(p.quant || p.url)}" data-resume-is-quant="${p.quant ? "1" : "0"}" data-resume-name="${escapeHtml(p.filename)}">${PLAY_ICON_SVG} Resume</button>` : ""}
            <button class="dl-icon-btn danger" type="button" data-ask-del-part="${escapeHtml(p.filename)}" title="Delete incomplete download" aria-label="Delete incomplete download">Delete</button>
          </div>
        </div>
        <div class="meter-track"><div class="meter-fill" style="width:${p.total_gb > 0 ? p.pct : 10}%; background:linear-gradient(90deg,#f59e0b,#fbbf24);"></div></div>
        ${showConfirm ? `
          <div class="inline-confirm">
            <span>Delete partial download and free ${p.size_gb} GB?</span>
            <div style="display:flex; gap:6px; flex-shrink:0;">
              <button class="dl-icon-btn" type="button" data-cancel-inline-del="1">Cancel</button>
              <button class="dl-icon-btn danger" type="button" data-delete-part="${escapeHtml(p.filename)}">Confirm Delete</button>
            </div>
          </div>` : ""}
      </div>
    `;
  }).join("");

  if (!installedHtml && !partialsHtml) {
    instEl.innerHTML = `<div class="mem-empty">No GGUF models found in models_gguf/</div>`;
  } else {
    instEl.innerHTML = installedHtml + partialsHtml;
  }

  const catEl = $("catalogModelsList");
  catEl.innerHTML = (data.catalog || []).map((c) => {
    const isThisDl = isDlActive && dl.filename === c.filename;
    const qPos = qIndexByName.get(c.filename);
    const actionHtml = c.installed
      ? `<span class="status-pill ready"><span class="status-dot"></span>Installed</span>`
      : isThisDl
        ? `<button class="dl-icon-btn" type="button" disabled>${rawStatus === "verifying" ? "Verifying…" : rawStatus === "pausing" ? "Pausing…" : `Downloading ${dl.pct || 0}%`}</button>`
        : qPos
          ? `<button class="dl-icon-btn" type="button" disabled>Queued (#${qPos})</button>`
          : `<button class="btn-primary" type="button" data-install-quant="${escapeHtml(c.id)}">${c.partial_gb > 0 ? `Resume (${c.partial_gb} GB)` : (isDlActive ? "+ Queue" : "Install")}</button>`;
    return `
      <div class="model-item">
        <div style="min-width:0;">
          <div class="setting-label">${escapeHtml(c.id)} &bull; ${escapeHtml(c.size_hint)}</div>
          <div class="model-meta">${escapeHtml(c.desc)}</div>
        </div>
        ${actionHtml}
      </div>
    `;
  }).join("");

  const imgEl = $("imageModelsList");
  if (imgEl) {
    const imgInstalled = data.image_installed || [];
    const imgCatalog = data.image_catalog || [];
    const instRows = imgInstalled.map((im) => {
      const confirmId = `model:${im.path}`;
      const showConfirm = pendingInlineDeleteId === confirmId;
      const role = im.role || "image";
      const missingComps = im.missing_companions || [];
      const roleBadge = role === "helper"
        ? `<span class="fit-badge fit-stream">Companion</span>`
        : role === "video"
          ? `<span class="fit-badge fit-smooth">Video Gen</span>`
          : `<span class="fit-badge fit-smooth">Image Gen</span>`;
      const metaTxt = role === "helper"
        ? `${im.size_gb} GB · Shared encoder / VAE companion file`
        : missingComps.length > 0
          ? `${im.size_gb} GB · Needs companion(s): ${escapeHtml(missingComps.join(", "))}`
          : role === "video"
            ? `${im.size_gb} GB · Ready for + &rarr; Create Video (or /video prompt)`
            : `${im.size_gb} GB · Ready for + &rarr; Create Image (or /image prompt)`;
      const canUse = role === "image" && missingComps.length === 0;
      return `
        <div class="model-item" style="flex-direction:column; align-items:stretch; gap:6px;">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
            <div style="min-width:0;">
              <div class="setting-label">${escapeHtml(im.filename)} ${roleBadge}</div>
              <div class="model-meta">${metaTxt}</div>
            </div>
            <div style="display:flex; gap:6px; flex-shrink:0;">
              ${im.active
                ? `<span class="status-pill ready"><span class="status-dot"></span>Active</span>`
                : canUse
                  ? `<button class="btn-mini" type="button" data-select-img-model="${escapeHtml(im.path)}">Use</button>`
                  : ""}
              <button class="dl-icon-btn danger" type="button" data-ask-del-img-model="${escapeHtml(im.path)}">Delete</button>
            </div>
          </div>
          ${showConfirm ? `
            <div class="inline-confirm">
              <span>Delete ${escapeHtml(im.filename)} and free ${im.size_gb} GB?</span>
              <div style="display:flex; gap:6px; flex-shrink:0;">
                <button class="dl-icon-btn" type="button" data-cancel-img-del="1">Cancel</button>
                <button class="dl-icon-btn danger" type="button" data-confirm-del-img-model="${escapeHtml(im.path)}">Confirm Delete</button>
              </div>
            </div>` : ""}
        </div>
      `;
    }).join("");
    const catRows = imgCatalog.filter((c) => !c.installed).map((c) => {
      const isThisDl = isDlActive && dl.filename === c.filename;
      const qPos = qIndexByName.get(c.filename);
      const missingComps = c.missing_companions || [];
      const kindBadge = c.kind === "video"
        ? ` <span class="fit-badge fit-stream">Video</span>`
        : String(c.id || "").startsWith("FLUX")
          ? ` <span class="fit-badge fit-smooth">Next-Gen FLUX</span>`
          : "";
      const btnLabel = c.partial_gb > 0
        ? `Resume (${c.partial_gb} GB)`
        : (c.main_installed && missingComps.length > 0)
          ? `Install Companions (${missingComps.length})`
          : (isDlActive ? "+ Queue" : "Install");
      const actionHtml = isThisDl
        ? `<button class="dl-icon-btn" type="button" disabled>Downloading ${dl.pct || 0}%</button>`
        : qPos
          ? `<button class="dl-icon-btn" type="button" disabled>Queued (#${qPos})</button>`
          : `<button class="btn-primary" type="button" data-install-img-preset="${escapeHtml(c.id)}">${btnLabel}</button>`;
      return `
        <div class="model-item">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(c.name)}${kindBadge} &bull; ${escapeHtml(c.size_hint)}</div>
            <div class="model-meta">${escapeHtml(c.desc)}</div>
          </div>
          ${actionHtml}
        </div>
      `;
    }).join("");
    imgEl.innerHTML = (instRows + catRows) || `<div class="mem-empty">No image models available.</div>`;
  }
}

export async function loadModels(opts = {}) {
  const { forceRender = false } = opts;
  try {
    const result = await apiFetch("/api/models", { etagKey: "models" });
    if (!result.ok || !result.data) {
      scheduleModelsPoll(isDlCurrentlyActive ? 1500 : 5000);
      return;
    }
    if (!result.notModified || forceRender || !lastModelsData) {
      renderModelsUI(result.data);
    }
    scheduleModelsPoll(isDlCurrentlyActive ? 1000 : 5000);
  } catch {
    scheduleModelsPoll(5000);
  }
}

async function startModelInstall(payload, btn = null) {
  const prevText = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Verifying…";
  }
  try {
    const res = await fetch("/api/models/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) {
      toast(data.message || data.error || "Model verification failed.", { type: "error", durationMs: 7500 });
      return false;
    }
    if (data.message) {
      toast(data.message, { durationMs: 5000 });
    }
    await loadModels({ forceRender: true });
    return true;
  } catch (err) {
    toast(`Download request failed: ${err}`, { type: "error" });
    return false;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = prevText;
    }
  }
}

async function populateQuickModels() {
  const quickModelList = $("quickModelList");
  try {
    const result = await apiFetch("/api/models", { etagKey: "models" });
    if (!result.ok || !result.data) return;
    const inst = (result.data.installed || []).filter((m) => !m.is_mmproj && !/mmproj/i.test(m.filename || "") && m.supported !== false);
    if (inst.length === 0) {
      quickModelList.innerHTML = `<div class="mem-empty" style="padding:6px 8px;">No chat models installed yet.</div>`;
      return;
    }
    quickModelList.innerHTML = inst.map((m) => {
      const rightMeta = m.active ? "Active" : (m.backend === "cloud" ? "Cloud" : `${m.size_gb} GB`);
      return `
        <button class="model-switcher-item" type="button" data-quick-switch="${escapeHtml(m.path)}">
          <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(m.filename)}${m.vision ? ` <span class="fit-badge fit-smooth" style="font-size:10px; padding:1px 5px; margin-left:4px;">Vision</span>` : ""}</span>
          <span class="model-meta">${escapeHtml(rightMeta)}</span>
        </button>
      `;
    }).join("");
  } catch {
    // Ignore quick-model load errors
  }
}

function renderApiHubUI(data) {
  if (!data) return;
  const prov = data.providers || {};
  const exp = data.export || {};
  const tun = exp.tunnel || {};

  const setProvStatus = (badgeId, inputId, customId, info) => {
    const badge = $(badgeId);
    const inp = $(inputId);
    const cust = $(customId);
    if (badge) {
      badge.textContent = info?.configured ? `Key saved (${info.masked})` : "Not configured";
      badge.className = `fit-badge ${info?.configured ? "fit-smooth" : "fit-stream"}`;
    }
    if (inp && document.activeElement !== inp) {
      inp.value = info?.configured ? (info.masked || "") : "";
    }
    if (cust && document.activeElement !== cust) {
      cust.value = info?.custom_model || "";
    }
  };

  setProvStatus("geminiStatusBadge", "geminiApiKeyInput", "geminiCustomModelInput", prov.gemini);
  setProvStatus("claudeStatusBadge", "claudeApiKeyInput", "claudeCustomModelInput", prov.claude);
  setProvStatus("openaiStatusBadge", "openaiApiKeyInput", "openaiCustomModelInput", prov.openai);
  const oaiBase = $("openaiBaseUrlInput");
  if (oaiBase && document.activeElement !== oaiBase) {
    oaiBase.value = prov.openai?.base_url || "https://api.openai.com/v1";
  }

  const expToggle = $("optExportEnabled");
  const lanToggle = $("optExportLanEnabled");
  if (expToggle) expToggle.checked = Boolean(exp.enabled);
  if (lanToggle) lanToggle.checked = Boolean(exp.lan_enabled);

  const keyBox = $("exportApiKeyDisplay");
  if (keyBox) keyBox.value = exp.api_key || "";
  const locBox = $("exportLocalUrlDisplay");
  if (locBox) locBox.value = exp.local_v1_url || "http://127.0.0.1:7860/v1";
  const lanBox = $("exportLanUrlDisplay");
  if (lanBox) lanBox.value = exp.lan_v1_url || "http://127.0.0.1:7860/v1";

  const tunText = $("tunnelStatusText");
  const startBtn = $("startTunnelBtn");
  const stopBtn = $("stopTunnelBtn");
  const pubRow = $("exportPublicUrlRow");
  const pubBox = $("exportPublicUrlDisplay");

  if (tunnelPollTimer) {
    clearTimeout(tunnelPollTimer);
    tunnelPollTimer = null;
  }

  if (tun.status === "online" && tun.public_v1_url) {
    if (tunText) tunText.textContent = "LIVE ON INTERNET • Anyone with your API key can use this URL while your PC stays online";
    if (startBtn) startBtn.style.display = "none";
    if (stopBtn) stopBtn.style.display = "inline-flex";
    if (pubRow) pubRow.style.display = "flex";
    if (pubBox) pubBox.value = tun.public_v1_url;
  } else if (tun.status === "downloading_binary" || tun.status === "starting") {
    const pct = tun.download_pct ? ` (${tun.download_pct}%)` : "";
    if (tunText) {
      tunText.textContent = tun.status === "downloading_binary"
        ? `Downloading official Cloudflare tunnel helper${pct}…`
        : "Negotiating public HTTPS tunnel with Cloudflare…";
    }
    if (startBtn) {
      startBtn.style.display = "inline-flex";
      startBtn.disabled = true;
      startBtn.textContent = "Starting…";
    }
    if (stopBtn) stopBtn.style.display = "inline-flex";
    if (pubRow) pubRow.style.display = "none";
    tunnelPollTimer = setTimeout(loadApiHub, 1400);
  } else {
    if (tunText) {
      tunText.textContent = tun.status === "error" && tun.error
        ? `Tunnel error: ${tun.error}`
        : "Offline • Zero-account Cloudflare Quick Tunnel (works from anywhere while this PC is online)";
    }
    if (startBtn) {
      startBtn.style.display = "inline-flex";
      startBtn.disabled = false;
      startBtn.textContent = "Start Public URL";
    }
    if (stopBtn) stopBtn.style.display = "none";
    if (pubRow) pubRow.style.display = "none";
  }

  const bestUrl = tun.public_v1_url || (exp.lan_enabled ? exp.lan_v1_url : exp.local_v1_url) || "http://127.0.0.1:7860/v1";
  const keyVal = exp.api_key || "sk-moe-...";
  const snippetEl = $("exportCodeSnippet");
  if (snippetEl) {
    snippetEl.textContent = [
      `# Option A — Python (pip install openai) on ANY computer:`,
      `from openai import OpenAI`,
      `client = OpenAI(base_url="${bestUrl}", api_key="${keyVal}")`,
      `resp = client.chat.completions.create(`,
      `    model="local-moe",`,
      `    messages=[{"role": "user", "content": "Hello from another computer!"}],`,
      `    stream=False,`,
      `)`,
      `print(resp.choices[0].message.content)`,
      ``,
      `# Option B — Connect another computer's Local MoE Studio:`,
      `# Open Settings -> API & Remote Hub -> ChatGPT / OpenAI section:`,
      `#   Base URL: ${bestUrl}`,
      `#   API Key:  ${keyVal}`,
      `#   Click "Test & Fetch" -> Save -> Select "local-moe" in Model Switcher!`,
      ``,
      `# Option C — curl:`,
      `curl "${bestUrl}/chat/completions" -H "Content-Type: application/json" -H "Authorization: Bearer ${keyVal}" -d "{\\"model\\":\\"local-moe\\",\\"messages\\":[{\\"role\\":\\"user\\",\\"content\\":\\"Hi!\\"}]}"`,
    ].join("\n");
  }
}

export async function loadApiHub() {
  try {
    const res = await fetch("/api/api_hub", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    renderApiHubUI(data);
  } catch {
    // Ignore transient fetch failure
  }
}

export async function searchHFModels() {
  const q = $("hfSearchInput").value.trim() || "Qwen3-30B-A3B";
  const tier = $("laptopTierSelect").value;
  const box = $("hfSearchResults");
  if (hfSearchAbort) hfSearchAbort.abort();
  hfSearchAbort = new AbortController();
  box.innerHTML = `<div class="mem-empty">Searching HuggingFace for "${escapeHtml(q)}"...</div>`;
  try {
    const res = await fetch(
      `/api/models/search?q=${encodeURIComponent(q)}&tier=${encodeURIComponent(tier)}`,
      { signal: hfSearchAbort.signal }
    );
    const data = await res.json();
    if (!res.ok) {
      box.innerHTML = `<div class="error-banner">${escapeHtml(data.error || "Search failed")}</div>`;
      return;
    }
    if (!data.results || data.results.length === 0) {
      box.innerHTML = `<div class="mem-empty">No GGUF repositories found.</div>`;
      return;
    }
    box.innerHTML = data.results.map((r) => `
      <div class="model-item" style="flex-direction:column; align-items:stretch; gap:6px;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
          <div style="min-width:0;">
            <div class="setting-label">${escapeHtml(r.id)} ${r.vision ? `<span class="fit-badge fit-stream">Vision</span>` : ""}</div>
            <div class="model-meta">Downloads: ${r.downloads.toLocaleString()} &bull; Target: ${data.vram_gb} GB VRAM / ${data.ram_gb} GB RAM</div>
          </div>
          <button class="btn-mini" type="button" data-hf-repo="${escapeHtml(r.id)}">View Files</button>
        </div>
        <div class="hf-repo-files" data-files-for="${escapeHtml(r.id)}"></div>
      </div>
    `).join("");
  } catch (err) {
    if (err && err.name === "AbortError") return;
    box.innerHTML = `<div class="error-banner">${escapeHtml(String(err))}</div>`;
  }
}

export function initModelsBindings() {
  const settingsModal = $("settingsModal");
  const openSettingsBtn = $("openSettingsBtn");
  const closeSettingsBtn = $("closeSettingsBtn");
  const miniDlPill = $("miniDlPill");
  const modelSwitcherWrap = $("modelSwitcherWrap");
  const modelBadgeBtn = $("modelBadgeBtn");
  const modelSwitcherMenu = $("modelSwitcherMenu");
  const quickModelList = $("quickModelList");
  const composerStatus = $("composerStatus");

  openSettingsBtn.addEventListener("click", () => openSettingsModal(openSettingsBtn));
  closeSettingsBtn.addEventListener("click", closeSettingsModal);
  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) closeSettingsModal();
  });

  document.querySelectorAll(".modal-tab").forEach((tab) => {
    tab.addEventListener("click", () => selectModalTab(tab.getAttribute("data-tab")));
  });

  $("presetGrid").addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    state.currentPreset = btn.getAttribute("data-preset");
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
  });

  $("setAutoOpt").addEventListener("change", syncManualCapsDisabled);

  $("saveFeaturesBtn").addEventListener("click", async () => {
    state.uiPrefs.showPlanner = $("optShowPlanner").checked;
    state.uiPrefs.showTelemetry = $("optShowTelemetry").checked;
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        show_planner: state.uiPrefs.showPlanner,
        show_telemetry: state.uiPrefs.showTelemetry,
        top_p: Number($("setTopP").value),
        top_k: Number($("setTopK").value),
        repetition_penalty: Number($("setRepPen").value),
        system_prompt: $("setSystemPrompt").value,
      }),
    });
    if (res.ok) {
      composerStatus.textContent = "Settings saved.";
      toast("Settings saved.");
      closeSettingsModal();
    }
  });

  $("saveOptBtn").addEventListener("click", async () => {
    const autoOn = $("setAutoOpt").checked;
    const payload = {
      auto_optimize: autoOn,
      opt_preset: state.currentPreset,
      lookahead: $("setLookahead").checked,
    };
    if (!autoOn) {
      payload.max_hot_cap = $("setHotCap").value ? Number($("setHotCap").value) : null;
      payload.max_warm_cap = $("setWarmCap").value ? Number($("setWarmCap").value) : null;
    }
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      await loadSettings();
      composerStatus.textContent = `Optimization applied (${state.currentPreset}).`;
      toast(`Optimization applied (${state.currentPreset}).`);
    }
  });

  miniDlPill.addEventListener("click", () => openModelsTab({ scrollToDownload: true, triggerEl: miniDlPill }));

  $("installedModelsList").addEventListener("click", async (e) => {
    if (e.target.closest("[data-cancel-inline-del]")) {
      pendingInlineDeleteId = null;
      if (lastModelsData) renderModelsUI(lastModelsData);
      return;
    }
    const askDelModel = e.target.closest("[data-ask-del-model]");
    if (askDelModel) {
      pendingInlineDeleteId = `model:${askDelModel.getAttribute("data-ask-del-model")}`;
      if (lastModelsData) renderModelsUI(lastModelsData);
      return;
    }
    const confirmDelModel = e.target.closest("[data-confirm-del-model]");
    if (confirmDelModel) {
      const mpath = confirmDelModel.getAttribute("data-confirm-del-model");
      confirmDelModel.disabled = true;
      confirmDelModel.textContent = "Deleting…";
      const res = await fetch("/api/models/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: mpath }),
      });
      const d = await res.json().catch(() => ({}));
      pendingInlineDeleteId = null;
      toast(d.message || (res.ok ? "Model deleted." : "Could not delete model."), { type: res.ok ? "info" : "error" });
      loadModels({ forceRender: true });
      return;
    }
    const askDelPart = e.target.closest("[data-ask-del-part]");
    if (askDelPart) {
      pendingInlineDeleteId = `part:${askDelPart.getAttribute("data-ask-del-part")}`;
      if (lastModelsData) renderModelsUI(lastModelsData);
      return;
    }
    const resBtn = e.target.closest("[data-resume-part]");
    if (resBtn) {
      const val = resBtn.getAttribute("data-resume-part");
      const isQuant = resBtn.getAttribute("data-resume-is-quant") === "1";
      const fname = resBtn.getAttribute("data-resume-name");
      await startModelInstall(isQuant ? { quant: val } : { url: val, filename: fname }, resBtn);
      return;
    }
    const delBtn = e.target.closest("[data-delete-part]");
    if (delBtn) {
      const fname = delBtn.getAttribute("data-delete-part");
      delBtn.disabled = true;
      delBtn.textContent = "Deleting…";
      await fetch("/api/models/delete_part", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: fname }),
      });
      pendingInlineDeleteId = null;
      toast(`Deleted partial file ${fname}.`);
      loadModels({ forceRender: true });
      return;
    }
    const btn = e.target.closest("[data-switch-model]");
    if (!btn) return;
    const path = btn.getAttribute("data-switch-model");
    btn.disabled = true;
    btn.textContent = "Loading...";
    const res = await fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const d = await res.json().catch(() => ({}));
    await callbacks.fetchStatus();
    await loadModels({ forceRender: true });
    if (res.ok) {
      composerStatus.textContent = "Model switched!";
      toast("Model switched!");
    } else {
      const msg = d.error || "Could not switch model.";
      composerStatus.textContent = msg;
      toast(msg, { type: "error", durationMs: 6500 });
    }
  });

  $("catalogModelsList").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-install-quant]");
    if (!btn) return;
    const quant = btn.getAttribute("data-install-quant");
    const ok = await startModelInstall({ quant }, btn);
    if (ok) {
      const card = $("dlBarWrap");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  const dlQueueListEl = $("dlQueueList");
  if (dlQueueListEl) {
    dlQueueListEl.addEventListener("click", async (e) => {
      const rmBtn = e.target.closest("[data-remove-queue]");
      if (!rmBtn) return;
      const qid = rmBtn.getAttribute("data-remove-queue");
      rmBtn.disabled = true;
      const res = await fetch("/api/models/queue_remove", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ queue_id: qid }),
      });
      const d = await res.json().catch(() => ({}));
      if (d.message) toast(d.message);
      loadModels({ forceRender: true });
    });
  }

  const dlQueueClearBtn = $("dlQueueClearBtn");
  if (dlQueueClearBtn) {
    dlQueueClearBtn.addEventListener("click", async () => {
      await fetch("/api/models/queue_clear", { method: "POST" });
      toast("Download queue cleared.");
      loadModels({ forceRender: true });
    });
  }

  const imageModelsListEl = $("imageModelsList");
  if (imageModelsListEl) {
    imageModelsListEl.addEventListener("click", async (e) => {
      if (e.target.closest("[data-cancel-img-del]")) {
        pendingInlineDeleteId = null;
        if (lastModelsData) renderModelsUI(lastModelsData);
        return;
      }
      const askDel = e.target.closest("[data-ask-del-img-model]");
      if (askDel) {
        pendingInlineDeleteId = `model:${askDel.getAttribute("data-ask-del-img-model")}`;
        if (lastModelsData) renderModelsUI(lastModelsData);
        return;
      }
      const confirmDel = e.target.closest("[data-confirm-del-img-model]");
      if (confirmDel) {
        const mpath = confirmDel.getAttribute("data-confirm-del-img-model");
        confirmDel.disabled = true;
        confirmDel.textContent = "Deleting…";
        const res = await fetch("/api/models/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: mpath }),
        });
        const d = await res.json().catch(() => ({}));
        pendingInlineDeleteId = null;
        toast(d.message || (res.ok ? "Image model deleted." : "Could not delete image model."), { type: res.ok ? "info" : "error" });
        loadModels({ forceRender: true });
        return;
      }
      const selBtn = e.target.closest("[data-select-img-model]");
      if (selBtn) {
        const mpath = selBtn.getAttribute("data-select-img-model");
        selBtn.disabled = true;
        const res = await fetch("/api/models/select_image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: mpath }),
        });
        const d = await res.json().catch(() => ({}));
        if (res.ok) toast(`Active image generator: ${d.active_image_model}`);
        else toast(d.error || "Could not select image model.", { type: "error" });
        loadModels({ forceRender: true });
        return;
      }
      const instBtn = e.target.closest("[data-install-img-preset]");
      if (instBtn) {
        const image_preset = instBtn.getAttribute("data-install-img-preset");
        const ok = await startModelInstall({ image_preset }, instBtn);
        if (ok) {
          const card = $("dlBarWrap");
          if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      }
    });
  }

  $("installCustomBtn").addEventListener("click", async () => {
    const url = $("customModelUrl").value.trim();
    if (!url) return;
    const ok = await startModelInstall({ url }, $("installCustomBtn"));
    if (ok) {
      $("customModelUrl").value = "";
      const card = $("dlBarWrap");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  modelBadgeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = modelSwitcherMenu.classList.toggle("open");
    modelBadgeBtn.setAttribute("aria-expanded", String(open));
    if (open) populateQuickModels();
  });
  document.addEventListener("click", (e) => {
    if (!modelSwitcherWrap.contains(e.target)) closeModelSwitcherMenu();
  });
  quickModelList.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-quick-switch]");
    if (!btn) return;
    const path = btn.getAttribute("data-quick-switch");
    closeModelSwitcherMenu();
    composerStatus.textContent = "Switching model...";
    const res = await fetch("/api/models/switch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    const d = await res.json().catch(() => ({}));
    await callbacks.fetchStatus();
    if (res.ok) {
      composerStatus.textContent = "Model switched!";
      toast("Model switched!");
    } else {
      const msg = d.error || "Could not switch model.";
      composerStatus.textContent = msg;
      toast(msg, { type: "error", durationMs: 6500 });
    }
  });
  $("quickBrowseModelsBtn").addEventListener("click", () => {
    closeModelSwitcherMenu();
    openModelsTab({ runSearch: true, triggerEl: modelBadgeBtn });
  });
  const quickOpenApiHubBtn = $("quickOpenApiHubBtn");
  if (quickOpenApiHubBtn) {
    quickOpenApiHubBtn.addEventListener("click", () => {
      closeModelSwitcherMenu();
      openSettingsModal(modelBadgeBtn, "apihub");
    });
  }

  // API & Remote Hub bindings
  const saveCloudHub = async (extra = {}, showToast = true) => {
    const payload = {
      gemini_api_key: $("geminiApiKeyInput").value.trim(),
      gemini_custom_model: $("geminiCustomModelInput").value.trim(),
      anthropic_api_key: $("claudeApiKeyInput").value.trim(),
      claude_custom_model: $("claudeCustomModelInput").value.trim(),
      openai_api_key: $("openaiApiKeyInput").value.trim(),
      openai_base_url: $("openaiBaseUrlInput").value.trim(),
      openai_custom_model: $("openaiCustomModelInput").value.trim(),
      export_enabled: $("optExportEnabled").checked,
      export_lan_enabled: $("optExportLanEnabled").checked,
      ...extra,
    };
    const res = await fetch("/api/api_hub/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      renderApiHubUI(data);
      await loadModels({ forceRender: true });
      if (showToast) toast("API & Remote Hub settings saved!");
    } else {
      toast(data.error || "Failed to save API settings.", { type: "error" });
    }
  };

  $("saveCloudKeysBtn").addEventListener("click", () => saveCloudHub({}, true));
  $("optExportEnabled").addEventListener("change", () => {
    saveCloudHub({}, false);
    toast($("optExportEnabled").checked ? "OpenAI-compatible /v1 API Export enabled!" : "API Export disabled.");
  });
  $("optExportLanEnabled").addEventListener("change", () => {
    if ($("optExportLanEnabled").checked && !$("optExportEnabled").checked) {
      $("optExportEnabled").checked = true;
    }
    saveCloudHub({}, false);
    toast($("optExportLanEnabled").checked ? "Wi-Fi / LAN access enabled!" : "Wi-Fi / LAN access disabled.");
  });

  const bindClearProvider = (btnId, inputId, fieldKey, label) => {
    $(btnId).addEventListener("click", async () => {
      $(inputId).value = "";
      await saveCloudHub({ [fieldKey]: "" }, false);
      toast(`${label} key cleared.`);
    });
  };
  bindClearProvider("clearGeminiKeyBtn", "geminiApiKeyInput", "gemini_api_key", "Gemini");
  bindClearProvider("clearClaudeKeyBtn", "claudeApiKeyInput", "anthropic_api_key", "Claude");
  bindClearProvider("clearOpenaiKeyBtn", "openaiApiKeyInput", "openai_api_key", "OpenAI");

  const bindTestProvider = (btnId, provider, inputId, customId, baseUrlId = null) => {
    $(btnId).addEventListener("click", async () => {
      const btn = $(btnId);
      const prev = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Testing…";
      try {
        const body = {
          provider,
          api_key: $(inputId).value.trim(),
          model_id: $(customId).value.trim(),
          ...(baseUrlId ? { base_url: $(baseUrlId).value.trim() } : {}),
        };
        const res = await fetch("/api/api_hub/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.ok) {
          toast(data.message || "Connected!");
          await saveCloudHub({}, false);
        } else {
          toast(data.message || data.error || "Connection test failed.", { type: "error", durationMs: 6500 });
        }
      } catch (err) {
        toast(`Test error: ${err}`, { type: "error" });
      } finally {
        btn.disabled = false;
        btn.textContent = prev;
      }
    });
  };
  bindTestProvider("testGeminiBtn", "gemini", "geminiApiKeyInput", "geminiCustomModelInput");
  bindTestProvider("testClaudeBtn", "claude", "claudeApiKeyInput", "claudeCustomModelInput");
  bindTestProvider("testOpenaiBtn", "openai", "openaiApiKeyInput", "openaiCustomModelInput", "openaiBaseUrlInput");

  const bindCopyInput = (btnId, sourceId, getTextFn = null) => {
    $(btnId).addEventListener("click", async () => {
      const btn = $(btnId);
      const prev = btn.textContent;
      const val = getTextFn ? getTextFn() : ($(sourceId)?.value || $(sourceId)?.textContent || "");
      const ok = await copyTextWithFallback(val);
      btn.textContent = ok ? "Copied!" : "Failed";
      setTimeout(() => { btn.textContent = prev; }, 1400);
    });
  };
  bindCopyInput("copyExportKeyBtn", "exportApiKeyDisplay");
  bindCopyInput("copyLocalUrlBtn", "exportLocalUrlDisplay");
  bindCopyInput("copyLanUrlBtn", "exportLanUrlDisplay");
  bindCopyInput("copyPublicUrlBtn", "exportPublicUrlDisplay");
  bindCopyInput("copyExportSnippetBtn", "exportCodeSnippet", () => $("exportCodeSnippet")?.textContent || "");

  $("regenExportKeyBtn").addEventListener("click", async () => {
    const res = await fetch("/api/api_hub/regen_key", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      renderApiHubUI(data);
      toast("Generated new sk-moe-... Bearer API key!");
    }
  });

  $("startTunnelBtn").addEventListener("click", async () => {
    const btn = $("startTunnelBtn");
    btn.disabled = true;
    btn.textContent = "Starting…";
    const res = await fetch("/api/api_hub/tunnel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "start" }),
    });
    const data = await res.json().catch(() => ({}));
    renderApiHubUI(data);
    if (res.ok) {
      toast("Starting Cloudflare public HTTPS tunnel…");
    } else {
      toast(data.message || "Failed to start tunnel.", { type: "error" });
    }
  });

  $("stopTunnelBtn").addEventListener("click", async () => {
    const res = await fetch("/api/api_hub/tunnel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "stop" }),
    });
    const data = await res.json().catch(() => ({}));
    renderApiHubUI(data);
    toast("Public tunnel stopped.");
  });

  $("hfSearchBtn").addEventListener("click", searchHFModels);
  $("laptopTierSelect").addEventListener("change", searchHFModels);
  $("hfSearchInput").addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter") {
      e.preventDefault();
      searchHFModels();
    }
  });

  $("hfSearchResults").addEventListener("click", async (e) => {
    const repoBtn = e.target.closest("[data-hf-repo]");
    if (repoBtn) {
      const repo = repoBtn.getAttribute("data-hf-repo");
      const slot = document.querySelector(`[data-files-for="${CSS.escape(repo)}"]`);
      if (!slot) return;
      if (slot.style.display === "flex") {
        slot.style.display = "none";
        return;
      }
      slot.style.display = "flex";
      slot.innerHTML = `<div class="mem-empty">Loading GGUF files...</div>`;
      const tier = $("laptopTierSelect").value;
      const res = await fetch(`/api/models/files?repo=${encodeURIComponent(repo)}&tier=${encodeURIComponent(tier)}`);
      const data = await res.json();
      if (!res.ok || !data.files || data.files.length === 0) {
        slot.innerHTML = `<div class="mem-empty">${escapeHtml(data.error || "No .gguf files found in this repo.")}</div>`;
        return;
      }
      slot.innerHTML = data.files.map((f) => {
        const fit = friendlyFitLabel(f.fit);
        const isSupported = f.supported !== false;
        const isSplit = Boolean(f.is_split);
        const isMmproj = Boolean(f.is_mmproj);
        const extraBadge = isSplit
          ? `<span class="fit-badge fit-heavy" title="${escapeHtml(f.unsupported_reason || "")}">Split shard (${escapeHtml(`${f.split_part || "?"}/${f.split_total || "?"}`)})</span>`
          : !isSupported
            ? `<span class="fit-badge fit-heavy" title="${escapeHtml(f.unsupported_reason || "")}">Unsupported</span>`
            : isMmproj
              ? `<span class="fit-badge fit-stream">Vision projector</span>`
              : `<span class="fit-badge ${fit.cls}">${escapeHtml(fit.label)}</span>`;
        const qList = (lastModelsData && lastModelsData.download_queue) || [];
        const qPos = qList.findIndex((q) => q.filename === f.filename) + 1;
        const btnLabel = qPos > 0
          ? `Queued (#${qPos})`
          : isDlCurrentlyActive
            ? "+ Queue"
            : (isMmproj ? "Install Projector" : "Verify &amp; Install");
        const actionBtn = isSupported
          ? `<button class="${qPos > 0 ? "dl-icon-btn" : "btn-primary"}" style="padding:4px 10px; font-size:11px;" type="button" ${qPos > 0 ? "disabled" : ""} data-hf-install-url="${escapeHtml(f.url)}" data-hf-install-name="${escapeHtml(f.filename)}">${btnLabel}</button>`
          : `<button class="btn-mini" style="padding:4px 10px; font-size:11px; opacity:0.55; cursor:not-allowed;" type="button" disabled title="${escapeHtml(f.unsupported_reason || "Unsupported GGUF file")}">Unsupported</button>`;
        return `
          <div class="hf-file-row">
            <span class="hf-file-name" title="${escapeHtml(f.unsupported_reason || f.filename)}">${escapeHtml(f.filename)} (${f.size_gb} GB)</span>
            <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
              ${extraBadge}
              ${actionBtn}
            </div>
          </div>
        `;
      }).join("");
      return;
    }

    const instBtn = e.target.closest("[data-hf-install-url]");
    if (instBtn) {
      const url = instBtn.getAttribute("data-hf-install-url");
      const filename = instBtn.getAttribute("data-hf-install-name");
      const ok = await startModelInstall({ url, filename }, instBtn);
      if (ok) {
        const card = $("dlBarWrap");
        if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  });

  $("dlCancelBtn").addEventListener("click", async () => {
    const btn = $("dlCancelBtn");
    btn.disabled = true;
    btn.textContent = "Pausing…";
    try {
      await fetch("/api/models/cancel", { method: "POST" });
    } finally {
      btn.innerHTML = `${PAUSE_ICON_SVG} Pause`;
      loadModels({ forceRender: true });
    }
  });

  $("dlResumeBtn").addEventListener("click", async () => {
    const btn = $("dlResumeBtn");
    btn.disabled = true;
    btn.textContent = "Resuming…";
    try {
      const res = await fetch("/api/models/resume", { method: "POST" });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        toast(d.message || d.error || "Could not resume download.", { type: "error" });
      }
    } finally {
      btn.innerHTML = `${PLAY_ICON_SVG} Resume`;
      loadModels({ forceRender: true });
    }
  });

  $("dlDeleteBtn").addEventListener("click", () => {
    const fname = $("dlDeleteBtn").getAttribute("data-dl-filename");
    if (!fname) return;
    $("dlDeleteConfirmText").textContent = `Delete partial ${fname} and free ${dlLastSizeGb.toFixed(2)} GB?`;
    $("dlDeleteConfirm").style.display = "flex";
  });

  $("dlDeleteNoBtn").addEventListener("click", () => {
    $("dlDeleteConfirm").style.display = "none";
  });

  $("dlDeleteYesBtn").addEventListener("click", async () => {
    const fname = $("dlDeleteBtn").getAttribute("data-dl-filename");
    if (!fname) return;
    const btn = $("dlDeleteYesBtn");
    btn.disabled = true;
    btn.textContent = "Deleting…";
    try {
      await fetch("/api/models/delete_part", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: fname }),
      });
      toast(`Deleted partial download (${dlLastSizeGb.toFixed(2)} GB freed).`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Delete";
      $("dlDeleteConfirm").style.display = "none";
      loadModels({ forceRender: true });
    }
  });
}
