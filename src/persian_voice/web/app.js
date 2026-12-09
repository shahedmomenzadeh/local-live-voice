const RTVI_VERSION = "2.4.0";
const STORAGE_KEY = "persian_voice_selection_v2";

const STATE_LABELS = {
  idle: "Ready",
  connecting: "Connecting…",
  listening: "Listening…",
  thinking: "Thinking…",
  working: "Working…",
  speaking: "Speaking…",
  muted: "Muted",
};

class OrbRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.state = "idle";
    this.energy = 0;
    this.targetEnergy = 0;
    this.phase = 0;
    this.lastTs = performance.now();
    this.micAnalyser = null;
    this.botAnalyser = null;
    this.freqBuf = new Uint8Array(128);
    this._raf = null;
  }

  setState(nextState) {
    this.state = nextState;
    document.body.dataset.state = nextState;
  }

  setAnalysers(micAnalyser, botAnalyser) {
    this.micAnalyser = micAnalyser;
    this.botAnalyser = botAnalyser;
  }

  _readAnalyserEnergy(analyser) {
    if (!analyser) return 0;
    if (this.freqBuf.length !== analyser.frequencyBinCount) {
      this.freqBuf = new Uint8Array(analyser.frequencyBinCount);
    }
    analyser.getByteFrequencyData(this.freqBuf);
    let sum = 0;
    const usable = Math.min(48, this.freqBuf.length);
    for (let i = 0; i < usable; i += 1) {
      const v = this.freqBuf[i] / 255;
      sum += v * v;
    }
    return Math.min(1, Math.sqrt(sum / Math.max(1, usable)) * 1.9);
  }

  _resizeIfNeeded() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (targetW > 0 && targetH > 0 && (this.canvas.width !== targetW || this.canvas.height !== targetH)) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
  }

  start() {
    if (this._raf) return;
    const tick = (now) => {
      const dt = Math.min(0.05, (now - this.lastTs) / 1000);
      this.lastTs = now;
      this._render(dt, now / 1000);
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  _render(dt, t) {
    this._resizeIfNeeded();
    const { ctx, canvas } = this;
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;

    if (this.state === "speaking") {
      const live = this._readAnalyserEnergy(this.botAnalyser);
      this.targetEnergy = Math.max(live, 0.24 + 0.14 * Math.sin(t * 6.5));
    } else if (this.state === "working") {
      this.targetEnergy = 0.42 + 0.16 * Math.sin(t * 7.2);
    } else if (this.state === "listening") {
      const live = this._readAnalyserEnergy(this.micAnalyser);
      this.targetEnergy = Math.max(live, 0.08 + 0.04 * Math.sin(t * 2.8));
    } else if (this.state === "thinking") {
      this.targetEnergy = 0.28 + 0.12 * Math.sin(t * 4.5);
    } else if (this.state === "connecting") {
      this.targetEnergy = 0.2 + 0.12 * Math.sin(t * 5.2);
    } else if (this.state === "muted") {
      this.targetEnergy = 0.03;
    } else {
      this.targetEnergy = 0.06 + 0.03 * Math.sin(t * 1.6);
    }

    const lerpRate = this.targetEnergy > this.energy ? 14 : 6;
    this.energy += (this.targetEnergy - this.energy) * Math.min(1, dt * lerpRate);

    const speed =
      this.state === "speaking"
        ? 2.8 + this.energy * 3.0
        : this.state === "thinking"
          ? 2.6
          : this.state === "connecting"
            ? 2.2
            : this.state === "listening"
              ? 1.4 + this.energy * 2.0
              : 0.75;
    this.phase += dt * speed;

    ctx.clearRect(0, 0, w, h);

    const baseR = Math.min(w, h) * (0.34 + this.energy * 0.045);
    const wobbleAmp =
      this.state === "muted"
        ? baseR * 0.012
        : baseR * (0.025 + this.energy * 0.085);

    const halo = ctx.createRadialGradient(cx, cy, baseR * 0.65, cx, cy, baseR * 1.42);
    const haloAlpha = this.state === "muted" ? 0.14 : 0.28 + this.energy * 0.36;
    halo.addColorStop(0, `rgba(56, 189, 248, ${haloAlpha})`);
    halo.addColorStop(0.55, `rgba(37, 99, 235, ${haloAlpha * 0.48})`);
    halo.addColorStop(1, "rgba(4, 7, 17, 0)");
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(cx, cy, baseR * 1.42, 0, Math.PI * 2);
    ctx.fill();

    const points = 72;
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= points; i += 1) {
      const angle = (i / points) * Math.PI * 2;
      const n1 = Math.sin(angle * 3 + this.phase * 1.3);
      const n2 = Math.cos(angle * 5 - this.phase * 1.9) * 0.55;
      const n3 = Math.sin(angle * 7 + this.phase * 2.6) * 0.25;
      const r = baseR + wobbleAmp * (n1 + n2 + n3) * 0.55;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();

    const baseGrad = ctx.createRadialGradient(
      cx - baseR * 0.25,
      cy - baseR * 0.28,
      baseR * 0.1,
      cx,
      cy,
      baseR * 1.15
    );
    if (this.state === "muted") {
      baseGrad.addColorStop(0, "#3b5998");
      baseGrad.addColorStop(0.55, "#1e3a6d");
      baseGrad.addColorStop(1, "#0b1736");
    } else {
      baseGrad.addColorStop(0, "#bae6fd");
      baseGrad.addColorStop(0.28, "#38bdf8");
      baseGrad.addColorStop(0.65, "#2563eb");
      baseGrad.addColorStop(1, "#0a2463");
    }
    ctx.fillStyle = baseGrad;
    ctx.fill();

    ctx.clip();

    const swirlScale = 0.35 + this.energy * 0.45;
    const clouds = [
      {
        ox: Math.cos(this.phase * 0.9) * baseR * swirlScale,
        oy: Math.sin(this.phase * 1.1) * baseR * swirlScale,
        r: baseR * 0.95,
        color: this.state === "muted" ? "rgba(100, 149, 237, 0.25)" : "rgba(125, 211, 252, 0.55)",
      },
      {
        ox: Math.cos(-this.phase * 1.25 + 2.1) * baseR * swirlScale * 0.9,
        oy: Math.sin(-this.phase * 0.85 + 1.2) * baseR * swirlScale * 0.9,
        r: baseR * 0.85,
        color: this.state === "muted" ? "rgba(59, 130, 246, 0.2)" : "rgba(59, 130, 246, 0.62)",
      },
      {
        ox: Math.sin(this.phase * 1.5 + 4.0) * baseR * 0.28,
        oy: Math.cos(this.phase * 1.35 + 3.2) * baseR * 0.28,
        r: baseR * (0.52 + this.energy * 0.28),
        color: this.state === "muted" ? "rgba(148, 163, 184, 0.16)" : "rgba(224, 242, 254, 0.52)",
      },
    ];

    ctx.globalCompositeOperation = "screen";
    for (const c of clouds) {
      const g = ctx.createRadialGradient(cx + c.ox, cy + c.oy, 0, cx + c.ox, cy + c.oy, c.r);
      g.addColorStop(0, c.color);
      g.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(cx + c.ox, cy + c.oy, c.r, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.globalCompositeOperation = "source-over";
    const highlight = ctx.createRadialGradient(
      cx - baseR * 0.34,
      cy - baseR * 0.38,
      baseR * 0.04,
      cx - baseR * 0.28,
      cy - baseR * 0.32,
      baseR * 0.58
    );
    highlight.addColorStop(0, "rgba(255, 255, 255, 0.52)");
    highlight.addColorStop(0.5, "rgba(186, 230, 253, 0.14)");
    highlight.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = highlight;
    ctx.beginPath();
    ctx.arc(cx - baseR * 0.24, cy - baseR * 0.26, baseR * 0.65, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();

    ctx.save();
    ctx.strokeStyle =
      this.state === "muted"
        ? "rgba(148, 163, 184, 0.25)"
        : `rgba(186, 230, 253, ${0.32 + this.energy * 0.38})`;
    ctx.lineWidth = Math.max(1.5, w * 0.004);
    ctx.beginPath();
    for (let i = 0; i <= points; i += 1) {
      const angle = (i / points) * Math.PI * 2;
      const n1 = Math.sin(angle * 3 + this.phase * 1.3);
      const n2 = Math.cos(angle * 5 - this.phase * 1.9) * 0.55;
      const n3 = Math.sin(angle * 7 + this.phase * 2.6) * 0.25;
      const r = baseR + wobbleAmp * (n1 + n2 + n3) * 0.55;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();
    ctx.restore();
  }
}

class VoiceClient {
  constructor() {
    this.orbCanvas = document.getElementById("orbCanvas");
    this.statusLabel = document.getElementById("statusLabel");
    this.textForm = document.getElementById("textForm");
    this.textInput = document.getElementById("textInput");
    this.sendBtn = document.getElementById("sendBtn");

    this.voiceBtn = document.getElementById("voiceBtn");
    this.voiceBtnLabel = document.getElementById("voiceBtnLabel");
    this.voiceLangBadge = document.getElementById("voiceLangBadge");
    this.langFaBtn = document.getElementById("langFaBtn");
    this.langEnBtn = document.getElementById("langEnBtn");
    this.voiceModal = document.getElementById("voiceModal");
    this.voiceBackdrop = document.getElementById("voiceBackdrop");
    this.closeVoiceBtn = document.getElementById("closeVoiceBtn");
    this.modelTabs = document.getElementById("modelTabs");
    this.modelSubtitle = document.getElementById("modelSubtitle");
    this.modelSizeBadge = document.getElementById("modelSizeBadge");
    this.modelInstalledBadge = document.getElementById("modelInstalledBadge");
    this.modelCardLink = document.getElementById("modelCardLink");
    this.voiceDownloadBanner = document.getElementById("voiceDownloadBanner");
    this.voiceDownloadTitle = document.getElementById("voiceDownloadTitle");
    this.voiceDownloadDesc = document.getElementById("voiceDownloadDesc");
    this.voiceDownloadBtn = document.getElementById("voiceDownloadBtn");
    this.voiceDownloadPill = document.getElementById("voiceDownloadPill");
    this.voiceDownloadProgressWrap = document.getElementById("voiceDownloadProgressWrap");
    this.voiceDownloadProgressFill = document.getElementById("voiceDownloadProgressFill");
    this.voiceDownloadPercent = document.getElementById("voiceDownloadPercent");
    this.asrMissingBanner = document.getElementById("asrMissingBanner");
    this.asrMissingTitle = document.getElementById("asrMissingTitle");
    this.asrMissingDesc = document.getElementById("asrMissingDesc");
    this.asrMissingDownloadBtn = document.getElementById("asrMissingDownloadBtn");
    this.asrMissingProgressWrap = document.getElementById("asrMissingProgressWrap");
    this.asrMissingProgressFill = document.getElementById("asrMissingProgressFill");
    this.asrMissingPercent = document.getElementById("asrMissingPercent");
    this.voiceGrid = document.getElementById("voiceGrid");
    this.sampleAudio = document.getElementById("sampleAudio");

    this.setupModal = document.getElementById("setupModal");
    this.setupBackdrop = document.getElementById("setupBackdrop");
    this.closeSetupBtn = document.getElementById("closeSetupBtn");
    this.setupSubmitBtn = document.getElementById("setupSubmitBtn");
    this.setupStatusText = document.getElementById("setupStatusText");

    this.toolStatusPill = document.getElementById("toolStatusPill");
    this.toolStatusText = document.getElementById("toolStatusText");
    this.approvalBanner = document.getElementById("approvalBanner");
    this.approvalCommand = document.getElementById("approvalCommand");
    this.approvalReason = document.getElementById("approvalReason");
    this.approveBtn = document.getElementById("approveBtn");
    this.denyBtn = document.getElementById("denyBtn");

    this.settingsBtn = document.getElementById("settingsBtn");
    this.llmBtnLabel = document.getElementById("llmBtnLabel");
    this.settingsModal = document.getElementById("settingsModal");
    this.settingsBackdrop = document.getElementById("settingsBackdrop");
    this.closeSettingsBtn = document.getElementById("closeSettingsBtn");
    this.saveSettingsBtn = document.getElementById("saveSettingsBtn");
    this.settingsSaveStatus = document.getElementById("settingsSaveStatus");

    this.logBtn = document.getElementById("logBtn");
    this.connectBtn = document.getElementById("connectBtn");
    this.muteBtn = document.getElementById("muteBtn");
    this.muteLabel = document.getElementById("muteLabel");
    this.micOnIcon = document.getElementById("micOnIcon");
    this.micOffIcon = document.getElementById("micOffIcon");
    this.disconnectBtn = document.getElementById("disconnectBtn");
    this.logDrawer = document.getElementById("logDrawer");
    this.logEntries = document.getElementById("logEntries");
    this.logBadge = document.getElementById("logBadge");
    this.clearLogBtn = document.getElementById("clearLogBtn");
    this.closeLogBtn = document.getElementById("closeLogBtn");
    this.remoteAudio = document.getElementById("remoteAudio");

    this.orb = new OrbRenderer(this.orbCanvas);
    this.orb.start();

    this.pc = null;
    this.dc = null;
    this.pcId = null;
    this.pendingCandidates = [];
    this.localStream = null;
    this.audioCtx = null;
    this.pingTimer = null;
    this.muted = false;
    this.connected = false;
    this.seenBotSegments = new Set();
    this.lastUserInputText = "";
    this.lastUserInputAt = 0;

    this.catalog = [];
    this.modelsStatus = { asr: [], tts: [], any_downloading: false, setup_completed: true, running_in_docker: false };
    this.runningInDocker = false;
    this.modelPollTimer = null;
    this.setupLanguageMode = "fa";
    this.activeLanguage = "fa";
    this.activeModelId = "ava-82m";
    this.activeVoiceId = "ava";
    this.viewedModelId = "ava-82m";
    this.loadingSampleKey = null;
    this.playingSampleKey = null;

    this.settingsData = null;
    this.activeProvider = "local";
    this.mcpServers = [];
    this.pendingApproval = null;
    this.clearLocalKey = false;
    this.clearCustomKey = false;

    this._bindEvents();
    this._setUiState("idle");
    this._loadTtsCatalog();
    this._loadModelsStatus({ autoOpenSetup: true });
    this._loadSettings();
  }

  _bindEvents() {
    this.connectBtn.addEventListener("click", () => this.connect());
    this.disconnectBtn.addEventListener("click", () => this.disconnect());
    this.muteBtn.addEventListener("click", () => this.toggleMute());

    this.textForm.addEventListener("submit", (e) => {
      e.preventDefault();
      this.sendText();
    });

    this.voiceBtn.addEventListener("click", () => this.toggleVoiceModal());
    this.closeVoiceBtn.addEventListener("click", () => this.toggleVoiceModal(false));
    this.voiceBackdrop.addEventListener("click", () => this.toggleVoiceModal(false));
    if (this.langFaBtn) {
      this.langFaBtn.addEventListener("click", () => this.setLanguage("fa"));
    }
    if (this.langEnBtn) {
      this.langEnBtn.addEventListener("click", () => this.setLanguage("en"));
    }

    this.sampleAudio.addEventListener("ended", () => {
      this.playingSampleKey = null;
      this.loadingSampleKey = null;
      this._renderVoiceGrid();
    });
    this.sampleAudio.addEventListener("error", () => {
      this.playingSampleKey = null;
      this.loadingSampleKey = null;
      this._renderVoiceGrid();
    });

    this.logBtn.addEventListener("click", () => this.toggleLogDrawer());
    this.closeLogBtn.addEventListener("click", () => this.toggleLogDrawer(false));
    this.clearLogBtn.addEventListener("click", () => {
      this.logEntries.innerHTML = "";
    });

    this._bindSettingsEvents();
    this._bindSetupEvents();

    if (this.voiceDownloadBtn) {
      this.voiceDownloadBtn.addEventListener("click", () => {
        if (this.viewedModelId) {
          this._triggerDownload([], [this.viewedModelId]);
        }
      });
    }
    if (this.asrMissingDownloadBtn) {
      this.asrMissingDownloadBtn.addEventListener("click", () => {
        const targetId = this.asrMissingDownloadBtn.dataset.asrId;
        if (targetId) {
          this._triggerDownload([targetId], []);
        }
      });
    }

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (this.setupModal && !this.setupModal.hidden) this.toggleSetupModal(false);
        if (!this.voiceModal.hidden) this.toggleVoiceModal(false);
        if (!this.settingsModal.hidden) this.toggleSettingsModal(false);
        if (this.logDrawer.classList.contains("is-open")) this.toggleLogDrawer(false);
      }
    });
  }

  async _loadTtsCatalog() {
    try {
      const resp = await fetch("/api/tts/models");
      if (!resp.ok) return;
      const data = await resp.json();
      this.catalog = data.models || [];
      this.activeLanguage = data.language === "en" ? "en" : "fa";
      this.activeModelId = data.active_model || (this.activeLanguage === "en" ? "kokoro-82m" : "ava-82m");
      this.activeVoiceId = data.active_voice || (this.activeLanguage === "en" ? "af_heart" : "ava");

      const visible = this._visibleModels();
      if (!visible.some((m) => m.id === this.activeModelId) && visible.length) {
        this.viewedModelId = visible[0].id;
      } else {
        this.viewedModelId = this.activeModelId;
      }
      this._syncLanguageUi();
    } catch (err) {
      console.warn("Failed to load TTS catalog:", err);
    }
  }

  _voiceMatchesLanguage(voice, lang) {
    const tag = String(voice?.language || "").toUpperCase();
    return lang === "en" ? tag.includes("EN") : tag.includes("FA");
  }

  _visibleModels() {
    const filtered = this.catalog.filter(
      (m) => !Array.isArray(m.languages) || m.languages.includes(this.activeLanguage)
    );
    return filtered.length ? filtered : this.catalog;
  }

  _visibleVoices(model) {
    if (!model || !Array.isArray(model.voices)) return [];
    const filtered = model.voices.filter((v) =>
      this._voiceMatchesLanguage(v, this.activeLanguage)
    );
    return filtered.length ? filtered : model.voices;
  }

  _syncLanguageUi() {
    const isEn = this.activeLanguage === "en";
    document.documentElement.lang = this.activeLanguage;
    if (this.langFaBtn) {
      this.langFaBtn.classList.toggle("is-active", !isEn);
      this.langFaBtn.setAttribute("aria-pressed", String(!isEn));
    }
    if (this.langEnBtn) {
      this.langEnBtn.classList.toggle("is-active", isEn);
      this.langEnBtn.setAttribute("aria-pressed", String(isEn));
    }
    if (this.voiceLangBadge) {
      this.voiceLangBadge.textContent = isEn ? "EN" : "FA";
    }
    this.textInput.placeholder = isEn ? "Type a message..." : "پیام بنویسید...";

    const visible = this._visibleModels();
    if (!visible.some((m) => m.id === this.viewedModelId) && visible.length) {
      this.viewedModelId = visible[0].id;
    }
    this._updateVoiceButtonLabel();
    this._renderModelTabs();
    this._renderAsrMissingBanner();
    this._renderVoiceGrid();
  }

  _renderAsrMissingBanner() {
    if (!this.asrMissingBanner) return;
    const asrList = this.modelsStatus?.asr || [];
    const target = asrList.find((m) => m.language === this.activeLanguage);
    if (!target || target.installed) {
      this.asrMissingBanner.hidden = true;
      return;
    }
    const dl = target.download || {};
    const isBusy = dl.state === "queued" || dl.state === "downloading";
    const pct = Number(dl.percent || 0);
    this.asrMissingBanner.hidden = false;
    this.asrMissingTitle.textContent = `${target.name} ASR not downloaded (${target.size_label || ""})`;
    this.asrMissingDesc.textContent = isBusy
      ? (dl.message || "Downloading speech recognition weights…")
      : `Download ${target.name} to enable ${this.activeLanguage.toUpperCase()} voice input (or check Settings -> ASR Models).`;
    this.asrMissingDownloadBtn.dataset.asrId = target.id;
    this.asrMissingDownloadBtn.disabled = isBusy;
    this.asrMissingDownloadBtn.textContent = isBusy ? `Downloading ${pct}%` : `Download ${target.name}`;
    if (this.asrMissingProgressWrap) {
      this.asrMissingProgressWrap.hidden = !isBusy;
      this.asrMissingProgressFill.style.width = `${pct}%`;
      this.asrMissingPercent.textContent = `${pct}% · ${dl.message || "Downloading…"}`;
    }
  }

  async setLanguage(lang) {
    const target = lang === "en" ? "en" : "fa";
    if (target === this.activeLanguage) return;
    try {
      const resp = await fetch("/api/language", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language: target }),
      });
      if (!resp.ok) {
        throw new Error(`Language switch failed (${resp.status})`);
      }
      const data = await resp.json();
      this.activeLanguage = data.language === "en" ? "en" : "fa";
      this.activeModelId = data.active_model;
      this.activeVoiceId = data.active_voice;
      this.viewedModelId = data.active_model;
      this._syncLanguageUi();
      const note = this.connected ? " — reconnect to apply new ASR & prompt" : "";
      this.addLog(
        "system",
        `Language switched to ${this.activeLanguage === "en" ? "English (Niagara ASR + Kokoro-82M)" : "Persian (Shenava ASR + Ava)"}${note}`
      );
    } catch (err) {
      this.addLog("error", `Failed to switch language: ${err.message || err}`);
    }
  }

  _findModel(modelId) {
    return this.catalog.find((m) => m.id === modelId) || null;
  }

  _findVoice(modelId, voiceId) {
    const model = this._findModel(modelId);
    if (!model) return null;
    return model.voices.find((v) => v.id === voiceId) || null;
  }

  _updateVoiceButtonLabel() {
    const voice = this._findVoice(this.activeModelId, this.activeVoiceId);
    this.voiceBtnLabel.textContent = voice ? voice.name : "Voice";
  }

  toggleVoiceModal(forceOpen) {
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : this.voiceModal.hidden;
    this.voiceModal.hidden = !willOpen;
    this.voiceBackdrop.hidden = !willOpen;
    this.voiceBtn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      const visible = this._visibleModels();
      this.viewedModelId = visible.some((m) => m.id === this.activeModelId)
        ? this.activeModelId
        : (visible[0]?.id || this.activeModelId);
      this._renderModelTabs();
      this._renderAsrMissingBanner();
      this._renderVoiceGrid();
    } else {
      this._stopSampleAudio();
    }
  }

  _renderModelTabs() {
    this.modelTabs.innerHTML = "";
    for (const model of this._visibleModels()) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      const isActive = model.id === this.viewedModelId;
      btn.className = `model-tab${isActive ? " is-active" : ""}`;
      btn.setAttribute("aria-selected", String(isActive));

      const nameEl = document.createElement("span");
      nameEl.className = "model-tab-name";
      nameEl.textContent = `${model.installed === false ? "↓ " : ""}${model.short_name}`;

      const metaEl = document.createElement("span");
      metaEl.className = "model-tab-meta";
      metaEl.textContent = model.params_label;

      btn.append(nameEl, metaEl);
      btn.addEventListener("click", () => {
        this.viewedModelId = model.id;
        this._renderModelTabs();
        this._renderVoiceGrid();
      });
      this.modelTabs.appendChild(btn);
    }

    const viewed = this._findModel(this.viewedModelId);
    if (viewed) {
      this.modelSubtitle.textContent = viewed.description;
      if (this.modelSizeBadge) {
        this.modelSizeBadge.textContent = viewed.size_label || viewed.params_label;
      }
      if (this.modelCardLink) {
        this.modelCardLink.href = viewed.model_card_url || "#";
        this.modelCardLink.hidden = !viewed.model_card_url;
      }
      const dl = viewed.download || {};
      const installed = viewed.installed !== false;
      const isBusy = dl.state === "queued" || dl.state === "downloading";
      const pct = Number(dl.percent || 0);
      if (this.modelInstalledBadge) {
        if (isBusy) {
          this._setPill(this.modelInstalledBadge, "neutral", `${pct}% · Downloading`);
        } else if (installed) {
          this._setPill(this.modelInstalledBadge, "ok", "Downloaded");
        } else if (dl.state === "error") {
          this._setPill(this.modelInstalledBadge, "err", dl.error || "Download failed");
        } else {
          this._setPill(this.modelInstalledBadge, "neutral", "Not downloaded");
        }
      }
      if (this.voiceDownloadBanner) {
        this.voiceDownloadBanner.hidden = installed;
        if (!installed) {
          this.voiceDownloadTitle.textContent = `${viewed.name} (${viewed.size_label || "download"})`;
          this.voiceDownloadDesc.textContent = isBusy
            ? (dl.message || "Downloading model weights…")
            : "Download this model to unlock voice previews and live synthesis.";
          this.voiceDownloadBtn.disabled = isBusy;
          this.voiceDownloadBtn.textContent = isBusy ? `Downloading ${pct}%` : `Download ${viewed.short_name}`;
          if (this.voiceDownloadProgressWrap) {
            this.voiceDownloadProgressWrap.hidden = !isBusy;
            this.voiceDownloadProgressFill.style.width = `${pct}%`;
            this.voiceDownloadPercent.textContent = `${pct}% · ${dl.message || "Downloading…"}`;
          }
          if (dl.state === "error") {
            this.voiceDownloadPill.hidden = false;
            this._setPill(this.voiceDownloadPill, "err", dl.error || "Failed");
          } else {
            this.voiceDownloadPill.hidden = true;
          }
        }
      }
    }
  }

  _renderVoiceGrid() {
    const model = this._findModel(this.viewedModelId);
    this.voiceGrid.innerHTML = "";
    if (!model) return;
    const isInstalled = model.installed !== false;

    for (const voice of this._visibleVoices(model)) {
      const key = `${model.id}::${voice.id}`;
      const isSelected = model.id === this.activeModelId && voice.id === this.activeVoiceId;
      const isLoading = this.loadingSampleKey === key;
      const isPlaying = this.playingSampleKey === key;

      const card = document.createElement("button");
      card.type = "button";
      card.role = "listitem";
      card.className = `voice-card${isSelected ? " is-selected" : ""}${isPlaying ? " is-playing" : ""}${!isInstalled ? " is-locked" : ""}`;
      card.style.setProperty("--voice-accent", voice.accent_color || "#38bdf8");
      if (!isInstalled) {
        card.disabled = true;
      }

      const swatch = document.createElement("span");
      swatch.className = "voice-orb-swatch";
      swatch.setAttribute("aria-hidden", "true");

      const info = document.createElement("div");
      info.className = "voice-info";

      const titleRow = document.createElement("div");
      titleRow.className = "voice-title-row";

      const nameEl = document.createElement("span");
      nameEl.className = "voice-name";
      nameEl.textContent = voice.name;

      const genderPill = document.createElement("span");
      genderPill.className = `voice-pill voice-pill--${voice.gender.toLowerCase()}`;
      genderPill.textContent = voice.gender;

      const langPill = document.createElement("span");
      langPill.className = "voice-pill";
      langPill.textContent = voice.language;

      titleRow.append(nameEl, genderPill, langPill);

      const descEl = document.createElement("div");
      descEl.className = "voice-desc";
      descEl.textContent = voice.description;

      info.append(titleRow, descEl);

      const statusIcon = document.createElement("span");
      statusIcon.className = "voice-status-icon";
      if (isLoading) {
        statusIcon.innerHTML = '<span class="sample-spinner" aria-label="Loading sample"></span>';
      } else if (isPlaying) {
        statusIcon.innerHTML =
          '<span class="eq-bars" aria-label="Playing sample"><span></span><span></span><span></span></span>';
      } else if (isSelected) {
        statusIcon.innerHTML =
          '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
      }

      card.append(swatch, info, statusIcon);
      card.addEventListener("click", () => this._selectAndPreviewVoice(model, voice));
      this.voiceGrid.appendChild(card);
    }
  }

  _stopSampleAudio() {
    this.sampleAudio.pause();
    this.sampleAudio.currentTime = 0;
    this.playingSampleKey = null;
    this.loadingSampleKey = null;
  }

  async _selectAndPreviewVoice(model, voice) {
    const key = `${model.id}::${voice.id}`;
    this._stopSampleAudio();
    this.loadingSampleKey = key;
    this.activeModelId = model.id;
    this.activeVoiceId = voice.id;
    this._updateVoiceButtonLabel();
    this._renderVoiceGrid();

    try {
      const existing = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") || {};
      existing[this.activeLanguage] = { model: model.id, voice: voice.id };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(existing));
    } catch {
      // ignore storage errors
    }

    // Activate on server (updates both live sessions and future connections)
    fetch("/api/tts/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: model.id, voice: voice.id }),
    })
      .then((res) => {
        if (res.ok) {
          this.addLog("system", `Voice set to ${model.short_name} · ${voice.name} (${voice.gender})`);
        }
      })
      .catch(() => {});

    // Play voice sample
    try {
      this.sampleAudio.src = voice.sample_url;
      await this.sampleAudio.play();
      if (this.loadingSampleKey === key) {
        this.loadingSampleKey = null;
        this.playingSampleKey = key;
        this._renderVoiceGrid();
      }
    } catch (err) {
      this.loadingSampleKey = null;
      this.playingSampleKey = null;
      this._renderVoiceGrid();
      this.addLog("error", `Sample playback failed: ${err.message || err}`);
    }
  }

  _setUiState(state) {
    this.orb.setState(state);
    this.statusLabel.textContent = STATE_LABELS[state] || state;
  }

  _setControlsConnected(isConnected) {
    this.connected = isConnected;
    this.connectBtn.disabled = isConnected;
    this.disconnectBtn.disabled = !isConnected;
    this.muteBtn.disabled = !isConnected;
    this.textInput.disabled = !isConnected;
    this.sendBtn.disabled = !isConnected;
  }

  toggleLogDrawer(forceOpen) {
    const willOpen =
      typeof forceOpen === "boolean"
        ? forceOpen
        : !this.logDrawer.classList.contains("is-open");
    this.logDrawer.classList.toggle("is-open", willOpen);
    this.logDrawer.setAttribute("aria-hidden", String(!willOpen));
    this.logBtn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      this.logBadge.hidden = true;
    }
  }

  addLog(role, text) {
    const item = document.createElement("div");
    item.className = `log-item log-item--${role}`;

    const meta = document.createElement("div");
    meta.className = "log-meta";
    const who = document.createElement("span");
    who.textContent =
      role === "user"
        ? "You"
        : role === "assistant"
          ? "Assistant"
          : role === "error"
            ? "Error"
            : "System";
    const time = document.createElement("span");
    time.textContent = new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    meta.append(who, time);

    const body = document.createElement("div");
    body.className = "log-text";
    body.setAttribute("dir", "auto");
    body.textContent = text;

    item.append(meta, body);
    this.logEntries.appendChild(item);
    this.logEntries.scrollTop = this.logEntries.scrollHeight;

    if (!this.logDrawer.classList.contains("is-open")) {
      this.logBadge.hidden = false;
    }
  }

  async connect() {
    if (this.connected || this.pc) return;
    this._stopSampleAudio();
    this.connectBtn.disabled = true;
    this._setUiState("connecting");
    this.addLog("system", "Connecting to Persian Live Voice…");

    try {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume();
      }

      this.localStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      const micSource = this.audioCtx.createMediaStreamSource(this.localStream);
      const micAnalyser = this.audioCtx.createAnalyser();
      micAnalyser.fftSize = 256;
      micAnalyser.smoothingTimeConstant = 0.72;
      micSource.connect(micAnalyser);

      const botAnalyser = this.audioCtx.createAnalyser();
      botAnalyser.fftSize = 256;
      botAnalyser.smoothingTimeConstant = 0.72;
      this.orb.setAnalysers(micAnalyser, botAnalyser);

      this.pc = new RTCPeerConnection({
        iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
      });
      this.pcId = null;
      this.pendingCandidates = [];
      this.seenBotSegments.clear();

      for (const track of this.localStream.getTracks()) {
        this.pc.addTrack(track, this.localStream);
      }

      this.pc.ontrack = (event) => {
        const stream = event.streams[0] || new MediaStream([event.track]);
        this.remoteAudio.srcObject = stream;
        this.remoteAudio.play().catch(() => {});

        try {
          const remoteSource = this.audioCtx.createMediaStreamSource(stream);
          remoteSource.connect(botAnalyser);
        } catch (err) {
          console.warn("Unable to attach remote audio analyser:", err);
        }
      };

      this.pc.onicecandidate = (event) => {
        if (!event.candidate) return;
        const candidatePayload = {
          candidate: event.candidate.candidate,
          sdp_mid: event.candidate.sdpMid ?? "0",
          sdp_mline_index: event.candidate.sdpMLineIndex ?? 0,
        };
        if (this.pcId) {
          this._sendIceCandidates([candidatePayload]);
        } else {
          this.pendingCandidates.push(candidatePayload);
        }
      };

      this.pc.onconnectionstatechange = () => {
        if (!this.pc) return;
        const state = this.pc.connectionState;
        if (state === "failed" || state === "closed" || state === "disconnected") {
          this.addLog("system", `WebRTC connection ${state}`);
          this.disconnect({ notifyBot: false });
        }
      };

      this.dc = this.pc.createDataChannel("chat", { ordered: true });
      this._attachDataChannel(this.dc);

      const offer = await this.pc.createOffer();
      await this.pc.setLocalDescription(offer);

      const resp = await fetch("/api/offer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: offer.sdp,
          type: offer.type,
          request_data: {
            language: this.activeLanguage,
            tts_model: this.activeModelId,
            tts_voice: this.activeVoiceId,
          },
        }),
      });

      if (!resp.ok) {
        let detail = `Offer failed (${resp.status})`;
        try {
          const errJson = await resp.json();
          if (errJson && errJson.detail) detail = errJson.detail;
        } catch {
          // ignore
        }
        if (resp.status === 409) {
          if (String(detail).includes("ASR")) {
            this.openSettingsTab("asr");
          } else {
            this.openSettingsTab("tts");
          }
        }
        throw new Error(detail);
      }

      const answer = await resp.json();
      this.pcId = answer.pc_id;
      await this.pc.setRemoteDescription({ sdp: answer.sdp, type: answer.type });

      if (this.pendingCandidates.length > 0) {
        const queued = this.pendingCandidates.splice(0);
        await this._sendIceCandidates(queued);
      }
    } catch (err) {
      this.addLog("error", `Connection error: ${err.message || err}`);
      await this.disconnect({ notifyBot: false });
    }
  }

  async _sendIceCandidates(candidates) {
    if (!this.pcId || !candidates.length) return;
    try {
      await fetch("/api/offer", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pc_id: this.pcId,
          candidates,
        }),
      });
    } catch (err) {
      console.warn("ICE patch failed:", err);
    }
  }

  _attachDataChannel(channel) {
    channel.onopen = () => {
      this._setControlsConnected(true);
      this.muted = false;
      this._syncMuteUi();

      this._sendRaw({
        type: "signalling",
        message: { type: "trackStatus", receiver_index: 0, enabled: true },
      });

      this._sendRaw({
        label: "rtvi-ai",
        type: "client-ready",
        id: "client-ready-1",
        data: {
          version: RTVI_VERSION,
          about: { library: "persian-live-ui" },
        },
      });

      this.pingTimer = setInterval(() => {
        if (this.dc && this.dc.readyState === "open") {
          this.dc.send(`ping-${Date.now()}`);
        }
      }, 2000);
    };

    channel.onmessage = (event) => {
      if (typeof event.data !== "string") return;
      try {
        const msg = JSON.parse(event.data);
        this._handleServerMessage(msg);
      } catch {
        // Ignore non-JSON control messages
      }
    };

    channel.onclose = () => {
      if (this.connected) {
        this.disconnect({ notifyBot: false });
      }
    };
  }

  _sendRaw(payload) {
    if (this.dc && this.dc.readyState === "open") {
      this.dc.send(JSON.stringify(payload));
    }
  }

  _handleServerMessage(msg) {
    if (msg.label !== "rtvi-ai") return;
    const data = msg.data || {};

    switch (msg.type) {
      case "bot-ready":
        this._setUiState(this.muted ? "muted" : "listening");
        this.addLog("system", "Connected — ready for voice or text");
        break;

      case "user-started-speaking":
      case "vad-user-started-speaking":
        if (!this.muted) this._setUiState("listening");
        break;

      case "bot-llm-started":
        this._setUiState("thinking");
        break;

      case "bot-started-speaking":
      case "bot-tts-started":
        this._setUiState("speaking");
        break;

      case "bot-stopped-speaking":
      case "bot-tts-stopped":
        this._setUiState(this.muted ? "muted" : "listening");
        break;

      case "user-input":
        if (data.final && data.text && data.input_type !== "chat") {
          this.lastUserInputText = data.text.trim();
          this.lastUserInputAt = Date.now();
          this.addLog("user", this.lastUserInputText);
        }
        break;

      case "user-transcription":
        if (data.final && data.text) {
          const txt = data.text.trim();
          const isDup =
            txt === this.lastUserInputText && Date.now() - this.lastUserInputAt < 1500;
          if (!isDup) {
            this.addLog("user", txt);
          }
        }
        break;

      case "bot-output": {
        const txt = (data.text || "").trim();
        if (!txt) break;
        const segKey =
          data.segment_id != null ? `seg-${data.segment_id}` : `txt-${txt}`;
        if (
          (data.spoken_status === undefined || data.spoken_status === "new") &&
          !this.seenBotSegments.has(segKey)
        ) {
          this.seenBotSegments.add(segKey);
          this.addLog("assistant", txt);
        }
        break;
      }

      case "error":
      case "error-response":
        this.addLog("error", data.error || JSON.stringify(data));
        break;

      case "server-message":
        this._handleCustomServerMessage(data);
        break;

      default:
        break;
    }
  }

  _handleCustomServerMessage(data) {
    if (!data || typeof data !== "object") return;
    if (data.kind === "tool_activity") {
      if (data.phase === "start") {
        this._setUiState("working");
        this.toolStatusText.textContent = data.summary || `Running ${data.tool}…`;
        this.toolStatusPill.hidden = false;
      } else {
        this.toolStatusPill.hidden = true;
        if (this.connected) {
          this._setUiState("thinking");
        }
        this._addToolLogCard(data);
      }
    } else if (data.kind === "approval_request" && data.approval) {
      this.pendingApproval = data.approval;
      this.approvalCommand.textContent = data.approval.command || data.approval.tool;
      this.approvalReason.textContent = data.approval.reason || "";
      this.approvalBanner.hidden = false;
      this.addLog("system", `Approval requested for: ${data.approval.command}`);
    } else if (data.kind === "agy_usage") {
      const dur = data.duration_seconds != null ? `${Number(data.duration_seconds).toFixed(1)}s` : "";
      const tok = data.usage && data.usage.total_tokens ? `${data.usage.total_tokens} tok` : "";
      const info = [dur, tok].filter(Boolean).join(" · ");
      if (info) {
        this.addLog("system", `AGY turn completed (${info})`);
      }
    } else if (data.kind === "cli_usage") {
      const label = data.provider === "claude" ? "Claude Code" : data.provider === "codex" ? "Codex" : "CLI";
      const dur = data.duration_seconds != null ? `${Number(data.duration_seconds).toFixed(1)}s` : "";
      const info = [dur].filter(Boolean).join(" · ");
      this.addLog("system", `${label} turn completed${info ? ` (${info})` : ""}`);
    }
  }

  _addToolLogCard(data) {
    const item = document.createElement("div");
    item.className = `log-item${data.phase === "error" ? " log-item--error" : ""}`;

    const details = document.createElement("details");
    details.className = "tool-log-card";

    const summary = document.createElement("summary");
    const dur = data.duration_ms != null ? ` · ${data.duration_ms}ms` : "";
    summary.textContent = `${data.phase === "error" ? "⚠" : "⚙"} ${data.tool || "tool"} — ${data.summary || ""}${dur}`;

    const pre = document.createElement("pre");
    pre.className = "tool-log-preview";
    pre.setAttribute("dir", "auto");
    pre.textContent = data.output_preview || "(no output)";

    details.append(summary, pre);
    item.appendChild(details);
    this.logEntries.appendChild(item);
    this.logEntries.scrollTop = this.logEntries.scrollHeight;
    if (!this.logDrawer.classList.contains("is-open")) {
      this.logBadge.hidden = false;
    }
  }

  _bindSettingsEvents() {
    this.settingsBtn.addEventListener("click", () => this.toggleSettingsModal());
    this.closeSettingsBtn.addEventListener("click", () => this.toggleSettingsModal(false));
    this.settingsBackdrop.addEventListener("click", () => this.toggleSettingsModal(false));

    for (const tabBtn of document.querySelectorAll(".settings-tab")) {
      tabBtn.addEventListener("click", () => this.openSettingsTab(tabBtn.dataset.settingsTab, { openModal: false }));
    }

    for (const pBtn of document.querySelectorAll(".provider-pill")) {
      pBtn.addEventListener("click", () => {
        this.activeProvider = pBtn.dataset.provider;
        this._syncProviderPanels();
      });
    }

    document.getElementById("clearLocalKeyBtn").addEventListener("click", () => {
      this.clearLocalKey = true;
      document.getElementById("localApiKey").value = "";
      document.getElementById("localKeyHint").textContent = "(will clear on save)";
    });
    document.getElementById("clearCustomKeyBtn").addEventListener("click", () => {
      this.clearCustomKey = true;
      document.getElementById("customApiKey").value = "";
      document.getElementById("customKeyHint").textContent = "(will clear on save)";
    });

    document.getElementById("checkLocalBtn").addEventListener("click", () => this._checkOpenAiProfile("local"));
    document.getElementById("checkCustomBtn").addEventListener("click", () => this._checkOpenAiProfile("custom"));
    document.getElementById("checkAgyBtn").addEventListener("click", () => this._checkAgyAuth());
    document.getElementById("checkClaudeBtn").addEventListener("click", () => this._checkCliAuth("claude"));
    document.getElementById("checkCodexBtn").addEventListener("click", () => this._checkCliAuth("codex"));
    document.getElementById("openSetupWizardBtn").addEventListener("click", () => {
      this.toggleSettingsModal(false);
      this.toggleSetupModal(true);
    });
    const openFromTts = document.getElementById("openSetupWizardFromTtsBtn");
    if (openFromTts) {
      openFromTts.addEventListener("click", () => {
        this.toggleSettingsModal(false);
        this.toggleSetupModal(true);
      });
    }

    const transportSel = document.getElementById("mcpNewTransport");
    const syncTransportFields = () => {
      const isStdio = transportSel.value === "stdio";
      document.getElementById("mcpUrlRow").hidden = isStdio;
      document.getElementById("mcpHeadersRow").hidden = isStdio;
      document.getElementById("mcpCmdRow").hidden = !isStdio;
      document.getElementById("mcpArgsRow").hidden = !isStdio;
      document.getElementById("mcpEnvRow").hidden = !isStdio;
    };
    transportSel.addEventListener("change", syncTransportFields);
    syncTransportFields();

    document.getElementById("presetNeuralSearchBtn").addEventListener("click", () => {
      transportSel.value = "http";
      syncTransportFields();
      document.getElementById("mcpNewName").value = "siftdog";
      document.getElementById("mcpNewUrl").value = "http://127.0.0.1:8000/mcp";
      document.getElementById("mcpNewHeaders").value = "";
    });
    document.getElementById("presetDuckDuckGoBtn").addEventListener("click", () => {
      transportSel.value = "stdio";
      syncTransportFields();
      document.getElementById("mcpNewName").value = "ddg-search";
      document.getElementById("mcpNewCommand").value = "uvx";
      document.getElementById("mcpNewArgs").value = "duckduckgo-mcp-server";
      document.getElementById("mcpNewEnv").value = "";
    });

    document.getElementById("mcpAddBtn").addEventListener("click", () => this._addMcpFromDraft());
    document.getElementById("mcpTestDraftBtn").addEventListener("click", () => this._testDraftMcp());
    this.saveSettingsBtn.addEventListener("click", () => this._saveSettings());

    this.approveBtn.addEventListener("click", () => this._resolvePendingApproval(true));
    this.denyBtn.addEventListener("click", () => this._resolvePendingApproval(false));
  }

  async _resolvePendingApproval(approved) {
    if (!this.pendingApproval) return;
    const id = this.pendingApproval.id;
    this.approvalBanner.hidden = true;
    this.pendingApproval = null;
    try {
      await fetch(`/api/approvals/${encodeURIComponent(id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved }),
      });
      this.addLog("system", `Command ${approved ? "approved" : "denied"}`);
    } catch (err) {
      this.addLog("error", `Approval request failed: ${err.message || err}`);
    }
  }

  openSettingsTab(target, { openModal = true } = {}) {
    if (openModal && this.settingsModal.hidden) {
      this.toggleSettingsModal(true);
    }
    for (const b of document.querySelectorAll(".settings-tab")) {
      const active = b.dataset.settingsTab === target;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
    }
    for (const panel of document.querySelectorAll(".settings-panel")) {
      panel.hidden = panel.dataset.settingsPanel !== target;
    }
  }

  toggleSettingsModal(forceOpen) {
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : this.settingsModal.hidden;
    this.settingsModal.hidden = !willOpen;
    this.settingsBackdrop.hidden = !willOpen;
    this.settingsBtn.setAttribute("aria-expanded", String(willOpen));
    if (willOpen) {
      this._loadSettings();
      this._loadModelsStatus();
    }
  }

  _updateLlmBtnLabel() {
    const names = { local: "Local", custom: "Custom", agy: "AGY", claude: "Claude", codex: "Codex" };
    this.llmBtnLabel.textContent = names[this.activeProvider] || "LLM";
  }

  _syncProviderPanels() {
    for (const pBtn of document.querySelectorAll(".provider-pill[data-provider]")) {
      pBtn.classList.toggle("is-active", pBtn.dataset.provider === this.activeProvider);
    }
    document.getElementById("llmPanelLocal").hidden = this.activeProvider !== "local";
    document.getElementById("llmPanelCustom").hidden = this.activeProvider !== "custom";
    document.getElementById("llmPanelAgy").hidden = this.activeProvider !== "agy";
    document.getElementById("llmPanelClaude").hidden = this.activeProvider !== "claude";
    document.getElementById("llmPanelCodex").hidden = this.activeProvider !== "codex";
  }

  async _loadSettings() {
    try {
      const resp = await fetch("/api/settings");
      if (!resp.ok) return;
      const data = await resp.json();
      const s = data.settings || {};
      const mem = data.memory || {};
      this.settingsData = s;
      this.runningInDocker = Boolean(data.running_in_docker);
      for (const warnId of ["agyDockerWarn", "claudeDockerWarn", "codexDockerWarn"]) {
        const el = document.getElementById(warnId);
        if (el) el.hidden = !this.runningInDocker;
      }
      if (this._syncSetupProviderFields) {
        this._syncSetupProviderFields();
      }

      const llm = s.llm || {};
      this.activeProvider = llm.provider || "local";
      this._updateLlmBtnLabel();
      this._syncProviderPanels();

      const local = llm.local || {};
      document.getElementById("localBaseUrl").value = local.base_url || "";
      document.getElementById("localModel").value = local.model || "";
      document.getElementById("localApiKey").value = "";
      document.getElementById("localKeyHint").textContent = local.api_key_set
        ? `Saved (${local.api_key_masked})`
        : "Not set";
      document.getElementById("localTemp").value = local.temperature ?? 1.0;
      document.getElementById("localMaxTokens").value = local.max_tokens ?? 1024;
      this.clearLocalKey = false;

      const custom = llm.custom || {};
      document.getElementById("customBaseUrl").value = custom.base_url || "";
      document.getElementById("customModel").value = custom.model || "";
      document.getElementById("customApiKey").value = "";
      document.getElementById("customKeyHint").textContent = custom.api_key_set
        ? `Saved (${custom.api_key_masked})`
        : "Not set";
      document.getElementById("customTemp").value = custom.temperature ?? 0.7;
      document.getElementById("customMaxTokens").value = custom.max_tokens ?? 1024;
      this.clearCustomKey = false;

      const agy = llm.agy || {};
      const agySel = document.getElementById("agyModelSelect");
      if (agy.model && ![...agySel.options].some((o) => o.value === agy.model)) {
        const opt = document.createElement("option");
        opt.value = agy.model;
        opt.textContent = agy.model;
        agySel.appendChild(opt);
      }
      agySel.value = agy.model || "";
      document.getElementById("agyModeSelect").value = agy.mode || "accept-edits";
      document.getElementById("agyEffortSelect").value = agy.effort || "";
      document.getElementById("agyTimeoutSecs").value = agy.timeout_secs ?? 180;
      document.getElementById("agyWorkspaceDir").value = agy.workspace_dir || "";
      document.getElementById("agyContinueSession").checked = agy.continue_session !== false;
      document.getElementById("agySkipPermissions").checked = Boolean(agy.dangerously_skip_permissions);

      const claude = llm.claude || {};
      document.getElementById("claudeModelInput").value = claude.model || "";
      document.getElementById("claudePermissionModeSelect").value = claude.permission_mode || "acceptEdits";
      document.getElementById("claudeMaxTurns").value = claude.max_turns ?? 10;
      document.getElementById("claudeTimeoutSecs").value = claude.timeout_secs ?? 180;
      document.getElementById("claudeWorkspaceDir").value = claude.workspace_dir || "";
      document.getElementById("claudeContinueSession").checked = claude.continue_session !== false;
      document.getElementById("claudeSkipPermissions").checked = Boolean(claude.dangerously_skip_permissions);

      const codex = llm.codex || {};
      document.getElementById("codexModelInput").value = codex.model || "";
      document.getElementById("codexSandboxSelect").value = codex.sandbox || "workspace-write";
      document.getElementById("codexTimeoutSecs").value = codex.timeout_secs ?? 180;
      document.getElementById("codexWorkspaceDir").value = codex.workspace_dir || "";
      document.getElementById("codexContinueSession").checked = codex.continue_session !== false;
      document.getElementById("codexBypassSandbox").checked = Boolean(codex.dangerously_bypass_sandbox);

      this.mcpServers = Array.isArray(s.mcp_servers) ? s.mcp_servers : [];
      this._renderMcpList();

      const harness = s.harness || {};
      document.getElementById("harnessWorkspaceDir").value = harness.workspace_dir || "";
      document.getElementById("harnessEnabled").checked = harness.enabled !== false;
      document.getElementById("harnessAllowShell").checked = harness.allow_shell !== false;
      document.getElementById("harnessRequireApproval").checked = harness.require_approval_for_risky !== false;
      document.getElementById("harnessMemoryEnabled").checked = harness.memory_enabled !== false;
      document.getElementById("harnessSpokenUpdates").checked = harness.spoken_tool_updates !== false;

      document.getElementById("memoryInstructions").value = mem.instructions || "";
      document.getElementById("memoryNotes").value = mem.notes || "";
    } catch (err) {
      console.warn("Failed to load settings:", err);
    }
  }

  _setPill(el, kind, text) {
    el.className = `status-pill status-pill--${kind}`;
    el.textContent = text;
  }

  async _checkOpenAiProfile(profile) {
    const isCustom = profile === "custom";
    const statusEl = document.getElementById(isCustom ? "customCheckStatus" : "localCheckStatus");
    const baseUrl = document.getElementById(isCustom ? "customBaseUrl" : "localBaseUrl").value.trim();
    const apiKey = document.getElementById(isCustom ? "customApiKey" : "localApiKey").value.trim();
    const model = document.getElementById(isCustom ? "customModel" : "localModel").value.trim();

    this._setPill(statusEl, "neutral", "Checking…");
    try {
      const resp = await fetch("/api/llm/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile, base_url: baseUrl, api_key: apiKey, model }),
      });
      const res = await resp.json();
      if (res.ok) {
        const models = res.models || [];
        if (isCustom && models.length) {
          const dl = document.getElementById("customModelsDatalist");
          dl.innerHTML = "";
          for (const m of models) {
            const opt = document.createElement("option");
            opt.value = m;
            dl.appendChild(opt);
          }
          if (!model) {
            document.getElementById("customModel").value = models[0];
          }
        }
        const suffix = res.model_found ? " · model found" : models.length ? ` · ${models.length} models` : "";
        this._setPill(statusEl, "ok", `Connected (${res.latency_ms}ms${suffix})`);
      } else {
        this._setPill(statusEl, "err", res.error || `HTTP ${res.status_code}`);
      }
    } catch (err) {
      this._setPill(statusEl, "err", err.message || "Check failed");
    }
  }

  async _checkAgyAuth() {
    const badge = document.getElementById("agyAuthBadge");
    const quotaBox = document.getElementById("agyQuotaBox");
    this._setPill(badge, "neutral", "Checking agy…");
    try {
      const resp = await fetch("/api/llm/agy/status");
      const res = await resp.json();
      if (res.installed && res.authenticated) {
        this._setPill(badge, "ok", `Authenticated (${(res.models || []).length} models)`);
        quotaBox.hidden = !(res.quota_lines && res.quota_lines.length);
        quotaBox.textContent = (res.quota_lines || []).join("\n");

        const sel = document.getElementById("agyModelSelect");
        const prev = sel.value;
        sel.innerHTML = '<option value="">Default (CLI default)</option>';
        for (const m of res.models || []) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.label ? `${m.label} (${m.id})` : m.id;
          sel.appendChild(opt);
        }
        if (prev) sel.value = prev;
      } else {
        this._setPill(badge, "err", res.error || "Not authenticated");
        quotaBox.hidden = true;
      }
    } catch (err) {
      this._setPill(badge, "err", err.message || "AGY check failed");
    }
  }

  async _checkCliAuth(provider) {
    const isClaude = provider === "claude";
    const badge = document.getElementById(isClaude ? "claudeAuthBadge" : "codexAuthBadge");
    const label = isClaude ? "Claude" : "Codex";
    this._setPill(badge, "neutral", `Checking ${label}…`);
    try {
      const resp = await fetch(`/api/llm/${provider}/status`);
      const res = await resp.json();
      if (res.installed && res.authenticated) {
        const ver = res.version ? ` · ${res.version}` : "";
        this._setPill(badge, "ok", `Authenticated${ver}`);
      } else {
        this._setPill(badge, "err", res.error || "Not installed / not authenticated");
      }
    } catch (err) {
      this._setPill(badge, "err", err.message || `${label} check failed`);
    }
  }

  _bindSetupEvents() {
    if (!this.setupModal) return;
    this.closeSetupBtn.addEventListener("click", () => this.toggleSetupModal(false));
    this.setupBackdrop.addEventListener("click", () => this.toggleSetupModal(false));

    for (const btn of document.querySelectorAll("[data-setup-lang]")) {
      btn.addEventListener("click", () => {
        this.setupLanguageMode = btn.dataset.setupLang;
        this._syncSetupLanguageDefaults();
      });
    }

    const provSel = document.getElementById("setupProviderSelect");
    const syncSetupProviderFields = () => {
      const p = provSel.value;
      const isUrl = p === "local" || p === "custom";
      document.getElementById("setupBaseUrlRow").hidden = !isUrl;
      document.getElementById("setupApiKeyRow").hidden = !isUrl;
      document.getElementById("setupCheckApiRow").hidden = !isUrl;
      document.getElementById("setupCheckCliRow").hidden = isUrl;
      const dockerWarn = document.getElementById("setupDockerCliWarn");
      if (dockerWarn) {
        dockerWarn.hidden = isUrl || !this.runningInDocker;
      }

      const urlInput = document.getElementById("setupBaseUrl");
      if (isUrl && !urlInput.value.trim()) {
        urlInput.placeholder = p === "custom"
          ? "https://api.openai.com/v1"
          : (this.runningInDocker ? "http://host.docker.internal:8888/v1" : "http://127.0.0.1:8888/v1");
      }

      const hint = document.getElementById("setupCliHint");
      if (isUrl) {
        hint.hidden = true;
      } else if (p === "agy") {
        hint.hidden = false;
        hint.textContent = "Runs headless `agy -p`. Verify authentication with the button above or in Settings -> LLM Backend.";
      } else if (p === "claude") {
        hint.hidden = false;
        hint.textContent = "Optional headless `claude -p`. Not installed by default — bring your own Claude subscription or ANTHROPIC_API_KEY.";
      } else {
        hint.hidden = false;
        hint.textContent = "Optional headless `codex exec --json`. Not installed by default — bring your own Codex account or OPENAI_API_KEY.";
      }
    };
    this._syncSetupProviderFields = syncSetupProviderFields;
    provSel.addEventListener("change", syncSetupProviderFields);
    syncSetupProviderFields();

    const setupCheckLlmBtn = document.getElementById("setupCheckLlmBtn");
    if (setupCheckLlmBtn) {
      setupCheckLlmBtn.addEventListener("click", () => this._checkSetupOpenAi());
    }
    const setupCheckCliBtn = document.getElementById("setupCheckCliBtn");
    if (setupCheckCliBtn) {
      setupCheckCliBtn.addEventListener("click", () => this._checkSetupCli());
    }

    this.setupSubmitBtn.addEventListener("click", () => this._submitSetup());
  }

  async _checkSetupOpenAi() {
    const provider = document.getElementById("setupProviderSelect").value;
    const profile = provider === "custom" ? "custom" : "local";
    const statusEl = document.getElementById("setupCheckLlmStatus");
    const baseUrl = document.getElementById("setupBaseUrl").value.trim();
    const apiKey = document.getElementById("setupApiKey").value.trim();
    const modelInput = document.getElementById("setupModel");
    const model = modelInput.value.trim();

    this._setPill(statusEl, "neutral", "Checking…");
    try {
      const resp = await fetch("/api/llm/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile, base_url: baseUrl, api_key: apiKey, model }),
      });
      const res = await resp.json();
      if (res.ok) {
        const models = res.models || [];
        const dl = document.getElementById("setupModelsDatalist");
        if (dl && models.length) {
          dl.innerHTML = "";
          for (const m of models) {
            const opt = document.createElement("option");
            opt.value = m;
            dl.appendChild(opt);
          }
          if (!model) {
            modelInput.value = models[0];
          }
        }
        const suffix = res.model_found ? " · model found" : models.length ? ` · ${models.length} models` : "";
        this._setPill(statusEl, "ok", `Connected (${res.latency_ms}ms${suffix})`);
      } else {
        this._setPill(statusEl, "err", res.error || `HTTP ${res.status_code}`);
      }
    } catch (err) {
      this._setPill(statusEl, "err", err.message || "Check failed");
    }
  }

  async _checkSetupCli() {
    const provider = document.getElementById("setupProviderSelect").value;
    const statusEl = document.getElementById("setupCheckCliStatus");
    if (!["agy", "claude", "codex"].includes(provider)) return;
    this._setPill(statusEl, "neutral", `Checking ${provider}…`);
    try {
      const resp = await fetch(`/api/llm/${provider}/status`);
      const res = await resp.json();
      if (res.installed && res.authenticated) {
        const ver = res.version ? ` · ${res.version}` : res.models?.length ? ` · ${res.models.length} models` : "";
        this._setPill(statusEl, "ok", `Ready${ver}`);
      } else {
        this._setPill(statusEl, "err", res.error || "Not available");
      }
    } catch (err) {
      this._setPill(statusEl, "err", err.message || "Check failed");
    }
  }

  toggleSetupModal(forceOpen) {
    if (!this.setupModal) return;
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : this.setupModal.hidden;
    this.setupModal.hidden = !willOpen;
    this.setupBackdrop.hidden = !willOpen;
    if (willOpen) {
      this._loadModelsStatus();
      this._syncSetupLanguageDefaults();
      if (this._syncSetupProviderFields) {
        this._syncSetupProviderFields();
      }
    }
  }

  _syncSetupLanguageDefaults() {
    for (const btn of document.querySelectorAll("[data-setup-lang]")) {
      btn.classList.toggle("is-active", btn.dataset.setupLang === this.setupLanguageMode);
    }
    this._renderSetupModels();
  }

  async _loadModelsStatus({ autoOpenSetup = false } = {}) {
    try {
      const resp = await fetch("/api/models/status");
      if (!resp.ok) return;
      const data = await resp.json();
      this.modelsStatus = data;
      if (typeof data.running_in_docker === "boolean") {
        this.runningInDocker = data.running_in_docker;
        if (this._syncSetupProviderFields) {
          this._syncSetupProviderFields();
        }
      }
      this._renderSetupModels();
      this._renderSettingsModelsTab();
      this._renderAsrMissingBanner();
      await this._loadTtsCatalog();

      if (autoOpenSetup && data.setup_completed === false && this.setupModal) {
        this.toggleSetupModal(true);
      }

      if (data.any_downloading) {
        this._ensureModelPolling();
      } else if (this.modelPollTimer) {
        clearInterval(this.modelPollTimer);
        this.modelPollTimer = null;
      }
    } catch (err) {
      console.warn("Failed to load model status:", err);
    }
  }

  _ensureModelPolling() {
    if (this.modelPollTimer) return;
    this.modelPollTimer = setInterval(() => this._loadModelsStatus(), 1000);
  }

  async _triggerDownload(asrIds, ttsIds) {
    try {
      const resp = await fetch("/api/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ asr: asrIds, tts: ttsIds, generate_samples: true }),
      });
      if (!resp.ok) {
        throw new Error(`Download failed (${resp.status})`);
      }
      const data = await resp.json();
      this.modelsStatus = data;
      this._renderSetupModels();
      this._renderSettingsModelsTab();
      await this._loadTtsCatalog();
      this._ensureModelPolling();
      this.addLog("system", `Queued model download: ${[...asrIds, ...ttsIds].join(", ")}`);
    } catch (err) {
      this.addLog("error", `Model download error: ${err.message || err}`);
    }
  }

  _buildModelCardRow(kind, item, { checkbox = false, defaultChecked = false } = {}) {
    const card = document.createElement("div");
    card.className = "setup-model-card";

    const main = document.createElement(checkbox ? "label" : "div");
    main.className = "setup-model-main";
    if (checkbox) {
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.dataset.modelKind = kind;
      chk.value = item.id;
      chk.checked = defaultChecked;
      main.appendChild(chk);
    }

    const copy = document.createElement("div");
    const title = document.createElement("div");
    title.className = "setup-model-title";
    const nameSpan = document.createElement("span");
    nameSpan.textContent = item.name;
    const sizePill = document.createElement("span");
    sizePill.className = "voice-pill";
    sizePill.textContent = item.size_label || item.params_label;
    const langTag = Array.isArray(item.languages)
      ? item.languages.map((l) => l.toUpperCase()).join("+")
      : String(item.language || "").toUpperCase();
    const langPill = document.createElement("span");
    langPill.className = "voice-pill";
    langPill.textContent = langTag;
    title.append(nameSpan, langPill, sizePill);

    const dl = item.download || {};
    const dlBusy = dl.state === "downloading" || dl.state === "queued";
    const pct = Number(dl.percent || 0);
    const desc = document.createElement("div");
    desc.className = "setup-model-desc";
    desc.textContent =
      dlBusy
        ? (dl.message || "Downloading…")
        : dl.state === "error"
          ? (dl.error || "Download error")
          : item.description;
    copy.append(title, desc);

    if (dlBusy) {
      const progWrap = document.createElement("div");
      progWrap.className = "download-progress-wrap";
      const bar = document.createElement("div");
      bar.className = "download-progress-bar";
      const fill = document.createElement("div");
      fill.className = "download-progress-fill";
      fill.style.width = `${pct}%`;
      bar.appendChild(fill);
      const meta = document.createElement("span");
      meta.className = "download-progress-meta";
      meta.textContent = `${pct}% · ${dl.state === "queued" ? "Queued" : "Downloading"}`;
      progWrap.append(bar, meta);
      copy.appendChild(progWrap);
    }
    main.appendChild(copy);

    const actions = document.createElement("div");
    actions.className = "setup-model-actions";

    if (item.model_card_url) {
      const link = document.createElement("a");
      link.href = item.model_card_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "model-card-link";
      link.textContent = "Model Card ↗";
      actions.appendChild(link);
    }

    const pill = document.createElement("span");
    if (dlBusy) {
      this._setPill(pill, "neutral", `${pct}%`);
    } else if (item.installed) {
      this._setPill(pill, "ok", "Installed");
    } else {
      this._setPill(pill, dl.state === "error" ? "err" : "neutral", dl.state === "error" ? "Error" : "Not downloaded");
    }
    actions.appendChild(pill);

    if (!checkbox && (!item.installed || dl.state === "error")) {
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "drawer-btn drawer-btn--accent";
      dlBtn.disabled = dlBusy;
      dlBtn.textContent = dlBusy ? `${pct}%` : "Download";
      dlBtn.addEventListener("click", () => {
        this._triggerDownload(kind === "asr" ? [item.id] : [], kind === "tts" ? [item.id] : []);
      });
      actions.appendChild(dlBtn);
    }

    card.append(main, actions);
    return card;
  }

  _renderSetupModels() {
    const asrEl = document.getElementById("setupAsrList");
    const ttsEl = document.getElementById("setupTtsList");
    if (!asrEl || !ttsEl) return;

    const wantFa = this.setupLanguageMode === "fa" || this.setupLanguageMode === "both";
    const wantEn = this.setupLanguageMode === "en" || this.setupLanguageMode === "both";

    asrEl.innerHTML = "";
    for (const item of this.modelsStatus.asr || []) {
      const defaultOn =
        item.installed ||
        (wantFa && item.language === "fa") ||
        (wantEn && item.language === "en");
      asrEl.appendChild(this._buildModelCardRow("asr", item, { checkbox: true, defaultChecked: defaultOn }));
    }

    ttsEl.innerHTML = "";
    for (const item of this.modelsStatus.tts || []) {
      const defaultOn =
        item.installed ||
        (wantFa && item.id === "ava-82m") ||
        (wantEn && item.id === "kokoro-82m");
      ttsEl.appendChild(this._buildModelCardRow("tts", item, { checkbox: true, defaultChecked: defaultOn }));
    }
  }

  _renderSettingsModelsTab() {
    const asrContainer = document.getElementById("settingsAsrList");
    const ttsContainer = document.getElementById("settingsTtsList");
    const asrSummary = document.getElementById("asrManagerSummary");
    const ttsSummary = document.getElementById("ttsManagerSummary");

    const asrList = this.modelsStatus.asr || [];
    const ttsList = this.modelsStatus.tts || [];

    if (asrContainer) {
      asrContainer.innerHTML = "";
      const asrInstalled = asrList.filter((m) => m.installed).length;
      if (asrSummary) {
        asrSummary.textContent = `${asrInstalled} / ${asrList.length} ASR models installed`;
      }
      for (const item of asrList) {
        asrContainer.appendChild(this._buildModelCardRow("asr", item, { checkbox: false }));
      }
    }

    if (ttsContainer) {
      ttsContainer.innerHTML = "";
      const ttsInstalled = ttsList.filter((m) => m.installed).length;
      if (ttsSummary) {
        ttsSummary.textContent = `${ttsInstalled} / ${ttsList.length} TTS models installed`;
      }
      for (const item of ttsList) {
        ttsContainer.appendChild(this._buildModelCardRow("tts", item, { checkbox: false }));
      }
    }
  }

  async _submitSetup() {
    const asrIds = [...this.setupModal.querySelectorAll('input[data-model-kind="asr"]:checked')].map(
      (el) => el.value
    );
    const ttsIds = [...this.setupModal.querySelectorAll('input[data-model-kind="tts"]:checked')].map(
      (el) => el.value
    );
    const provider = document.getElementById("setupProviderSelect").value;
    const baseUrl = document.getElementById("setupBaseUrl").value.trim();
    const apiKey = document.getElementById("setupApiKey").value.trim();
    const model = document.getElementById("setupModel").value.trim();
    const enableSiftdog = document.getElementById("setupEnableSiftdog").checked;

    const llmPayload = { provider };
    if (provider === "local" || provider === "custom") {
      llmPayload[provider] = {
        ...(baseUrl ? { base_url: baseUrl } : {}),
        ...(apiKey ? { api_key: apiKey } : {}),
        ...(model ? { model } : {}),
      };
    } else if (model) {
      llmPayload[provider] = { model };
    }

    this._setPill(this.setupStatusText, "neutral", "Saving & starting downloads…");
    try {
      const resp = await fetch("/api/setup/complete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          language: this.setupLanguageMode,
          llm: llmPayload,
          enable_siftdog: enableSiftdog,
          asr_models: asrIds,
          tts_models: ttsIds,
          generate_samples: true,
        }),
      });
      if (!resp.ok) {
        throw new Error(`Setup failed (${resp.status})`);
      }
      const data = await resp.json();
      this.modelsStatus = data.models || this.modelsStatus;
      this._renderSetupModels();
      this._renderSettingsModelsTab();
      await this._loadSettings();
      await this._loadTtsCatalog();
      if (this.modelsStatus.any_downloading) {
        this._ensureModelPolling();
        this._setPill(this.setupStatusText, "ok", "Downloads running — watch status above");
      } else {
        this._setPill(this.setupStatusText, "ok", "Setup saved and models ready");
      }
      this.addLog("system", "Setup configuration saved");
    } catch (err) {
      this._setPill(this.setupStatusText, "err", err.message || "Setup error");
    }
  }

  _readDraftMcp() {
    const transport = document.getElementById("mcpNewTransport").value;
    const name = document.getElementById("mcpNewName").value.trim() || "search";
    const parseJsonObj = (raw) => {
      const trimmed = raw.trim();
      if (!trimmed) return {};
      return JSON.parse(trimmed);
    };
    return {
      id: `mcp-${Date.now().toString(36)}`,
      name,
      enabled: true,
      transport,
      url: document.getElementById("mcpNewUrl").value.trim(),
      headers: transport === "http" ? parseJsonObj(document.getElementById("mcpNewHeaders").value) : {},
      command: document.getElementById("mcpNewCommand").value.trim(),
      args: document.getElementById("mcpNewArgs").value.trim().split(/\s+/).filter(Boolean),
      env: transport === "stdio" ? parseJsonObj(document.getElementById("mcpNewEnv").value) : {},
    };
  }

  async _testDraftMcp() {
    const status = document.getElementById("mcpDraftStatus");
    this._setPill(status, "neutral", "Testing…");
    try {
      const srv = this._readDraftMcp();
      const resp = await fetch("/api/mcp/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(srv),
      });
      const res = await resp.json();
      if (res.ok) {
        this._setPill(status, "ok", `${(res.tools || []).length} tools (${res.latency_ms}ms)`);
      } else {
        this._setPill(status, "err", res.error || "Failed");
      }
    } catch (err) {
      this._setPill(status, "err", err.message || "Invalid config");
    }
  }

  _addMcpFromDraft() {
    const status = document.getElementById("mcpDraftStatus");
    try {
      const srv = this._readDraftMcp();
      if (srv.transport === "http" && !srv.url) throw new Error("Enter a server URL");
      if (srv.transport === "stdio" && !srv.command) throw new Error("Enter a command");
      this.mcpServers.push(srv);
      this._renderMcpList();
      this._setPill(status, "ok", `Added ${srv.name} (click Save & Apply)`);
    } catch (err) {
      this._setPill(status, "err", err.message || "Invalid JSON/fields");
    }
  }

  _renderMcpList() {
    const listEl = document.getElementById("mcpList");
    listEl.innerHTML = "";
    if (!this.mcpServers.length) {
      const empty = document.createElement("div");
      empty.className = "muted-label";
      empty.textContent = "No MCP servers added yet. Add a search MCP server below or pick a preset.";
      listEl.appendChild(empty);
      return;
    }

    this.mcpServers.forEach((srv, idx) => {
      const card = document.createElement("div");
      card.className = "mcp-card";

      const top = document.createElement("div");
      top.className = "mcp-card-top";

      const title = document.createElement("label");
      title.className = "mcp-card-title";
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = srv.enabled !== false;
      chk.addEventListener("change", () => {
        srv.enabled = chk.checked;
      });
      const nameSpan = document.createElement("span");
      nameSpan.textContent = `${srv.name} (${srv.transport.toUpperCase()})`;
      title.append(chk, nameSpan);

      const statusPill = document.createElement("span");
      statusPill.className = "status-pill status-pill--neutral";
      statusPill.textContent = srv.enabled !== false ? "Enabled" : "Disabled";

      const actions = document.createElement("div");
      actions.className = "mcp-card-actions";

      const testBtn = document.createElement("button");
      testBtn.type = "button";
      testBtn.className = "drawer-btn";
      testBtn.textContent = "Test";
      testBtn.addEventListener("click", async () => {
        this._setPill(statusPill, "neutral", "Testing…");
        try {
          const r = await fetch("/api/mcp/test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...srv, server_id: srv.id }),
          });
          const data = await r.json();
          if (data.ok) {
            this._setPill(statusPill, "ok", `${(data.tools || []).length} tools`);
          } else {
            this._setPill(statusPill, "err", data.error || "Error");
          }
        } catch (err) {
          this._setPill(statusPill, "err", err.message);
        }
      });

      const syncBtn = document.createElement("button");
      syncBtn.type = "button";
      syncBtn.className = "drawer-btn";
      syncBtn.textContent = "Sync AGY";
      syncBtn.addEventListener("click", async () => {
        this._setPill(statusPill, "neutral", "Syncing…");
        try {
          const r = await fetch("/api/mcp/sync-agy", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...srv, server_id: srv.id }),
          });
          const data = await r.json();
          this._setPill(statusPill, data.ok ? "ok" : "err", data.ok ? "Synced to AGY" : data.error);
        } catch (err) {
          this._setPill(statusPill, "err", err.message);
        }
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "drawer-btn drawer-btn--deny";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", () => {
        this.mcpServers.splice(idx, 1);
        this._renderMcpList();
      });

      actions.append(testBtn, syncBtn, delBtn);
      top.append(title, statusPill);

      const meta = document.createElement("div");
      meta.className = "mcp-card-meta";
      meta.textContent =
        srv.transport === "stdio"
          ? `${srv.command} ${(srv.args || []).join(" ")}`
          : srv.url;

      card.append(top, meta, actions);
      listEl.appendChild(card);
    });
  }

  async _saveSettings() {
    this._setPill(this.settingsSaveStatus, "neutral", "Saving…");
    const payload = {
      llm: {
        provider: this.activeProvider,
        local: {
          base_url: document.getElementById("localBaseUrl").value.trim(),
          model: document.getElementById("localModel").value.trim(),
          api_key: document.getElementById("localApiKey").value.trim(),
          clear_api_key: this.clearLocalKey,
          temperature: Number(document.getElementById("localTemp").value || 1.0),
          max_tokens: Number(document.getElementById("localMaxTokens").value || 1024),
        },
        custom: {
          base_url: document.getElementById("customBaseUrl").value.trim(),
          model: document.getElementById("customModel").value.trim(),
          api_key: document.getElementById("customApiKey").value.trim(),
          clear_api_key: this.clearCustomKey,
          temperature: Number(document.getElementById("customTemp").value || 0.7),
          max_tokens: Number(document.getElementById("customMaxTokens").value || 1024),
        },
        agy: {
          model: document.getElementById("agyModelSelect").value,
          mode: document.getElementById("agyModeSelect").value,
          effort: document.getElementById("agyEffortSelect").value,
          timeout_secs: Number(document.getElementById("agyTimeoutSecs").value || 180),
          workspace_dir: document.getElementById("agyWorkspaceDir").value.trim(),
          continue_session: document.getElementById("agyContinueSession").checked,
          dangerously_skip_permissions: document.getElementById("agySkipPermissions").checked,
        },
        claude: {
          model: document.getElementById("claudeModelInput").value.trim(),
          permission_mode: document.getElementById("claudePermissionModeSelect").value,
          max_turns: Number(document.getElementById("claudeMaxTurns").value || 10),
          timeout_secs: Number(document.getElementById("claudeTimeoutSecs").value || 180),
          workspace_dir: document.getElementById("claudeWorkspaceDir").value.trim(),
          continue_session: document.getElementById("claudeContinueSession").checked,
          dangerously_skip_permissions: document.getElementById("claudeSkipPermissions").checked,
        },
        codex: {
          model: document.getElementById("codexModelInput").value.trim(),
          sandbox: document.getElementById("codexSandboxSelect").value,
          timeout_secs: Number(document.getElementById("codexTimeoutSecs").value || 180),
          workspace_dir: document.getElementById("codexWorkspaceDir").value.trim(),
          continue_session: document.getElementById("codexContinueSession").checked,
          dangerously_bypass_sandbox: document.getElementById("codexBypassSandbox").checked,
        },
      },
      mcp_servers: this.mcpServers,
      harness: {
        workspace_dir: document.getElementById("harnessWorkspaceDir").value.trim(),
        enabled: document.getElementById("harnessEnabled").checked,
        allow_shell: document.getElementById("harnessAllowShell").checked,
        require_approval_for_risky: document.getElementById("harnessRequireApproval").checked,
        memory_enabled: document.getElementById("harnessMemoryEnabled").checked,
        spoken_tool_updates: document.getElementById("harnessSpokenUpdates").checked,
      },
    };

    try {
      const [sResp, mResp] = await Promise.all([
        fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
        fetch("/api/memory", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            instructions: document.getElementById("memoryInstructions").value,
            notes: document.getElementById("memoryNotes").value,
          }),
        }),
      ]);
      if (!sResp.ok || !mResp.ok) {
        throw new Error("Save failed");
      }
      await this._loadSettings();
      this._setPill(this.settingsSaveStatus, "ok", "Saved! Reconnect if currently live");
      this.addLog("system", `Saved settings (provider=${this.activeProvider}, mcp=${this.mcpServers.length})`);
    } catch (err) {
      this._setPill(this.settingsSaveStatus, "err", err.message || "Error saving");
    }
  }

  sendText() {
    if (!this.connected) return;
    const text = this.textInput.value.trim();
    if (!text) return;

    const msgId =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `txt-${Date.now()}`;

    this._sendRaw({
      label: "rtvi-ai",
      type: "send-text",
      id: msgId,
      data: {
        content: text,
        options: {
          run_immediately: true,
          audio_response: true,
        },
      },
    });

    this.textInput.value = "";
    this.addLog("user", text);
    this._setUiState("thinking");
  }

  toggleMute() {
    if (!this.connected || !this.localStream) return;
    this.muted = !this.muted;
    for (const track of this.localStream.getAudioTracks()) {
      track.enabled = !this.muted;
    }
    this._sendRaw({
      type: "signalling",
      message: { type: "trackStatus", receiver_index: 0, enabled: !this.muted },
    });
    this._syncMuteUi();
    this._setUiState(this.muted ? "muted" : "listening");
    this.addLog("system", this.muted ? "Microphone muted" : "Microphone unmuted");
  }

  _syncMuteUi() {
    this.muteBtn.classList.toggle("is-muted", this.muted);
    this.muteBtn.setAttribute("aria-pressed", String(this.muted));
    this.muteLabel.textContent = this.muted ? "Unmute" : "Mute";
    this.micOnIcon.hidden = this.muted;
    this.micOffIcon.hidden = !this.muted;
  }

  async disconnect({ notifyBot = true } = {}) {
    if (this.pingTimer) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }

    if (notifyBot && this.dc && this.dc.readyState === "open") {
      this._sendRaw({
        label: "rtvi-ai",
        type: "disconnect-bot",
        id: `disc-${Date.now()}`,
      });
    }

    if (this.dc) {
      try {
        this.dc.close();
      } catch {
        // ignore
      }
      this.dc = null;
    }

    if (this.pc) {
      this.pc.onconnectionstatechange = null;
      this.pc.onicecandidate = null;
      this.pc.ontrack = null;
      try {
        this.pc.close();
      } catch {
        // ignore
      }
      this.pc = null;
    }

    if (this.localStream) {
      for (const track of this.localStream.getTracks()) {
        track.stop();
      }
      this.localStream = null;
    }

    if (this.remoteAudio.srcObject) {
      this.remoteAudio.srcObject = null;
    }

    if (this.audioCtx) {
      try {
        await this.audioCtx.close();
      } catch {
        // ignore
      }
      this.audioCtx = null;
    }

    this.orb.setAnalysers(null, null);
    this.toolStatusPill.hidden = true;
    this.approvalBanner.hidden = true;
    this.pendingApproval = null;
    this.pcId = null;
    this.pendingCandidates = [];
    this.muted = false;
    this._syncMuteUi();
    this._setControlsConnected(false);
    this._setUiState("idle");
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new VoiceClient();
});
