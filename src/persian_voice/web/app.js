const RTVI_VERSION = "2.4.0";
const STORAGE_KEY = "persian_voice_selection_v1";

const STATE_LABELS = {
  idle: "Ready",
  connecting: "Connecting…",
  listening: "Listening…",
  thinking: "Thinking…",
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
    this.voiceModal = document.getElementById("voiceModal");
    this.voiceBackdrop = document.getElementById("voiceBackdrop");
    this.closeVoiceBtn = document.getElementById("closeVoiceBtn");
    this.modelTabs = document.getElementById("modelTabs");
    this.modelSubtitle = document.getElementById("modelSubtitle");
    this.voiceGrid = document.getElementById("voiceGrid");
    this.sampleAudio = document.getElementById("sampleAudio");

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
    this.activeModelId = "ava-82m";
    this.activeVoiceId = "ava";
    this.viewedModelId = "ava-82m";
    this.loadingSampleKey = null;
    this.playingSampleKey = null;

    this._bindEvents();
    this._setUiState("idle");
    this._loadTtsCatalog();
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

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!this.voiceModal.hidden) this.toggleVoiceModal(false);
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
      this.activeModelId = data.active_model || "ava-82m";
      this.activeVoiceId = data.active_voice || "ava";

      try {
        const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
        if (saved && saved.model && saved.voice && this._findVoice(saved.model, saved.voice)) {
          this.activeModelId = saved.model;
          this.activeVoiceId = saved.voice;
          await fetch("/api/tts/select", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: saved.model, voice: saved.voice }),
          });
        }
      } catch {
        // Ignore invalid localStorage
      }

      this.viewedModelId = this.activeModelId;
      this._updateVoiceButtonLabel();
      this._renderModelTabs();
      this._renderVoiceGrid();
    } catch (err) {
      console.warn("Failed to load TTS catalog:", err);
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
      this.viewedModelId = this.activeModelId;
      this._renderModelTabs();
      this._renderVoiceGrid();
    } else {
      this._stopSampleAudio();
    }
  }

  _renderModelTabs() {
    this.modelTabs.innerHTML = "";
    for (const model of this.catalog) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      const isActive = model.id === this.viewedModelId;
      btn.className = `model-tab${isActive ? " is-active" : ""}`;
      btn.setAttribute("aria-selected", String(isActive));

      const nameEl = document.createElement("span");
      nameEl.className = "model-tab-name";
      nameEl.textContent = model.short_name;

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
    }
  }

  _renderVoiceGrid() {
    const model = this._findModel(this.viewedModelId);
    this.voiceGrid.innerHTML = "";
    if (!model) return;

    for (const voice of model.voices) {
      const key = `${model.id}::${voice.id}`;
      const isSelected = model.id === this.activeModelId && voice.id === this.activeVoiceId;
      const isLoading = this.loadingSampleKey === key;
      const isPlaying = this.playingSampleKey === key;

      const card = document.createElement("button");
      card.type = "button";
      card.role = "listitem";
      card.className = `voice-card${isSelected ? " is-selected" : ""}${isPlaying ? " is-playing" : ""}`;
      card.style.setProperty("--voice-accent", voice.accent_color || "#38bdf8");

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
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ model: model.id, voice: voice.id })
      );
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
            tts_model: this.activeModelId,
            tts_voice: this.activeVoiceId,
          },
        }),
      });

      if (!resp.ok) {
        throw new Error(`Offer failed (${resp.status})`);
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

      default:
        break;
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
