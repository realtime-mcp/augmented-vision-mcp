"""Self-contained SEP-1865 MCP App (`ui://realtime-vision/lip-subtitles.html`).

Renders seamlessly in two modes using `@assistant-ui/react`:
1. Batch / Tool-Result Mode (`McpAppRenderer` on `extract_lip_reading_candidates`):
   Receives the lattice JSON via `ui/notifications/tool-result` and displays
   reconstructed text + clickable Top-K candidate word slots with zero backend applet.
2. Live Footer Mode (`McpAppView` inside `LiveStreamMonitorView` `video_footer`):
   Receives `{ appletProxyUrl, streamToken, monitorId }` via `ui/notifications/tool-input`,
   connects via SSE (`EventSource`) to the user's isolated `lip-decoder` applet,
   and streams committed (solid) + draft (italic) subtitles + live vocabulary injection.
"""

from __future__ import annotations

LIP_SUBTITLES_APP_URI = "ui://realtime-vision/lip-subtitles.html"
MCP_APP_MIME_TYPE = "text/html;profile=mcp-app"


def build_lip_subtitles_mcp_app_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Lip Reading Live Subtitles</title>
<style>
  :root {
    --bg: #0f172a; --card: #111827; --border: rgba(148,163,184,0.22);
    --text: #f8fafc; --muted: #94a3b8; --accent: #06b6d4; --chip: rgba(6,182,212,0.14);
  }
  body.light {
    --bg: #f8fafc; --card: #ffffff; --border: rgba(15,23,42,0.12);
    --text: #0f172a; --muted: #64748b; --accent: #0891b2; --chip: rgba(8,145,178,0.10);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 10px; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); font-size: 13px;
  }
  .shell {
    border: 1px solid var(--border); border-radius: 10px; background: var(--card);
    padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 11px; color: var(--muted);
  }
  .badge {
    display: inline-flex; align-items: center; gap: 5px; font-weight: 600;
    color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em;
  }
  .dot {
    width: 7px; height: 7px; border-radius: 999px; background: var(--accent);
    display: inline-block;
  }
  .compare-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
  }
  @media (max-width: 520px) {
    .compare-grid { grid-template-columns: 1fr; }
  }
  .pane {
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px;
    background: rgba(148,163,184,0.06); display: flex; flex-direction: column; gap: 5px;
    min-height: 54px;
  }
  .pane-llm { border-color: rgba(6,182,212,0.40); background: rgba(6,182,212,0.06); }
  .pane-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--muted);
  }
  .pane-llm .pane-hdr { color: var(--accent); }
  .diff-badge {
    font-family: ui-monospace, monospace; font-size: 9px; font-weight: 600;
    padding: 1px 6px; border-radius: 999px; background: rgba(16,185,129,0.16); color: #34d399;
    text-transform: none; letter-spacing: 0;
  }
  .diff-badge.same { background: rgba(148,163,184,0.14); color: var(--muted); }
  .subtitles {
    line-height: 1.45; font-size: 13.5px;
  }
  .raw-text { line-height: 1.45; font-size: 13px; color: var(--text); opacity: 0.9; }
  .committed { font-weight: 500; color: var(--text); }
  .draft { font-style: italic; color: var(--accent); margin-left: 4px; }
  .word-changed {
    background: rgba(16,185,129,0.20); color: #6ee7b7; border-radius: 4px;
    padding: 0 3px; font-weight: 600; font-style: normal;
  }
  body.light .word-changed { color: #047857; }
  .placeholder { color: var(--muted); font-size: 12px; }
  .slots { display: flex; flex-wrap: wrap; gap: 6px; }
  .hyps { display: flex; flex-direction: column; gap: 3px; font-size: 11px; color: var(--muted); }
  .hyp-item { display: flex; align-items: baseline; gap: 6px; padding: 2px 6px; border-radius: 6px; background: rgba(148,163,184,0.06); }
  .hyp-rank { font-family: ui-monospace, monospace; font-size: 10px; color: var(--accent); font-weight: 600; }
  .hyp-score { font-family: ui-monospace, monospace; font-size: 10px; color: var(--muted); margin-left: auto; }
  .slot-pill {
    border: 1px solid var(--border); background: var(--chip); border-radius: 999px;
    padding: 2px 8px; font-size: 11px; display: inline-flex; align-items: center; gap: 4px;
  }
  .slot-vis { color: var(--muted); font-family: ui-monospace, monospace; font-size: 10px; }
  .vocab-row { display: flex; gap: 6px; margin-top: 2px; }
  .vocab-row input {
    flex: 1; min-width: 0; border-radius: 6px; border: 1px solid var(--border);
    background: transparent; color: var(--text); padding: 5px 8px; font-size: 12px;
  }
  .vocab-row button {
    border: 1px solid var(--accent); background: var(--chip); color: var(--accent);
    border-radius: 6px; padding: 5px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
</style>
</head>
<body>
  <div class="shell" id="root">
    <div class="hdr">
      <span class="badge"><span class="dot"></span><span id="modeLabel">Lip Reading</span></span>
      <span id="metaLabel">Waiting for input...</span>
    </div>
    <div class="compare-grid">
      <div class="pane">
        <div class="pane-hdr">
          <span>1. ONNX VSR (Raw)</span>
          <span class="diff-badge same" id="onnxMeta">Waiting...</span>
        </div>
        <div class="raw-text" id="rawBox">
          <span class="placeholder">Waiting for mouth movement...</span>
        </div>
        <div class="hyps" id="hypsRow"></div>
      </div>
      <div class="pane pane-llm">
        <div class="pane-hdr">
          <span id="outPaneTitle">2. Collected Transcript (ONNX Top-1)</span>
          <span class="diff-badge same" id="llmDiffBadge">—</span>
        </div>
        <div class="subtitles" id="subtitleBox">
          <span class="placeholder">Waiting for spoken lip movement or batch lattice...</span>
        </div>
      </div>
    </div>
    <div class="slots" id="slotsRow"></div>
    <div id="researchOptIn" style="display:none;border:1px dashed var(--border);border-radius:8px;padding:7px 9px;font-size:11px;color:var(--muted);gap:6px;flex-direction:column;">
      <label style="display:flex;align-items:flex-start;gap:6px;cursor:pointer;">
        <input id="researchConfirmCb" type="checkbox" style="margin-top:2px;" />
        <span>I confirm I will <strong>NOT</strong> use the Auto-AVSR LRS3 INT8 ONNX model (203 MB) for any commercial or production application — strictly <strong>non-commercial research prototype use only</strong>.</span>
      </label>
      <div style="display:flex;align-items:center;gap:8px;">
        <button id="downloadVsrBtn" type="button" disabled style="border:1px solid var(--accent);background:var(--chip);color:var(--accent);border-radius:6px;padding:4px 9px;font-size:11px;font-weight:600;cursor:pointer;opacity:0.55;">
          Download Research Neural VSR Model
        </button>
        <span id="downloadVsrStatus"></span>
      </div>
    </div>
    <form class="vocab-row" id="vocabForm">
      <input id="vocabInput" type="text" placeholder="Add domain vocabulary hints (e.g. pipeline, heartbeat, kubernetes)..." />
      <button type="submit">Bias Words</button>
    </form>
    <div style="font-size:10px;color:var(--muted);opacity:0.85;line-height:1.35;">
      Research prototype showing what is possible with 100% local in-memory processing (no video/audio recorded or uploaded). Obtain informed consent of visible individuals (GDPR Art. 9). Non-commercial use only; not for medical, workplace, or educational monitoring (EU AI Act Art. 5(1)(f)).
    </div>
  </div>
<script>
(function () {
  var nextRpcId = 1;
  var activeProxyUrl = null;
  var activeStreamToken = null;
  var activeMonitorId = null;
  var activeEs = null;
  var hasLiveEvent = false;

  function postRpc(payload) {
    try { window.parent.postMessage(payload, "*"); } catch (e) {}
  }

  function sendNotification(method, params) {
    postRpc({ jsonrpc: "2.0", method: method, params: params || {} });
  }

  function sendRequest(method, params) {
    var id = nextRpcId++;
    postRpc({ jsonrpc: "2.0", id: id, method: method, params: params || {} });
    return id;
  }

  function reportSize() {
    var root = document.getElementById("root");
    if (!root) return;
    var h = Math.ceil(root.getBoundingClientRect().height + 22);
    sendNotification("notifications/size_changed", { height: Math.max(110, Math.min(480, h)) });
  }

  function applyTheme(theme) {
    if (theme === "light") document.body.classList.add("light");
    else document.body.classList.remove("light");
  }

  function renderHypotheses(hyps) {
    var container = document.getElementById("hypsRow");
    if (!container) return;
    container.innerHTML = "";
    if (!Array.isArray(hyps) || hyps.length === 0) return;
    hyps.slice(0, 3).forEach(function (h, idx) {
      if (!h || !h.text) return;
      var row = document.createElement("div");
      row.className = "hyp-item";
      row.innerHTML =
        "<span class=\\"hyp-rank\\">ONNX #" + (idx + 1) + "</span>" +
        "<span>" + escapeHtml(String(h.text)) + "</span>" +
        "<span class=\\"hyp-score\\">" + Math.round(Number(h.score || 0) * 100) + "%</span>";
      container.appendChild(row);
    });
    reportSize();
  }

  function renderSlots(slots) {
    var container = document.getElementById("slotsRow");
    container.innerHTML = "";
    if (!Array.isArray(slots) || slots.length === 0) return;
    slots.slice(-8).forEach(function (slot) {
      var cands = Array.isArray(slot.candidates) ? slot.candidates : [];
      if (cands.length === 0) return;
      var top = cands[0];
      var alts = cands.slice(1, 3).map(function (c) { return c.word; }).join(" / ");
      var el = document.createElement("span");
      el.className = "slot-pill";
      el.title = alts ? ("Alternatives: " + alts) : "";
      el.innerHTML =
        "<strong>" + escapeHtml(String(top.word || "")) + "</strong>" +
        (alts ? "<span class=\\"slot-vis\\">(" + escapeHtml(alts) + ")</span>" : "") +
        "<span class=\\"slot-vis\\">" + Math.round(Number(top.score || 0) * 100) + "%</span>";
      container.appendChild(el);
    });
    reportSize();
  }

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function renderRawAndDiff(rawText, committed, draft, metaText, slotsCount) {
    var rawBox = document.getElementById("rawBox");
    var onnxMeta = document.getElementById("onnxMeta");
    var box = document.getElementById("subtitleBox");
    var diffBadge = document.getElementById("llmDiffBadge");
    var meta = document.getElementById("metaLabel");
    if (metaText) meta.textContent = metaText;

    var cleanRaw = String(rawText || "").trim();
    if (rawBox) {
      rawBox.innerHTML = cleanRaw
        ? escapeHtml(cleanRaw)
        : "<span class=\\"placeholder\\">Watching lips for speech...</span>";
    }
    if (onnxMeta) {
      onnxMeta.textContent = slotsCount ? (slotsCount + " word slots") : "Waiting...";
    }

    var latestOut = String(draft || "").trim();
    if (!latestOut && committed) {
      var parts = String(committed).trim().split(/\\s+/);
      latestOut = parts.slice(-Math.max(1, cleanRaw ? cleanRaw.split(/\\s+/).length : 6)).join(" ");
    }

    var rawWords = cleanRaw ? cleanRaw.toLowerCase().split(/\\s+/) : [];
    var outWords = latestOut ? latestOut.split(/\\s+/) : [];
    var changedCount = 0;
    var highlightedDraft = "";
    if (draft) {
      var dWords = String(draft).trim().split(/\\s+/);
      var rendered = dWords.map(function (w, idx) {
        var norm = w.toLowerCase().replace(/[^a-z0-9']/g, "");
        var rawAt = idx < rawWords.length ? rawWords[idx].replace(/[^a-z0-9']/g, "") : "";
        var changed = Boolean(rawWords.length && norm && norm !== rawAt);
        if (changed) changedCount++;
        return changed
          ? "<span class=\\"word-changed\\" title=\\"ONNX raw: " + escapeHtml(rawAt || "—") + "\\">" + escapeHtml(w) + "</span>"
          : escapeHtml(w);
      });
      highlightedDraft = rendered.join(" ");
    } else if (rawWords.length && outWords.length) {
      outWords.forEach(function (w, idx) {
        var norm = w.toLowerCase().replace(/[^a-z0-9']/g, "");
        var rawAt = idx < rawWords.length ? rawWords[idx].replace(/[^a-z0-9']/g, "") : "";
        if (norm && norm !== rawAt) changedCount++;
      });
    }

    if (diffBadge) {
      if (!cleanRaw && !committed && !draft) {
        diffBadge.textContent = "—";
        diffBadge.className = "diff-badge same";
      } else if (changedCount > 0) {
        diffBadge.textContent = "LLM fixed " + changedCount + (changedCount === 1 ? " word" : " words");
        diffBadge.className = "diff-badge";
      } else {
        diffBadge.textContent = "matched ONNX #1";
        diffBadge.className = "diff-badge same";
      }
    }

    if (!committed && !draft) {
      box.innerHTML = "<span class=\\"placeholder\\">Watching lips for speech...</span>";
    } else {
      box.innerHTML =
        (committed ? "<span class=\\"committed\\">" + escapeHtml(committed) + "</span>" : "") +
        (highlightedDraft ? "<span class=\\"draft\\">" + highlightedDraft + "</span>" : "");
    }
    reportSize();
  }

  function renderSubtitleState(committed, draft, metaText) {
    renderRawAndDiff("", committed, draft, metaText, 0);
  }

  function connectLiveApplet(proxyUrl, streamToken, monitorId) {
    if (activeEs) { try { activeEs.close(); } catch (e) {} activeEs = null; }
    activeProxyUrl = proxyUrl.replace(/\\/+$/, "");
    activeStreamToken = streamToken || "";
    activeMonitorId = monitorId || "";
    document.getElementById("modeLabel").textContent = "Live Lip Reading Applet";
    document.getElementById("metaLabel").textContent = "Connecting SSE...";

    var sseUrl = activeProxyUrl + "/events" + (activeStreamToken ? ("?token=" + encodeURIComponent(activeStreamToken)) : "");
    activeEs = new EventSource(sseUrl);
    activeEs.addEventListener("subtitle", function (ev) {
      try {
        var data = JSON.parse(ev.data);
        var who = data.personLabel || data.trackId || "Speaker";
        var badge = who + (data.steeringApplied ? " • Logit-Biased LLM" : " • Lattice") +
          (data.latencyMs ? (" • " + data.latencyMs + "ms") : "");
        renderSubtitleState(data.committedText || "", data.draftText || "", badge);
        if (Array.isArray(data.slots)) renderSlots(data.slots);
      } catch (e) {}
    });
    activeEs.onerror = function () {
      document.getElementById("metaLabel").textContent = "Reconnecting applet stream...";
    };
  }

  function handleBatchResult(rawResult) {
    var parsed = rawResult;
    if (typeof parsed === "string") {
      try { parsed = JSON.parse(parsed); } catch (e) { return; }
    }
    if (parsed && Array.isArray(parsed.content) && parsed.content[0] && typeof parsed.content[0].text === "string") {
      try { parsed = JSON.parse(parsed.content[0].text); } catch (e) {}
    }
    if (!parsed || typeof parsed !== "object") return;
    if (parsed.__appletLiveEvent) {
      var isOnnx = String(parsed.backend || "").indexOf("onnx") !== -1;
      if (parsed.backend) {
        document.getElementById("modeLabel").textContent = isOnnx
          ? "Live Lip Reading • ONNX VSR (Research)"
          : "Live Lip Reading • Viseme Heuristic";
      }
      var optInEl = document.getElementById("researchOptIn");
      if (optInEl) optInEl.style.display = (!isOnnx && parsed.backend) ? "flex" : "none";
      if (parsed.statusText && !parsed.committedText && !parsed.draftText) {
        document.getElementById("metaLabel").textContent = String(parsed.statusText);
        if (parsed.connected) {
          renderSubtitleState("", "", String(parsed.statusText));
        }
        return;
      }
      hasLiveEvent = true;
      var outTitle = document.getElementById("outPaneTitle");
      if (outTitle) {
        outTitle.textContent = parsed.steeringApplied ? "2. Steered LLM (Cleaned)" : "2. Collected Transcript (ONNX Top-1)";
      }
      var who = parsed.personLabel || parsed.trackId || "Speaker";
      var tokInfo = parsed.biasedTokenCount ? (" " + parsed.biasedTokenCount + " tok") : "";
      var llmTag = parsed.steeringApplied
        ? (parsed.grammarConstrained ? (" • Steered LLM (Grammar+Bias" + tokInfo + ")") : (" • Logit-Biased LLM" + tokInfo))
        : (parsed.rescoringMode === "onnx_top1_direct" ? " • Direct ONNX Top-1" : (parsed.fallback ? (" • Fallback (" + parsed.fallback + ")") : " • Lattice"));
      var badge = who + llmTag + (parsed.latencyMs ? (" • " + parsed.latencyMs + "ms") : "");
      var slotsArr = Array.isArray(parsed.slots) ? parsed.slots : [];
      var rawTop1 = parsed.rawTop1Text || (Array.isArray(parsed.hypotheses) && parsed.hypotheses[0] ? parsed.hypotheses[0].text : "");
      renderRawAndDiff(rawTop1, parsed.committedText || "", parsed.draftText || "", badge, slotsArr.length);
      if (Array.isArray(parsed.hypotheses)) renderHypotheses(parsed.hypotheses);
      renderSlots(slotsArr);
      return;
    }
    document.getElementById("modeLabel").textContent = "Lip Reading Lattice";
    var slots = Array.isArray(parsed.slots) ? parsed.slots : [];
    var text = parsed.transcript || parsed.top1Transcript || "";
    var dur = parsed.durationSeconds != null ? (parsed.durationSeconds + "s") : "";
    renderSubtitleState(text, "", (parsed.backend || "viseme") + (dur ? (" • " + dur) : ""));
    renderSlots(slots);
  }

  window.addEventListener("message", function (event) {
    var msg = event.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.id && msg.result && msg.result.hostContext) {
      applyTheme(msg.result.hostContext.theme);
      return;
    }
    var method = msg.method;
    var params = msg.params || {};
    if (method === "notifications/host_context/changed" || method === "ui/notifications/host-context-changed") {
      applyTheme(params.theme);
    } else if (method === "ui/notifications/tool-input" || method === "notifications/tool_input") {
      var inp = params.arguments || params;
      if (inp && typeof inp === "object") {
        if (inp.monitorId) activeMonitorId = String(inp.monitorId);
        if (inp.mode === "host-bridged") {
          if (!hasLiveEvent) {
            document.getElementById("modeLabel").textContent = "Live Lip Reading Applet";
            document.getElementById("metaLabel").textContent = "Connected • Watching lips...";
          }
        } else if (inp.appletProxyUrl) {
          connectLiveApplet(String(inp.appletProxyUrl), String(inp.streamToken || ""), String(inp.monitorId || ""));
        }
      }
    } else if (method === "ui/notifications/tool-result" || method === "notifications/tool_result") {
      handleBatchResult(params.result !== undefined ? params.result : params);
    }
  });

  var researchCb = document.getElementById("researchConfirmCb");
  var downloadBtn = document.getElementById("downloadVsrBtn");
  var downloadStatus = document.getElementById("downloadVsrStatus");
  if (researchCb && downloadBtn) {
    researchCb.addEventListener("change", function () {
      downloadBtn.disabled = !researchCb.checked;
      downloadBtn.style.opacity = researchCb.checked ? "1" : "0.55";
    });
    downloadBtn.addEventListener("click", function () {
      if (!researchCb.checked) return;
      downloadBtn.disabled = true;
      if (downloadStatus) downloadStatus.textContent = "Downloading 203 MB model...";
      sendRequest("tools/call", {
        name: "download_research_lip_reading_model",
        arguments: { accept_non_commercial_research_only: true }
      });
    });
  }

  document.getElementById("vocabForm").addEventListener("submit", function (e) {
    e.preventDefault();
    var input = document.getElementById("vocabInput");
    var raw = (input.value || "").trim();
    if (!raw) return;
    var words = raw.split(/[\\s,;]+/).filter(Boolean);
    input.value = "";
    if (activeProxyUrl) {
      var headers = { "Content-Type": "application/json" };
      if (activeStreamToken) headers["Authorization"] = "Bearer " + activeStreamToken;
      fetch(activeProxyUrl + "/vocabulary" + (activeStreamToken ? ("?token=" + encodeURIComponent(activeStreamToken)) : ""), {
        method: "POST",
        headers: headers,
        body: JSON.stringify({ words: words })
      }).catch(function () {});
    }
    sendRequest("tools/call", {
      name: "configure_vision_layer",
      arguments: { layer: "lip_reading", patch: { vocabulary: words }, feed_id: activeMonitorId || "" }
    });
  });

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(reportSize).observe(document.getElementById("root"));
  }
  sendRequest("ui/initialize", {
    appInfo: { name: "realtime-vision-lip-subtitles", version: "0.1.0" },
    appCapabilities: { availableDisplayModes: ["inline", "fullscreen", "pip"] },
    protocolVersion: "0.1"
  });
  reportSize();
})();
</script>
</body>
</html>
"""
