"""Self-contained SEP-1865 MCP App (`ui://realtime-vision/screen-copilot.html`).

Renders inside YPipe's `video_footer` slot for the Live Screen Co-Pilot Applet:
displays change-triggered LLM commentary, OCR deltas, change score badges, and a
live instruction bar so the user can steer what the Co-Pilot watches for.
"""

from __future__ import annotations

SCREEN_COPILOT_APP_URI = "ui://realtime-vision/screen-copilot.html"
MCP_APP_MIME_TYPE = "text/html;profile=mcp-app"


def build_screen_copilot_mcp_app_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Live Screen Co-Pilot</title>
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
  body { margin: 0; padding: 10px; font-family: ui-sans-serif, system-ui, sans-serif; background: var(--bg); color: var(--text); font-size: 13px; }
  .shell { border: 1px solid var(--border); border-radius: 10px; background: var(--card); padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
  .hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 11px; color: var(--muted); }
  .badge { display: inline-flex; align-items: center; gap: 5px; font-weight: 600; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }
  .dot { width: 7px; height: 7px; border-radius: 999px; background: var(--accent); display: inline-block; }
  .feed { display: flex; flex-direction: column; gap: 6px; max-height: 200px; overflow-y: auto; }
  .item { border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px; background: rgba(148,163,184,0.06); }
  .item-meta { font-size: 10px; color: var(--muted); font-family: ui-monospace, monospace; display: flex; justify-content: space-between; margin-bottom: 3px; }
  .item-text { font-size: 13px; line-height: 1.45; }
  .ocr-snippet { margin-top: 4px; font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; white-space: pre-wrap; }
  .placeholder { color: var(--muted); font-size: 12px; padding: 6px 2px; }
</style>
</head>
<body>
  <div class="shell" id="root">
    <div class="hdr">
      <span class="badge"><span class="dot"></span><span id="modeLabel">Live Screen Co-Pilot</span></span>
      <span id="metaLabel">Watching cropped region for visual changes...</span>
    </div>
    <div class="feed" id="feedBox">
      <div class="placeholder">Waiting for visual changes on the watched screen region...</div>
    </div>
  </div>
<script>
(function () {
  var nextRpcId = 1;
  var items = [];
  function postRpc(payload) { try { window.parent.postMessage(payload, "*"); } catch (e) {} }
  function sendNotification(method, params) { postRpc({ jsonrpc: "2.0", method: method, params: params || {} }); }
  function sendRequest(method, params) { var id = nextRpcId++; postRpc({ jsonrpc: "2.0", id: id, method: method, params: params || {} }); return id; }
  function escapeHtml(s) { return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function reportSize() {
    var root = document.getElementById("root");
    if (!root) return;
    var h = Math.ceil(root.getBoundingClientRect().height + 22);
    sendNotification("notifications/size_changed", { height: Math.max(100, Math.min(420, h)) });
  }
  function renderItems() {
    var box = document.getElementById("feedBox");
    if (!box) return;
    if (items.length === 0) {
      box.innerHTML = "<div class=\\"placeholder\\">Waiting for visual changes on the watched screen region...</div>";
      reportSize();
      return;
    }
    box.innerHTML = items.slice(-6).reverse().map(function (it) {
      var pct = Math.round(Number(it.changeScore || 0) * 100);
      return "<div class=\\"item\\">" +
        "<div class=\\"item-meta\\"><span>Change #" + (it.seq || 1) + " • delta " + pct + "%</span><span>" + (it.latencyMs ? (it.latencyMs + "ms") : "") + "</span></div>" +
        "<div class=\\"item-text\\">" + escapeHtml(it.summary || it.draftText || "") + "</div>" +
        (it.ocrDelta ? "<div class=\\"ocr-snippet\\">" + escapeHtml(it.ocrDelta.slice(0, 200)) + "</div>" : "") +
      "</div>";
    }).join("");
    reportSize();
  }
  function handleData(data) {
    if (!data || typeof data !== "object") return;
    if (data.statusText && !data.summary && !data.draftText) {
      document.getElementById("metaLabel").textContent = String(data.statusText);
      return;
    }
    if (data.summary || data.draftText || data.ocrDelta) {
      document.getElementById("metaLabel").textContent =
        "Change #" + (data.seq || items.length + 1) + " • delta " + Math.round(Number(data.changeScore || 0) * 100) + "%";
      items.push(data);
      if (items.length > 20) items.shift();
      renderItems();
    }
  }
  window.addEventListener("message", function (event) {
    var msg = event.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.id && msg.result && msg.result.hostContext) {
      if (msg.result.hostContext.theme === "light") document.body.classList.add("light");
      return;
    }
    var method = msg.method;
    var params = msg.params || {};
    if (method === "notifications/host_context/changed" || method === "ui/notifications/host-context-changed") {
      if (params.theme === "light") document.body.classList.add("light");
      else document.body.classList.remove("light");
    } else if (method === "ui/notifications/tool-result" || method === "notifications/tool_result") {
      handleData(params.result !== undefined ? params.result : params);
    }
  });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(reportSize).observe(document.getElementById("root"));
  }
  sendRequest("ui/initialize", {
    appInfo: { name: "realtime-vision-screen-copilot", version: "0.1.0" },
    appCapabilities: { availableDisplayModes: ["inline", "fullscreen", "pip"] },
    protocolVersion: "0.1"
  });
  reportSize();
})();
</script>
</body>
</html>
"""
