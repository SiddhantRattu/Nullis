import { renderChartBlock } from "./charts.js";

export const $ = (id) => document.getElementById(id);

export function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function extractErrorDetail(data, fallback = "Request failed") {
  const detail = data?.detail;
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail)) {
    const msgs = detail
      .map((d) => (typeof d === "string" ? d : d?.msg || JSON.stringify(d)))
      .filter(Boolean);
    if (msgs.length) return msgs.join("; ");
  } else if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return fallback;
}

let _lastVaultLockNotifyAt = 0;

export async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg = extractErrorDetail(data, `${res.status} ${res.statusText}`);
    if (res.status === 423 && (data?.vault_locked || /vault is locked/i.test(msg))) {
      const now = Date.now();
      if (now - _lastVaultLockNotifyAt > 2500) {
        _lastVaultLockNotifyAt = now;
        window.dispatchEvent(new CustomEvent("nullis:vault-locked", { detail: { url, detail: msg } }));
      }
    }
    throw new Error(msg);
  }
  return data;
}

export async function copyText(text, successMsg = "Copied to clipboard") {
  const value = String(text ?? "");
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(value);
      if (successMsg) showToast(successMsg, "ok");
      return true;
    }
  } catch {
    // Fall through to execCommand fallback (common in WebView2 / unfocused / HTTP contexts)
  }
  const prevActive = document.activeElement;
  const ta = document.createElement("textarea");
  ta.value = value;
  ta.setAttribute("readonly", "");
  ta.style.cssText =
    "position:fixed;top:-9999px;left:-9999px;opacity:0;pointer-events:none;user-select:text;-webkit-user-select:text;";
  document.body.appendChild(ta);
  try {
    ta.focus({ preventScroll: true });
    ta.select();
    ta.setSelectionRange(0, value.length);
    const ok = typeof document.execCommand === "function" && document.execCommand("copy");
    if (ok) {
      if (successMsg) showToast(successMsg, "ok");
      return true;
    }
  } catch {
    // Handled below
  } finally {
    ta.remove();
    if (prevActive && typeof prevActive.focus === "function" && prevActive.isConnected) {
      try {
        prevActive.focus({ preventScroll: true });
      } catch {
        // Non-fatal
      }
    }
  }
  showToast("Clipboard unavailable — copy manually", "err");
  return false;
}

export function isSafePluginModuleUrl(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return false;
  try {
    const resolved = new URL(rawUrl, window.location.origin);
    if (resolved.origin !== window.location.origin) return false;
    const p = resolved.pathname;
    if (p.includes("..") || p.includes("\\") || !p.endsWith(".js")) return false;
    return p.startsWith("/api/pro/") || p.startsWith("/static/");
  } catch {
    return false;
  }
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename || "download";
  a.style.display = "none";
  document.body.appendChild(a);
  try {
    a.click();
  } finally {
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

export function showToast(message, kind = "info", timeoutMs = 3600) {
  const stack = $("toast-container");
  if (!stack) return;
  const toast = document.createElement("div");
  toast.className = `toast toast-${kind}`;
  toast.textContent = message;
  stack.appendChild(toast);
  requestAnimationFrame(() => toast.classList.add("show"));
  setTimeout(() => {
    toast.classList.remove("show");
    setTimeout(() => toast.remove(), 220);
  }, timeoutMs);
}

function _formatCiteChipLabel(fname, page) {
  const stem = String(fname || "").replace(/\.[a-z0-9]{1,5}$/i, "").replace(/[_-]+/g, " ").trim();
  const shortStem = stem.length > 18 ? `${stem.slice(0, 17).trimEnd()}…` : stem || fname;
  return `${shortStem} · p.${page}`;
}

function _domainChipLabel(url) {
  try {
    return new URL(url).hostname.replace(/^www\./i, "") || "web";
  } catch {
    return "web";
  }
}

function _renderInline(text) {
  const tokens = [];
  const pushTok = (html) => {
    const idx = tokens.length;
    tokens.push(html);
    return `\u0000TOK_${idx}\u0000`;
  };

  const masked = String(text ?? "").replace(
    /`([^`\n]+)`|\[Web:\s*(https?:\/\/[^\s\]]+)\]|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|\[([^,\]]+\.(?:pdf|md|txt|docx|pptx|xlsx|csv)),\s*p\.(\d+)\]/gi,
    (_, code, webUrl, linkLabel, linkUrl, rawFname, rawPage) => {
      if (code !== undefined) {
        return pushTok(`<code>${esc(code)}</code>`);
      }
      if (webUrl !== undefined) {
        const u = esc(webUrl);
        return pushTok(
          `<a href="${u}" target="_blank" rel="noopener noreferrer" class="cite-btn cite-web" title="${u}">${esc(_domainChipLabel(webUrl))}</a>`
        );
      }
      if (linkLabel !== undefined && linkUrl !== undefined) {
        const u = esc(linkUrl);
        return pushTok(
          `<a href="${u}" target="_blank" rel="noopener noreferrer" class="md-link" title="${u}">${esc(linkLabel)}</a>`
        );
      }
      const chip = esc(_formatCiteChipLabel(rawFname, rawPage));
      const fname = esc(rawFname);
      const page = esc(rawPage);
      return pushTok(
        `<button type="button" class="cite-btn" data-file="${fname}" data-page="${page}" title="${fname}, p.${page}">${chip}</button>`
      );
    }
  );

  let out = esc(masked);
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
  out = out.replace(/\u0000TOK_(\d+)\u0000/g, (_, idx) => tokens[Number(idx)] ?? "");
  return out;
}

const _CHART_SPEC_TYPES = new Set(["bar", "horizontal_bar", "hbar", "line", "area", "pie", "donut"]);

function _normalizeChartType(rawType) {
  return String(rawType || "").toLowerCase().replace(/-/g, "_");
}

function _isChartSpecJson(rawStr) {
  const s = String(rawStr || "").trim();
  if (!s.startsWith("{") || !s.endsWith("}")) return false;
  try {
    const spec = JSON.parse(s);
    if (!spec || typeof spec !== "object") return false;
    const t = _normalizeChartType(spec.type);
    if (!_CHART_SPEC_TYPES.has(t)) return false;
    if (!Array.isArray(spec.labels) || spec.labels.length === 0) return false;
    return Array.isArray(spec.values) || (Array.isArray(spec.datasets) && spec.datasets.length > 0);
  } catch {
    return false;
  }
}

function _looksLikeStreamingChartJson(rawStr) {
  const s = String(rawStr || "").trim();
  if (!s.startsWith("{")) return false;
  return (
    /"type"\s*:\s*"(?:bar|horizontal_bar|horizontal-bar|hbar|line|area|pie|donut)"/i.test(s) ||
    (/"type"\s*:/i.test(s) && /"labels"\s*:/i.test(s))
  );
}

function _pendingChartCardHtml() {
  return `<div class="chart-card chart-pending"><div class="chart-head"><span>Rendering chart...</span></div><div class="small muted">Building visualization...</div></div>`;
}

function _scanBalancedJsonLines(lines, startIdx) {
  let depth = 0;
  let inStr = false;
  let escaped = false;
  let started = false;
  const maxEnd = Math.min(lines.length - 1, startIdx + 160);
  for (let idx = startIdx; idx <= maxEnd; idx++) {
    const ln = lines[idx];
    for (let k = 0; k < ln.length; k++) {
      const ch = ln[k];
      if (escaped) {
        escaped = false;
        continue;
      }
      if (inStr) {
        if (ch === "\\") escaped = true;
        else if (ch === '"') inStr = false;
        continue;
      }
      if (ch === '"') {
        inStr = true;
        continue;
      }
      if (ch === "{") {
        depth++;
        started = true;
      } else if (ch === "}") {
        depth--;
        if (started && depth === 0) {
          return {
            closed: true,
            endIdx: idx,
            text: lines.slice(startIdx, idx + 1).join("\n").trim(),
          };
        }
      }
    }
  }
  return {
    closed: false,
    endIdx: maxEnd,
    text: lines.slice(startIdx).join("\n").trim(),
  };
}

export function renderMarkdown(raw) {
  const text = String(raw ?? "");
  const codeBlocks = [];
  let placeholderText = text.replace(/```([\w-]*)\r?\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push({ lang: lang || "", code: code.replace(/\s+$/, "") });
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });

  // Hide unclosed streaming ```chart / ```json chart blocks until closing fence arrives
  placeholderText = placeholderText.replace(/(^|\n)```([\w-]*)\r?\n?([\s\S]*)$/, (full, lead, lang, body) => {
    const normLang = String(lang || "").toLowerCase();
    const isChartFence =
      normLang === "chart" ||
      normLang === "nullis-chart" ||
      ((normLang === "json" || normLang === "") && _looksLikeStreamingChartJson(body));
    return isChartFence ? `${lead}\n@@CHARTPENDING@@\n` : full;
  });

  const lines = placeholderText.split(/\r?\n/);
  const htmlParts = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (trimmed === "@@CHARTPENDING@@") {
      htmlParts.push(_pendingChartCardHtml());
      i++;
      continue;
    }

    const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (codeMatch) {
      const blk = codeBlocks[Number(codeMatch[1])];
      if (blk) {
        const lang = (blk.lang || "").toLowerCase();
        if (lang === "chart" || lang === "nullis-chart" || ((lang === "json" || lang === "") && _isChartSpecJson(blk.code))) {
          htmlParts.push(renderChartBlock(blk.code));
        } else {
          htmlParts.push(
            `<div class="code-wrap"><div class="code-head"><span>${esc(blk.lang || "code")}</span><button type="button" class="btn-copy-code">Copy</button></div><pre><code>${esc(blk.code)}</code></pre></div>`
          );
        }
        i++;
        continue;
      }
    }

    if (/^\{\s*(?:"|$)/.test(trimmed)) {
      const scanned = _scanBalancedJsonLines(lines, i);
      if (scanned.closed && _isChartSpecJson(scanned.text)) {
        htmlParts.push(renderChartBlock(scanned.text));
        i = scanned.endIdx + 1;
        continue;
      }
      if (!scanned.closed && _looksLikeStreamingChartJson(scanned.text)) {
        htmlParts.push(_pendingChartCardHtml());
        i = lines.length;
        continue;
      }
    }

    if (!trimmed) {
      i++;
      continue;
    }

    // Horizontal rule (---, ***, ___)
    if (/^([-*_])(?:\s*\1){2,}$/.test(trimmed)) {
      htmlParts.push(`<hr class="md-hr">`);
      i++;
      continue;
    }

    // Blockquote (> ...)
    if (/^>\s?/.test(trimmed)) {
      const quoteLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        quoteLines.push(_renderInline(lines[i].trim().replace(/^>\s?/, "")));
        i++;
      }
      htmlParts.push(`<blockquote class="md-quote">${quoteLines.join("<br>")}</blockquote>`);
      continue;
    }

    // Markdown pipe table
    if (trimmed.startsWith("|") && i + 1 < lines.length && /^\|?[\s:-]+\|/.test(lines[i + 1].trim())) {
      const parseRow = (rowStr) =>
        rowStr
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseRow(trimmed);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        bodyRows.push(parseRow(lines[i]));
        i++;
      }
      const th = headers.map((h) => `<th>${_renderInline(h)}</th>`).join("");
      const trs = bodyRows
        .map((r) => `<tr>${r.map((c) => `<td>${_renderInline(c)}</td>`).join("")}</tr>`)
        .join("");
      htmlParts.push(`<div class="md-table-wrap"><table class="data-table"><thead><tr>${th}</tr></thead><tbody>${trs}</tbody></table></div>`);
      continue;
    }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const lvl = Math.min(hMatch[1].length + 1, 5);
      htmlParts.push(`<h${lvl}>${_renderInline(hMatch[2])}</h${lvl}>`);
      i++;
      continue;
    }

    // Bullet / numbered lists
    if (/^[-*•]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
      const isOrdered = /^\d+\.\s+/.test(trimmed);
      const tag = isOrdered ? "ol" : "ul";
      const items = [];
      while (
        i < lines.length &&
        (isOrdered ? /^\d+\.\s+/.test(lines[i].trim()) : /^[-*•]\s+/.test(lines[i].trim()))
      ) {
        const content = lines[i].trim().replace(isOrdered ? /^\d+\.\s+/ : /^[-*•]\s+/, "");
        items.push(`<li>${_renderInline(content)}</li>`);
        i++;
      }
      htmlParts.push(`<${tag} class="md-list">${items.join("")}</${tag}>`);
      continue;
    }

    // Paragraph (always consume at least the starting line so bare `{...}` or unmatched markers never loop infinitely)
    const paraLines = [];
    while (
      i < lines.length &&
      (paraLines.length === 0 ||
        (lines[i].trim() &&
          !/^([-*_])(?:\s*\1){2,}$/.test(lines[i].trim()) &&
          !/^>\s?/.test(lines[i].trim()) &&
          !/^#{1,4}\s+/.test(lines[i].trim()) &&
          !/^[-*•]\s+/.test(lines[i].trim()) &&
          !/^\d+\.\s+/.test(lines[i].trim()) &&
          !/^\{\s*(?:"|$)/.test(lines[i].trim()) &&
          !(lines[i].trim().startsWith("|") && i + 1 < lines.length && /^\|?[\s:-]+\|/.test(lines[i + 1].trim())) &&
          lines[i].trim() !== "@@CHARTPENDING@@" &&
          !/^@@CODEBLOCK_\d+@@$/.test(lines[i].trim())))
    ) {
      paraLines.push(_renderInline(lines[i].trim()));
      i++;
    }
    htmlParts.push(`<p>${paraLines.join("<br>")}</p>`);
  }

  return htmlParts.join("");
}
