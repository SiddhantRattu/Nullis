import { renderChartBlock } from "./charts.js";

export const $ = (id) => document.getElementById(id);

export function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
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
    throw new Error(extractErrorDetail(data, `${res.status} ${res.statusText}`));
  }
  return data;
}

export async function copyText(text, successMsg = "Copied to clipboard") {
  try {
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== "function") {
      throw new Error("Clipboard API unavailable");
    }
    await navigator.clipboard.writeText(String(text ?? ""));
    if (successMsg) showToast(successMsg, "ok");
    return true;
  } catch {
    showToast("Clipboard unavailable — copy manually", "err");
    return false;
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

function _renderInline(text) {
  let out = esc(text);
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(
    /\[([^,\]]+\.(?:pdf|md|txt|docx|pptx|xlsx|csv)),\s*p\.(\d+)\]/gi,
    (_, fname, page) =>
      `<button type="button" class="cite-btn" data-file="${fname}" data-page="${page}">[${fname}, p.${page}]</button>`
  );
  return out;
}

export function renderMarkdown(raw) {
  const text = String(raw ?? "");
  const codeBlocks = [];
  const placeholderText = text.replace(/```([\w-]*)\r?\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push({ lang: lang || "", code: code.replace(/\s+$/, "") });
    return `\n@@CODEBLOCK_${idx}@@\n`;
  });

  const lines = placeholderText.split(/\r?\n/);
  const htmlParts = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
    if (codeMatch) {
      const blk = codeBlocks[Number(codeMatch[1])];
      if (blk) {
        const lang = (blk.lang || "").toLowerCase();
        if (lang === "chart" || lang === "nullis-chart") {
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

    if (!trimmed) {
      i++;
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

    // Paragraph
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^#{1,4}\s+/.test(lines[i].trim()) &&
      !/^[-*•]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      !/^@@CODEBLOCK_\d+@@$/.test(lines[i].trim())
    ) {
      paraLines.push(_renderInline(lines[i].trim()));
      i++;
    }
    htmlParts.push(`<p>${paraLines.join("<br>")}</p>`);
  }

  return htmlParts.join("");
}
