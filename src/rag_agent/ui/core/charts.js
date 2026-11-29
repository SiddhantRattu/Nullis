/* Monochrome Inline SVG Chart Renderer for Nullis (Zero External Dependencies) */

function escSvg(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtNum(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v ?? "");
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return Number.isInteger(n) ? String(n) : n.toFixed(2);
}

const SERIES_SHADES = [
  "var(--text)",
  "var(--muted)",
  "var(--text-secondary)",
  "var(--border-strong)",
];

function buildCsvDataUri(spec, labels, seriesList) {
  const rows = [];
  const headers = ["label", ...seriesList.map((s) => s.label || "value")];
  const csvEsc = (c) => {
    let s = String(c ?? "");
    if (s && /^[=+\-@\t\r]/.test(s) && !/^[+-]?\d+(?:\.\d+)?%?$/.test(s.trim())) {
      s = `'${s}`;
    }
    return `"${s.replaceAll('"', '""')}"`;
  };
  rows.push(headers.map(csvEsc).join(","));
  labels.forEach((lbl, idx) => {
    const vals = seriesList.map((s) => (s.values && s.values[idx] != null ? s.values[idx] : ""));
    rows.push([lbl, ...vals].map(csvEsc).join(","));
  });
  return encodeURIComponent(rows.join("\n"));
}

function renderBarOrLineSvg(type, spec, labels, seriesList) {
  const W = 560;
  const H = 260;
  const padL = 56;
  const padR = 20;
  const padT = 22;
  const padB = 54;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allVals = seriesList.flatMap((s) =>
    (s.values || []).map((v) => Number(v)).filter(Number.isFinite)
  );
  const rawMax = allVals.length ? Math.max(...allVals, 0) : 1;
  const rawMin = allVals.length ? Math.min(...allVals, 0) : 0;
  const maxV = rawMax === rawMin ? rawMin + 1 : rawMax * 1.08;
  const minV = rawMin < 0 ? rawMin * 1.08 : 0;
  const span = maxV - minV || 1;
  const yFor = (val) => padT + plotH - ((val - minV) / span) * plotH;
  const zeroY = yFor(0);

  const parts = [];
  // Horizontal grid lines + Y ticks
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const val = minV + span * (1 - frac);
    const y = padT + plotH * frac;
    parts.push(
      `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-width="1" stroke-dasharray="${i === 4 ? "0" : "3 3"}"/>`,
      `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">${escSvg(fmtNum(val))}</text>`
    );
  }
  if (minV < 0 && maxV > 0) {
    parts.push(
      `<line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}" stroke="var(--border-strong)" stroke-width="1.2"/>`
    );
  }

  const n = Math.max(labels.length, 1);
  const sCount = seriesList.length;

  if (type === "line" || type === "area") {
    seriesList.forEach((series, sIdx) => {
      const shade = SERIES_SHADES[sIdx % SERIES_SHADES.length];
      const pts = labels.map((_, idx) => {
        const x = n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW;
        const val = Number((series.values || [])[idx] ?? 0);
        return { x, y: yFor(Number.isFinite(val) ? val : 0), val };
      });
      const d = pts
        .map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
        .join(" ");
      if (type === "area" && pts.length > 1) {
        const areaD = `${d} L ${pts[pts.length - 1].x.toFixed(1)} ${zeroY.toFixed(1)} L ${pts[0].x.toFixed(1)} ${zeroY.toFixed(1)} Z`;
        parts.push(`<path d="${areaD}" fill="${shade}" opacity="0.12"/>`);
      }
      parts.push(
        `<path d="${d}" fill="none" stroke="${shade}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>`
      );
      pts.forEach((p) => {
        parts.push(
          `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" fill="var(--bg-card)" stroke="${shade}" stroke-width="2"><title>${escSvg(series.label || "Value")}: ${escSvg(fmtNum(p.val))}</title></circle>`
        );
      });
    });
  } else {
    const slotW = plotW / n;
    const groupW = slotW * 0.72;
    const barW = Math.max(4, Math.min(42, groupW / Math.max(sCount, 1)));
    labels.forEach((lbl, idx) => {
      const groupLeft = padL + idx * slotW + (slotW - barW * sCount) / 2;
      seriesList.forEach((series, sIdx) => {
        const raw = Number((series.values || [])[idx] ?? 0);
        const val = Number.isFinite(raw) ? raw : 0;
        const yVal = yFor(val);
        const top = Math.min(yVal, zeroY);
        const bh = Math.max(1.5, Math.abs(zeroY - yVal));
        const bx = groupLeft + sIdx * barW;
        const shade = SERIES_SHADES[sIdx % SERIES_SHADES.length];
        parts.push(
          `<rect x="${bx.toFixed(1)}" y="${top.toFixed(1)}" width="${Math.max(2, barW - 2).toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${shade}"><title>${escSvg(lbl)} (${escSvg(series.label || "Value")}): ${escSvg(fmtNum(val))}</title></rect>`
        );
        if (n <= 10 && sCount === 1) {
          parts.push(
            `<text x="${(bx + barW / 2 - 1).toFixed(1)}" y="${Math.max(12, top - 5).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="var(--text-secondary)" font-family="var(--mono)">${escSvg(fmtNum(val))}</text>`
          );
        }
      });
    });
  }

  // X axis labels
  const skipStep = n > 12 ? Math.ceil(n / 10) : 1;
  labels.forEach((lbl, idx) => {
    if (idx % skipStep !== 0 && idx !== n - 1) return;
    const x =
      type === "line" || type === "area"
        ? n === 1
          ? padL + plotW / 2
          : padL + (idx / (n - 1)) * plotW
        : padL + (idx + 0.5) * (plotW / n);
    const shortLbl = String(lbl).length > 14 ? `${String(lbl).slice(0, 12)}..` : String(lbl);
    parts.push(
      `<text x="${x.toFixed(1)}" y="${(H - 22).toFixed(1)}" text-anchor="middle" font-size="10" fill="var(--text-secondary)">${escSvg(shortLbl)}</text>`
    );
  });

  if (spec.x_label) {
    parts.push(
      `<text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle" font-size="10" fill="var(--muted)">${escSvg(spec.x_label)}</text>`
    );
  }
  if (spec.y_label) {
    parts.push(
      `<text x="14" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" font-size="10" fill="var(--muted)" transform="rotate(-90 14 ${(padT + plotH / 2).toFixed(1)})">${escSvg(spec.y_label)}</text>`
    );
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="${escSvg(spec.title || "Chart")}">${parts.join("")}</svg>`;
}

function renderHorizontalBarSvg(spec, labels, seriesList) {
  const values = (seriesList[0]?.values || []).map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  const rowH = 26;
  const padL = 135;
  const padR = 60;
  const padT = 14;
  const padB = 18;
  const W = 560;
  const H = Math.max(120, padT + padB + labels.length * rowH);
  const plotW = W - padL - padR;
  const maxV = Math.max(...values.map(Math.abs), 1);

  const parts = [];
  labels.forEach((lbl, idx) => {
    const val = values[idx] ?? 0;
    const y = padT + idx * rowH;
    const bw = Math.max(2, (Math.max(val, 0) / maxV) * plotW);
    const shortLbl = String(lbl).length > 18 ? `${String(lbl).slice(0, 16)}..` : String(lbl);
    parts.push(
      `<text x="${padL - 8}" y="${(y + 16).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--text-secondary)">${escSvg(shortLbl)}</text>`,
      `<rect x="${padL}" y="${(y + 4).toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="2" fill="var(--text)"><title>${escSvg(lbl)}: ${escSvg(fmtNum(val))}</title></rect>`,
      `<text x="${(padL + bw + 6).toFixed(1)}" y="${(y + 16).toFixed(1)}" font-size="10" fill="var(--muted)" font-family="var(--mono)">${escSvg(fmtNum(val))}</text>`
    );
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="${escSvg(spec.title || "Horizontal Bar Chart")}">${parts.join("")}</svg>`;
}

function renderPieSvg(spec, labels, seriesList, isDonut = false) {
  const vals = (seriesList[0]?.values || []).map((v) => Math.max(0, Number(v) || 0));
  const total = vals.reduce((a, b) => a + b, 0) || 1;
  const W = 540;
  const H = 220;
  const cx = 120;
  const cy = 110;
  const r = 82;
  const ir = isDonut ? 44 : 0;

  let startAngle = -Math.PI / 2;
  const parts = [];
  const legend = [];

  labels.forEach((lbl, idx) => {
    const v = vals[idx] ?? 0;
    const angle = (v / total) * Math.PI * 2;
    const endAngle = startAngle + angle;
    const largeArc = angle > Math.PI ? 1 : 0;
    const shade = SERIES_SHADES[idx % SERIES_SHADES.length];
    const opacity = Math.max(0.25, 1 - (idx % 5) * 0.16);
    const tip = `<title>${escSvg(lbl)}: ${escSvg(fmtNum(v))} (${((v / total) * 100).toFixed(1)}%)</title>`;

    if (v > 0 && angle >= Math.PI * 2 - 1e-4) {
      if (ir > 0) {
        const d = `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx} ${cy + r} A ${r} ${r} 0 1 1 ${cx} ${cy - r} M ${cx} ${cy - ir} A ${ir} ${ir} 0 1 0 ${cx} ${cy + ir} A ${ir} ${ir} 0 1 0 ${cx} ${cy - ir} Z`;
        parts.push(
          `<path d="${d}" fill="${shade}" fill-rule="evenodd" opacity="${opacity.toFixed(2)}" stroke="var(--bg-card)" stroke-width="1.5">${tip}</path>`
        );
      } else {
        parts.push(
          `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${shade}" opacity="${opacity.toFixed(2)}" stroke="var(--bg-card)" stroke-width="1.5">${tip}</circle>`
        );
      }
    } else if (v > 0) {
      const x1 = cx + r * Math.cos(startAngle);
      const y1 = cy + r * Math.sin(startAngle);
      const x2 = cx + r * Math.cos(endAngle);
      const y2 = cy + r * Math.sin(endAngle);

      let d;
      if (ir > 0) {
        const ix1 = cx + ir * Math.cos(endAngle);
        const iy1 = cy + ir * Math.sin(endAngle);
        const ix2 = cx + ir * Math.cos(startAngle);
        const iy2 = cy + ir * Math.sin(startAngle);
        d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 ${largeArc} 1 ${x2.toFixed(1)} ${y2.toFixed(1)} L ${ix1.toFixed(1)} ${iy1.toFixed(1)} A ${ir} ${ir} 0 ${largeArc} 0 ${ix2.toFixed(1)} ${iy2.toFixed(1)} Z`;
      } else {
        d = `M ${cx} ${cy} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 ${largeArc} 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z`;
      }
      parts.push(
        `<path d="${d}" fill="${shade}" opacity="${opacity.toFixed(2)}" stroke="var(--bg-card)" stroke-width="1.5">${tip}</path>`
      );
    }

    if (idx < 8) {
      const ly = 26 + idx * 22;
      const pct = ((v / total) * 100).toFixed(1);
      legend.push(
        `<rect x="240" y="${ly - 9}" width="10" height="10" rx="2" fill="${shade}" opacity="${opacity.toFixed(2)}"/>`,
        `<text x="256" y="${ly}" font-size="11" fill="var(--text-secondary)">${escSvg(String(lbl).slice(0, 22))} — ${escSvg(fmtNum(v))} (${pct}%)</text>`
      );
    }
    startAngle = endAngle;
  });

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="${escSvg(spec.title || "Pie Chart")}">${parts.join("")}${legend.join("")}</svg>`;
}

export function renderChartBlock(rawCode) {
  let spec;
  try {
    spec = JSON.parse(String(rawCode || "").trim());
  } catch {
    return `<div class="chart-card chart-pending"><div class="chart-head"><span>Rendering chart...</span></div><pre class="small muted" style="margin:0;white-space:pre-wrap;">${escSvg(rawCode)}</pre></div>`;
  }

  if (!spec || typeof spec !== "object") {
    return `<div class="chart-card"><div class="muted small">Invalid chart specification.</div></div>`;
  }

  const chartType = String(spec.type || "bar").toLowerCase().replace("-", "_");
  const title = String(spec.title || "Data Visualization");
  const labels = Array.isArray(spec.labels) ? spec.labels.map(String) : [];
  let seriesList = [];
  if (Array.isArray(spec.datasets) && spec.datasets.length) {
    seriesList = spec.datasets.map((d) => ({
      label: String(d.label || "Value"),
      values: Array.isArray(d.values) ? d.values : [],
    }));
  } else if (Array.isArray(spec.values)) {
    seriesList = [{ label: String(spec.y_label || "Value"), values: spec.values }];
  }

  if (!labels.length || !seriesList.length) {
    return `<div class="chart-card"><div class="chart-head"><span>${escSvg(title)}</span></div><div class="muted small">Chart needs non-empty labels and values.</div></div>`;
  }

  let svgHtml = "";
  if (chartType === "horizontal_bar" || chartType === "hbar") {
    svgHtml = renderHorizontalBarSvg(spec, labels, seriesList);
  } else if (chartType === "pie" || chartType === "donut") {
    svgHtml = renderPieSvg(spec, labels, seriesList, chartType === "donut");
  } else {
    svgHtml = renderBarOrLineSvg(chartType, spec, labels, seriesList);
  }

  const csvEncoded = buildCsvDataUri(spec, labels, seriesList);
  const safeSlug = title.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "chart";

  return `
    <div class="chart-card">
      <div class="chart-head">
        <div>
          <span class="chart-title">${escSvg(title)}</span>
          <span class="badge">${escSvg(chartType)}</span>
        </div>
        <div class="row-gap">
          <button type="button" class="btn btn-ghost btn-xs btn-chart-csv" data-chart-csv="${csvEncoded}">Copy CSV</button>
          <button type="button" class="btn btn-ghost btn-xs btn-chart-svg" data-chart-name="${escSvg(safeSlug)}.svg">Download SVG</button>
        </div>
      </div>
      <div class="chart-svg-wrap">${svgHtml}</div>
    </div>
  `;
}
