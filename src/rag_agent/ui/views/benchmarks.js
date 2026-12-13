import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, registerView } from "../core/registry.js";

async function loadPerformanceBaseline() {
  const card = $("eval-perf-card");
  if (!card) return;
  try {
    const perf = await apiJson("/api/eval/performance");
    if (!perf || !perf.available) {
      card.innerHTML = `<div class="muted small">No saved v0.2.2 benchmark snapshot yet. Run <code>python scripts/run_benchmarks.py</code> to generate <code>eval/results_performance.json</code>.</div>`;
      return;
    }
    const meta = perf.metadata || {};
    const hw = meta.hardware || {};
    const cfg = meta.config || {};
    const sqa = perf.sample_qa || {};
    const sRet = sqa.retrieval || {};
    const sQa = sqa.qa || {};
    const fp = perf.four_pillars || {};
    const fpOverall = fp.overall || {};
    const micro = perf.engine_microbenchmarks || {};

    const gpuLabel = hw.gpu_name ? `${hw.gpu_name} (${hw.gpu_vram_mb ? `${Math.round(hw.gpu_vram_mb / 1024)} GB` : "GPU"})` : "CPU";
    const ramLabel = hw.ram_total_gb ? `${hw.ram_total_gb} GB RAM` : "";
    const pct = (v) => (v == null ? "-" : `${(Number(v) * 100).toFixed(1)}%`);

    const kpiHtml = `
      <div class="hw-grid mt-sm">
        <div class="hw-stat"><div class="label">Sample QA Pass</div><div class="val">${pct(sQa.pass_rate)}</div></div>
        <div class="hw-stat"><div class="label">Reranked Recall@5</div><div class="val">${pct(sRet.reranked_recall_at_5)}</div></div>
        <div class="hw-stat"><div class="label">Reranked MRR@5</div><div class="val">${sRet.reranked_mrr_at_5 != null ? Number(sRet.reranked_mrr_at_5).toFixed(3) : "-"}</div></div>
        <div class="hw-stat"><div class="label">Inline Citations</div><div class="val">${pct(sQa.citation_rate)}</div></div>
        <div class="hw-stat"><div class="label">Unanswerable Refusal</div><div class="val">${pct(sQa.refusal_acc)}</div></div>
        <div class="hw-stat"><div class="label">4-Pillar Avg Pass</div><div class="val">${pct(fpOverall.avg_pass_rate)}</div></div>
      </div>
    `;

    const pillarRows = (fp.pillars || [])
      .map(
        (p) => `
          <tr>
            <td><strong>${esc(p.pillar)}</strong></td>
            <td>${esc(p.name || p.pillar)}</td>
            <td>${pct(p.reranked_recall_at_5)}</td>
            <td>${pct(p.pass_rate)}</td>
            <td>${pct(p.citation_rate)}</td>
            <td>${p.avg_latency_s != null ? `${Number(p.avg_latency_s).toFixed(2)}s` : "-"}</td>
          </tr>
        `
      )
      .join("");

    const microMeta = [
      ["quantized_shortlist_cascade", "Quantized Shortlist Cascade (2K x 768d)", (m) => `${m.speedup_x}x vs exact (${m.exact_median_ms}ms), ${pct(m.top5_overlap)} top-5 overlap`],
      ["hybrid_search_fts_vec", "Hybrid Search (sqlite-vec + FTS5 RRF)", (m) => `${m.corpus_chunks || 0} chunks · ${m.lexical_backend || "bm25"}`],
      ["duckdb_readonly_sql", "Read-Only DuckDB SQL Aggregation", (m) => `${(m.rows_queried || 0).toLocaleString()} rows -> ${m.groups_returned || 0} groups`],
      ["citefix_trust_calibration", "CiteFix + Conformal Trust Score", (m) => `Tier: ${m.trust_tier || "-"}`],
      ["reconcile_and_clause_diff", "Prose-vs-DuckDB Reconcile + Clause Diff", (m) => `${m.clauses_compared || 0} clauses diffed`],
      ["eu_ai_act_ed25519_provenance", "EU AI Act Art. 50 Ed25519 Sign + Verify", (m) => `MD/DOCX/PDF · Verified: ${m.all_verified ? "Yes" : "No"}`],
      ["local_mcp_rpc", "Local MCP RPC + Schema Pin Verify", (m) => `Pins Verified: ${m.verified_pins ? "Yes" : "No"}`],
    ];
    const microRows = microMeta
      .filter(([key]) => micro[key])
      .map(([key, title, noteFn]) => {
        const m = micro[key];
        return `
          <tr>
            <td>${esc(title)}</td>
            <td>${Number(m.median_ms || 0).toFixed(2)} ms</td>
            <td>${Number(m.p95_ms || 0).toFixed(2)} ms</td>
            <td class="muted small">${esc(noteFn(m))}</td>
          </tr>
        `;
      })
      .join("");

    card.innerHTML = `
      <div class="row-between">
        <div>
          <h3>Verified v${esc(meta.version || "0.2.2")} Performance Baseline</h3>
          <div class="muted small">${esc(gpuLabel)} · ${esc(ramLabel)} · LLM: <code>${esc(cfg.llm_model || "n/a")}</code> · Reranker: <code>${esc(cfg.reranker_model || "ettin-32m")}</code></div>
        </div>
        <span class="badge badge-ok">Measured Snapshot</span>
      </div>
      ${kpiHtml}
      ${pillarRows ? `
        <h4 class="mt-md mb-sm">4-Pillar Public Benchmark Breakdown</h4>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Pillar</th><th>Dataset</th><th>Recall@5</th><th>QA Pass</th><th>Cited</th><th>Avg Latency</th></tr></thead>
            <tbody>${pillarRows}</tbody>
          </table>
        </div>
      ` : ""}
      ${microRows ? `
        <h4 class="mt-md mb-sm">Core Engine Microbenchmarks</h4>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Operation</th><th>Median</th><th>P95</th><th>Notes</th></tr></thead>
            <tbody>${microRows}</tbody>
          </table>
        </div>
      ` : ""}
    `;
  } catch (err) {
    card.innerHTML = `<div class="muted small">Could not load v0.2.2 performance baseline: ${esc(err.message)}</div>`;
  }
}

async function loadEvalSets() {
  try {
    const data = await apiJson("/api/eval/sets");
    const sel = $("eval-set-select");
    if (!sel) return;
    sel.innerHTML = "";
    (data.sets || []).forEach((s) => sel.add(new Option(s, s)));
  } catch (err) {
    $("eval-status").textContent = `Failed to load eval sets: ${err.message}`;
  }
}

async function runEval() {
  const evalFile = $("eval-set-select").value;
  if (!evalFile) {
    showToast("No evaluation benchmark sets found.", "err");
    return;
  }
  const compareBaseline = $("eval-baseline-check").checked;
  const think = $("eval-think-check").checked;
  $("btn-run-eval").disabled = true;
  $("btn-run-pillars").disabled = true;
  $("eval-status").textContent = "Running benchmark (this may take a couple minutes)...";
  try {
    const data = await apiJson("/api/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        eval_file: evalFile,
        workspace: appState.workspace,
        compare_baseline: compareBaseline,
        think,
      }),
    });
    const ret = data.retrieval;
    const qa = data.qa;
    const eb = qa.error_breakdown || {};
    $("eval-summary").innerHTML = `
      <div class="hw-stat"><div class="label">Dense Recall@5</div><div class="val">${(ret.dense_recall_at_5 * 100).toFixed(0)}%</div></div>
      <div class="hw-stat"><div class="label">ONNX Reranked Recall@5</div><div class="val">${(ret.reranked_recall_at_5 * 100).toFixed(0)}% (MRR ${ret.reranked_mrr_at_5.toFixed(2)})</div></div>
      <div class="hw-stat"><div class="label">RAG QA Pass Rate</div><div class="val">${(qa.pass_rate * 100).toFixed(0)}% (Cited ${(qa.citation_rate * 100).toFixed(0)}%)</div></div>
      <div class="hw-stat"><div class="label">3-Tier Error Breakdown</div><div class="val">Ret ${eb.retrieval_error || 0} · Reas ${eb.reasoning_error || 0} · Halluc ${eb.hallucination || 0}</div></div>
      <div class="hw-stat"><div class="label">Baseline Keyword Acc</div><div class="val">${qa.baseline_answerable_keyword_acc != null ? `${(qa.baseline_answerable_keyword_acc * 100).toFixed(0)}%` : "Not run"}</div></div>
    `;
    const tbody = $("eval-details-body");
    tbody.innerHTML = "";
    (data.details || []).forEach((r) => {
      const tr = document.createElement("tr");
      const baseText = r.unanswerable
        ? r.baseline_refusal
          ? "Refused"
          : "Hallucinated"
        : `${Math.round((r.baseline_kw_score || 0) * 100)}%`;
      const ragText = r.unanswerable
        ? r.rag_pass
          ? "Refused"
          : "Hallucinated"
        : `${Math.round((r.rag_kw_score || 0) * 100)}%`;
      tr.innerHTML = `
        <td>${esc(r.id)}</td>
        <td>${esc(r.question)}</td>
        <td>${compareBaseline ? esc(baseText) : "-"}</td>
        <td>${esc(ragText)}</td>
        <td>${r.rag_cited ? "Y" : "N"}</td>
        <td>${Number(r.rag_top_rerank || 0).toFixed(2)}</td>
        <td><span class="badge ${r.rag_pass ? "badge-ok" : "badge-err"}">${r.rag_pass ? "PASS" : "FAIL"}</span></td>
      `;
      tbody.appendChild(tr);
    });
    $("eval-status").textContent = `Benchmark complete for ${data.model} (think=${data.think}).`;
    showToast("Benchmark complete", "ok");
  } catch (err) {
    $("eval-status").textContent = `Benchmark error: ${err.message}`;
    showToast(err.message, "err");
  } finally {
    $("btn-run-eval").disabled = false;
    $("btn-run-pillars").disabled = false;
  }
}

export function registerBenchmarksView() {
  registerView({
    id: "eval",
    label: "Benchmarks",
    icon: "📊",
    iconHtml: icon("eval"),
    order: 40,
    devOnly: true,
    onActivate: () => {
      loadEvalSets();
      loadPerformanceBaseline();
    },
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2>Benchmarks &amp; Ablation</h2>
          <div class="topbar-group">
            <select id="eval-set-select"></select>
            <label class="check-label"><input type="checkbox" id="eval-baseline-check"> Compare Baseline</label>
            <label class="check-label"><input type="checkbox" id="eval-think-check"> Thinking</label>
            <button class="btn btn-primary" id="btn-run-eval">Run Benchmark</button>
            <button class="btn btn-ghost" id="btn-run-pillars">Run 4-Pillar Public Suite</button>
          </div>
        </header>

        <div class="card" id="eval-perf-card">
          <div class="muted small">Loading verified v0.2.2 performance baseline...</div>
        </div>

        <div class="card">
          <div id="eval-status" class="muted small">Select an evaluation JSON file and click Run Benchmark.</div>
          <div id="eval-summary" class="hw-grid mt-sm"></div>
        </div>

        <div class="card">
          <h3>Per-Question Results</h3>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Question</th>
                  <th>Baseline</th>
                  <th>RAG</th>
                  <th>Cited</th>
                  <th>Rerank</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody id="eval-details-body"></tbody>
            </table>
          </div>
        </div>
      `;

      $("btn-run-eval").addEventListener("click", runEval);
      $("btn-run-pillars").addEventListener("click", async () => {
        $("btn-run-pillars").disabled = true;
        $("btn-run-eval").disabled = true;
        $("eval-status").textContent = "Running 4-pillar suite (FRAMES, Legal, FinanceBench, KramaBench)...";
        try {
          const rep = await apiJson("/api/eval/pillars/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ compare_baseline: $("eval-baseline-check").checked }),
          });
          const ov = rep.overall || {};
          const eb = ov.error_breakdown || {};
          $("eval-summary").innerHTML = `
            <div class="hw-stat"><div class="label">Pillars Run</div><div class="val">${ov.pillar_count || 0}</div></div>
            <div class="hw-stat"><div class="label">Avg Recall@5</div><div class="val">${((ov.avg_reranked_recall_at_5 || 0) * 100).toFixed(0)}%</div></div>
            <div class="hw-stat"><div class="label">Avg QA Pass</div><div class="val">${((ov.avg_pass_rate || 0) * 100).toFixed(0)}%</div></div>
            <div class="hw-stat"><div class="label">3-Tier Errors</div><div class="val">Ret ${eb.retrieval_error || 0} · Reas ${eb.reasoning_error || 0} · Halluc ${eb.hallucination || 0}</div></div>
          `;
          const tbody = $("eval-details-body");
          if (tbody) {
            tbody.innerHTML = (rep.pillars || [])
              .map(
                (p) => `
                  <tr>
                    <td>${esc(p.pillar)}</td>
                    <td>${esc(p.name || p.pillar)}</td>
                    <td>-</td>
                    <td>${Math.round(Number(p.qa?.pass_rate || 0) * 100)}%</td>
                    <td>${Math.round(Number(p.qa?.citation_rate || 0) * 100)}%</td>
                    <td>${Number(p.retrieval?.reranked_recall_at_5 || 0).toFixed(2)}</td>
                    <td><span class="badge ${Number(p.qa?.pass_rate || 0) >= 0.7 ? "badge-ok" : "badge-warn"}">PILLAR</span></td>
                  </tr>
                `
              )
              .join("");
          }
          $("eval-status").textContent = `4-pillar suite complete (${rep.model}).`;
          showToast("4-pillar benchmark complete", "ok");
        } catch (err) {
          $("eval-status").textContent = `4-pillar error: ${err.message}`;
          showToast(err.message, "err");
        } finally {
          $("btn-run-pillars").disabled = false;
          $("btn-run-eval").disabled = false;
        }
      });
    },
  });
}
