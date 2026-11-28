import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, registerView } from "../core/registry.js";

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
  if (!evalFile) return;
  $("btn-run-eval").disabled = true;
  $("eval-status").textContent = "Running benchmark (this may take a couple minutes)...";
  try {
    const data = await apiJson("/api/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        eval_file: evalFile,
        workspace: appState.workspace,
        compare_baseline: $("eval-baseline-check").checked,
        think: $("eval-think-check").checked,
      }),
    });
    const ret = data.retrieval;
    const qa = data.qa;
    $("eval-summary").innerHTML = `
      <div class="hw-stat"><div class="label">Dense Recall@5</div><div class="val">${(ret.dense_recall_at_5 * 100).toFixed(0)}%</div></div>
      <div class="hw-stat"><div class="label">ONNX Reranked Recall@5</div><div class="val">${(ret.reranked_recall_at_5 * 100).toFixed(0)}% (MRR ${ret.reranked_mrr_at_5.toFixed(2)})</div></div>
      <div class="hw-stat"><div class="label">RAG QA Pass Rate</div><div class="val">${(qa.pass_rate * 100).toFixed(0)}% (Cited ${(qa.citation_rate * 100).toFixed(0)}%)</div></div>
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
        <td>${$("eval-baseline-check").checked ? esc(baseText) : "-"}</td>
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
  }
}

export function registerBenchmarksView() {
  registerView({
    id: "eval",
    label: "Benchmarks",
    icon: "📊",
    iconHtml: icon("eval"),
    order: 40,
    onActivate: () => loadEvalSets(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2>Benchmarks &amp; Ablation</h2>
          <div class="topbar-group">
            <select id="eval-set-select"></select>
            <label class="check-label"><input type="checkbox" id="eval-baseline-check"> Compare Baseline</label>
            <label class="check-label"><input type="checkbox" id="eval-think-check"> Thinking</label>
            <button class="btn btn-primary" id="btn-run-eval">Run Benchmark</button>
          </div>
        </header>

        <div class="card">
          <div id="eval-status" class="muted small">Select an evaluation JSON file and click Run Benchmark.</div>
          <div id="eval-summary" class="hw-grid mt-sm"></div>
        </div>

        <div class="card">
          <h3>Per-Question Results</h3>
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
      `;

      $("btn-run-eval").addEventListener("click", runEval);
    },
  });
}
