import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, on, registerView } from "../core/registry.js";

let _lastCsv = "";

export function registerExtractView() {
  registerView({
    id: "extract",
    label: "Batch Extract",
    generalLabel: "Extract to Table",
    icon: "📋",
    iconHtml: icon("extract"),
    order: 25,
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2><span class="general-only">Extract Info to a Spreadsheet</span><span class="dev-only">Structured Batch Extraction (PDFs / Office -&gt; CSV)</span></h2>
          <button type="button" class="btn btn-ghost hidden" id="btn-download-csv">Download CSV</button>
        </header>

        <div class="card">
          <div class="form-grid">
            <label><span class="general-only">Project</span><span class="dev-only">Workspace</span>
              <select id="extract-ws-select"></select>
            </label>
            <label>Fields to Extract (comma-separated)
              <input type="text" id="extract-fields" value="max_payload, rate_limit, retention_hot, retention_cold">
            </label>
            <label>Extra Instructions (optional)
              <input type="text" id="extract-instructions" placeholder="Include units (MB, days, ms)">
            </label>
          </div>
          <div class="row-gap mt-sm">
            <button type="button" class="btn btn-primary" id="btn-run-extract"><span class="general-only">Create Table</span><span class="dev-only">Extract Across Documents</span></button>
            <span class="muted small" id="extract-status">Pulls structured fields across every document in the selected project.</span>
          </div>
        </div>

        <div class="card">
          <h3>Extracted Table</h3>
          <div class="md-table-wrap">
            <table class="data-table">
              <thead id="extract-thead"></thead>
              <tbody id="extract-tbody"></tbody>
            </table>
          </div>
        </div>
      `;

      on("app:state-synced", () => {
        const sel = $("extract-ws-select");
        if (!sel) return;
        const cur = sel.value || appState.workspace;
        sel.innerHTML = "";
        appState.workspaces.forEach((w) => sel.add(new Option(w, w, false, w === cur)));
      });

      on("extract:apply-template", ({ fields, instructions, name }) => {
        if (Array.isArray(fields) && fields.length) {
          $("extract-fields").value = fields.join(", ");
        }
        if (typeof instructions === "string") {
          $("extract-instructions").value = instructions;
        }
        $("extract-status").textContent = `Loaded '${name || "template"}' extraction schema.`;
        showToast(`Applied ${name || "template"} fields to Batch Extract`, "ok");
      });

      $("btn-run-extract").addEventListener("click", async () => {
        const fields = $("extract-fields")
          .value.split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        if (!fields.length) {
          showToast("Enter at least one field name", "err");
          return;
        }
        $("btn-run-extract").disabled = true;
        $("extract-status").textContent = "Extracting fields across documents...";
        try {
          const data = await apiJson("/api/extract", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              workspace: $("extract-ws-select").value || appState.workspace,
              fields,
              instructions: $("extract-instructions").value.trim(),
            }),
          });
          _lastCsv = data.csv_text || "";
          $("btn-download-csv").classList.toggle("hidden", !_lastCsv);

          const cols = ["filename", ...data.fields, "evidence_pages"];
          $("extract-thead").innerHTML = `<tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>`;
          $("extract-tbody").innerHTML = (data.rows || [])
            .map((r) => `<tr>${cols.map((c) => `<td>${esc(r[c] ?? "")}</td>`).join("")}</tr>`)
            .join("");
          $("extract-status").textContent = `Extracted ${data.extracted_docs} document(s).`;
          showToast(`Extracted ${data.extracted_docs} rows`, "ok");
        } catch (err) {
          $("extract-status").textContent = `Error: ${err.message}`;
          showToast(err.message, "err");
        } finally {
          $("btn-run-extract").disabled = false;
        }
      });

      $("btn-download-csv").addEventListener("click", () => {
        if (!_lastCsv) return;
        const blob = new Blob([_lastCsv], { type: "text/csv;charset=utf-8;" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "extracted_specs.csv";
        a.click();
        URL.revokeObjectURL(url);
      });
    },
  });
}
