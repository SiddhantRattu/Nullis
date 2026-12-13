import { $, apiJson, esc, extractErrorDetail, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { registerView } from "../core/registry.js";

async function loadFinetuneStats() {
  try {
    const includeTraces = Boolean($("ft-include-traces")?.checked);
    const data = await apiJson(
      `/api/finetune/stats?include_high_conf_traces=${includeTraces ? "true" : "false"}`
    );
    $("ft-stats").innerHTML = `
      <div class="hw-stat"><div class="label">SFT Examples</div><div class="val">${data.sft_count}</div></div>
      <div class="hw-stat"><div class="label">DPO Preference Pairs</div><div class="val">${data.dpo_count}</div></div>
      <div class="hw-stat"><div class="label">GRPO Verifiable Prompts</div><div class="val">${data.grpo_count}</div></div>
    `;
    const tbody = $("ft-feedback-body");
    tbody.innerHTML = "";
    const items = data.feedback_items || [];
    if (!items.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="muted">Use 👍 / 👎 on answers in Chat to collect training pairs.</td></tr>`;
    } else {
      items.forEach((it) => {
        const ratingBadge =
          it.rating === 1
            ? `<span class="badge badge-ok">👍 Good</span>`
            : `<span class="badge badge-err">👎 Disliked</span>`;
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${esc(it.workspace)}</td>
          <td>${esc(it.question)}</td>
          <td>${ratingBadge}</td>
          <td>${it.has_correction ? "Yes" : "No"}</td>
        `;
        tbody.appendChild(tr);
      });
    }
  } catch (err) {
    $("ft-status").textContent = `Load error: ${err.message}`;
  }
}

export function registerFinetuneView() {
  registerView({
    id: "finetune",
    label: "Self-Improve (HF)",
    icon: "🧬",
    iconHtml: icon("finetune"),
    order: 35,
    devOnly: true,
    onActivate: () => loadFinetuneStats(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2>Feedback-to-Fine-Tuning (Unsloth + Hugging Face)</h2>
          <button type="button" class="btn btn-primary" id="btn-export-ft">Download Unsloth Colab Bundle (.zip)</button>
        </header>

        <div class="card">
          <h3>Dataset Readiness</h3>
          <div id="ft-stats" class="hw-grid">Loading...</div>
          <div class="form-grid mt-sm">
            <label>Unsloth 4-bit Base Model
              <select id="ft-base-model">
                <option value="unsloth/Qwen3-4B-unsloth-bnb-4bit">unsloth/Qwen3-4B-unsloth-bnb-4bit</option>
                <option value="unsloth/Qwen2.5-7B-Instruct-bnb-4bit">unsloth/Qwen2.5-7B-Instruct-bnb-4bit</option>
                <option value="unsloth/Phi-4-mini-instruct-bnb-4bit">unsloth/Phi-4-mini-instruct-bnb-4bit</option>
              </select>
            </label>
            <label>Training Mode
              <select id="ft-mode">
                <option value="all">All (SFT + DPO + GRPO)</option>
                <option value="sft">SFT Only</option>
                <option value="dpo">DPO Only</option>
                <option value="grpo">GRPO (Citation Reward)</option>
              </select>
            </label>
            <label class="check-label">
              <input type="checkbox" id="ft-include-traces" checked>
              Include High-Confidence Traces (rerank ≥ 0.85)
            </label>
          </div>
          <div class="muted small mt-sm" id="ft-status">Exports SFT/DPO/GRPO JSONL datasets + a ready-to-run Colab/Kaggle <code>unsloth_finetune.ipynb</code> + Ollama <code>Modelfile.template</code>.</div>
        </div>

        <div class="card">
          <h3>Recent Feedback &amp; Corrections</h3>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Workspace</th>
                  <th>Question</th>
                  <th>Rating</th>
                  <th>Corrected</th>
                </tr>
              </thead>
              <tbody id="ft-feedback-body"></tbody>
            </table>
          </div>
        </div>
      `;

      $("ft-include-traces").addEventListener("change", loadFinetuneStats);

      $("btn-export-ft").addEventListener("click", async () => {
        $("btn-export-ft").disabled = true;
        try {
          const resp = await fetch("/api/finetune/export", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              mode: $("ft-mode").value,
              base_model: $("ft-base-model").value,
              include_high_conf_traces: $("ft-include-traces").checked,
            }),
          });
          if (!resp.ok) {
            const rawErr = await resp.text().catch(() => "");
            let parsedErr = {};
            try {
              parsedErr = rawErr ? JSON.parse(rawErr) : {};
            } catch {
              parsedErr = { detail: rawErr };
            }
            throw new Error(extractErrorDetail(parsedErr, `HTTP ${resp.status}`));
          }
          const blob = await resp.blob();
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "nullis_unsloth_bundle.zip";
          a.click();
          URL.revokeObjectURL(url);
          showToast("Downloaded Unsloth Colab bundle (.zip)", "ok");
        } catch (err) {
          showToast(err.message, "err");
        } finally {
          $("btn-export-ft").disabled = false;
        }
      });
    },
  });
}
