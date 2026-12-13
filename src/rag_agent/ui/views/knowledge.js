import { $, apiJson, esc, showToast } from "../core/api.js";
import { icon } from "../core/icons.js";
import { appState, emit, on, registerView } from "../core/registry.js";

let _allDocs = [];

function renderDocsTable(filterText = "") {
  const tbody = $("kb-docs-body");
  if (!tbody) return;
  const ws = $("kb-ws-select").value || appState.workspace;
  const q = filterText.trim().toLowerCase();
  const rows = q
    ? _allDocs.filter((d) => d.filename.toLowerCase().includes(q))
    : _allDocs;

  tbody.innerHTML = "";
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">No documents matching filter in '${esc(ws)}'.</td></tr>`;
    return;
  }
  rows.forEach((d) => {
    const ext = (d.filename.split(".").pop() || "file").toUpperCase();
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${esc(d.filename)}</td>
      <td>${esc(d.page_count)}</td>
      <td class="dev-only">${esc(d.chunk_count)}</td>
      <td class="muted small">${esc((d.indexed_at || "").slice(0, 19))}</td>
      <td><button class="btn btn-danger btn-sm" data-del-doc="${esc(d.doc_id)}">Delete</button></td>
    `;
    tbody.appendChild(tr);
  });
}

async function loadKnowledgeBase() {
  const ws = $("kb-ws-select")?.value || appState.workspace;
  try {
    const [docsData, watchData] = await Promise.all([
      apiJson(`/api/workspaces/${encodeURIComponent(ws)}/documents`),
      apiJson("/api/watcher/status"),
    ]);
    _allDocs = docsData.documents || [];
    $("kb-ws-meta").textContent =
      `Embed: ${docsData.embed_model || "(not indexed yet)"} · Dim: ${docsData.embed_dim || "-"} · Total chunks: ${docsData.total_chunks}`;
    renderDocsTable($("kb-doc-filter")?.value || "");

    $("watcher-badge").textContent = watchData.active ? "Active" : "Idle";
    $("watcher-badge").className = `badge ${watchData.active ? "badge-ok" : ""}`;
    const folders = (watchData.watched_folders && watchData.watched_folders[ws]) || [];
    const wList = $("watch-list");
    wList.innerHTML = "";
    folders.forEach((f) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>${esc(f)}</span><button class="btn btn-danger btn-sm" data-unwatch="${esc(f)}">Remove</button>`;
      wList.appendChild(li);
    });
  } catch (err) {
    $("kb-ws-meta").textContent = `Error: ${err.message}`;
  }
}

async function uploadFiles(fileList) {
  if (!fileList || !fileList.length) return;
  const ws = $("kb-ws-select").value || appState.workspace;
  const formData = new FormData();
  [...fileList].forEach((f) => formData.append("files", f));

  const params = new URLSearchParams();
  if ($("ingest-ocr").checked) params.set("ocr", "true");
  if ($("ingest-vision").checked) params.set("vision", "true");
  if ($("ingest-contextual").checked) params.set("contextual", "true");

  $("upload-status").textContent = `Uploading & indexing ${fileList.length} file(s)...`;
  try {
    const res = await apiJson(
      `/api/workspaces/${encodeURIComponent(ws)}/upload?${params.toString()}`,
      { method: "POST", body: formData }
    );
    $("upload-status").textContent =
      `Indexed=${res.sync.indexed}, Skipped=${res.sync.skipped}, Total chunks=${res.sync.total_chunks}`;
    showToast(`Uploaded ${res.uploaded_files.length} file(s)`, "ok");
    emit("app:refresh");
    await loadKnowledgeBase();
  } catch (err) {
    $("upload-status").textContent = `Upload failed: ${err.message}`;
    showToast(`Upload failed: ${err.message}`, "err");
  }
}

async function runDebugSearch() {
  const q = $("debug-search-input").value.trim();
  if (!q) return;
  const ws = $("kb-ws-select").value || appState.workspace;
  $("debug-search-timing").textContent = "Searching...";
  try {
    const data = await apiJson("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, workspace: ws, top_k: 5 }),
    });
    $("debug-search-timing").textContent =
      `Stage 1 Hybrid: ${data.hybrid_ms} ms | Stage 2 ONNX Rerank: ${data.rerank_ms} ms`;
    const box = $("debug-search-results");
    box.innerHTML = "";
    data.reranked.forEach((item, i) => {
      const div = document.createElement("div");
      div.className = "source-card mt-sm";
      div.innerHTML = `
        <div class="source-card-header">
          <span class="source-card-title">#${i + 1} ${esc(item.filename)} · p.${esc(item.page)}</span>
          <span class="badge">${Number(item.rerank_score || 0).toFixed(3)}</span>
        </div>
        <div class="source-card-sub">${esc(item.section)}</div>
        <div class="source-card-text">${esc(item.preview)}</div>
      `;
      box.appendChild(div);
    });
  } catch (err) {
    $("debug-search-timing").textContent = `Error: ${err.message}`;
  }
}

export function registerKnowledgeView() {
  registerView({
    id: "kb",
    label: "Knowledge Base",
    generalLabel: "My Files",
    icon: "📚",
    iconHtml: icon("kb"),
    order: 20,
    onActivate: () => loadKnowledgeBase(),
    render: (panel) => {
      panel.innerHTML = `
        <header class="topbar">
          <h2><span class="general-only">My Files</span><span class="dev-only">Knowledge Base &amp; Retrieval Debugger</span></h2>
          <div class="topbar-group">
            <button class="btn btn-ghost" id="btn-kb-reindex" title="Re-compute embeddings for all existing files using your current embedding model">${icon("refresh")} Re-index Files</button>
            <button class="btn btn-primary dev-only" id="btn-sync-now">Sync Watched Folders</button>
          </div>
        </header>

        <div class="grid-2">
          <div class="card">
            <h3><span class="general-only">Projects</span><span class="dev-only">Workspaces</span></h3>
            <div class="row-gap">
              <select id="kb-ws-select"></select>
              <button class="btn btn-ghost" id="btn-ws-activate">Set Active</button>
              <button class="btn btn-danger" id="btn-ws-delete">Delete</button>
            </div>
            <div class="row-gap mt-sm">
              <input type="text" id="kb-ws-new" placeholder="New project name (e.g. taxes)">
              <button class="btn btn-primary" id="btn-ws-create">Create</button>
            </div>
            <div class="muted small mt-sm dev-only" id="kb-ws-meta">-</div>
          </div>

          <div class="card">
            <h3><span class="general-only">Add Files</span><span class="dev-only">Upload Documents</span></h3>
            <div class="dropzone" id="dropzone">
              <div class="muted">${icon("upload")}</div>
              <p style="margin:6px 0 4px;">Drop files or click to browse</p>
              <div class="format-pills">
                <span class="ext-badge">PDF</span>
                <span class="ext-badge">DOCX</span>
                <span class="ext-badge">PPTX</span>
                <span class="ext-badge">XLSX</span>
                <span class="ext-badge">XLSM</span>
                <span class="ext-badge">CSV</span>
                <span class="ext-badge">MD</span>
                <span class="ext-badge">TXT</span>
              </div>
              <button type="button" class="btn btn-primary btn-sm" id="btn-browse-files">Browse Files</button>
              <input type="file" id="file-input" multiple accept=".pdf,.md,.txt,.docx,.pptx,.xlsx,.xlsm,.csv,.tsv,.geojson,.json,.xml,.cdl,.r" hidden>
            </div>
            <div class="row-gap mt-sm wrap">
              <label class="check-label"><input type="checkbox" id="ingest-ocr"> <span class="general-only">Read scanned PDFs &amp; images</span><span class="dev-only">OCR (Scanned PDFs)</span></label>
              <label class="check-label dev-only"><input type="checkbox" id="ingest-vision"> Vision Diagrams</label>
              <label class="check-label dev-only"><input type="checkbox" id="ingest-contextual"> Contextual Summaries</label>
            </div>
            <div class="muted small mt-sm" id="upload-status"></div>
          </div>
        </div>

        <div class="card">
          <div class="row-between mb-sm">
            <h3><span class="general-only">Your Files</span><span class="dev-only">Indexed Documents</span></h3>
            <input type="text" id="kb-doc-filter" placeholder="Filter files..." style="max-width: 240px;">
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Pages/Sheets</th>
                  <th class="dev-only">Chunks</th>
                  <th>Added</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody id="kb-docs-body"></tbody>
            </table>
          </div>
        </div>

        <div class="grid-2 dev-only">
          <div class="card">
            <div class="row-between">
              <h3>Watched Folders (Watchdog)</h3>
              <span class="badge" id="watcher-badge">Idle</span>
            </div>
            <div class="row-gap mt-sm">
              <input type="text" id="watch-folder-input" placeholder="C:\\path\\to\\documents">
              <button class="btn btn-primary" id="btn-add-watch">Watch</button>
            </div>
            <ul class="watch-list" id="watch-list"></ul>
          </div>

          <div class="card dev-only">
            <h3>Retrieval Debugger (Stage 1 vs Stage 2)</h3>
            <div class="row-gap">
              <input type="text" id="debug-search-input" placeholder="Test a search query...">
              <button class="btn btn-primary" id="btn-debug-search">Search</button>
            </div>
            <div class="muted small mt-sm" id="debug-search-timing"></div>
            <div id="debug-search-results" class="mt-sm"></div>
          </div>
        </div>
      `;

      $("kb-ws-select").addEventListener("change", () => loadKnowledgeBase());
      $("kb-doc-filter").addEventListener("input", (e) => renderDocsTable(e.target.value));

      $("btn-ws-create").addEventListener("click", async () => {
        const name = $("kb-ws-new").value.trim();
        if (!name) return;
        try {
          await apiJson("/api/workspaces", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name }),
          });
          $("kb-ws-new").value = "";
          showToast(`Created workspace '${name.toLowerCase()}'`, "ok");
          emit("app:refresh");
          await loadKnowledgeBase();
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      $("btn-ws-activate").addEventListener("click", async () => {
        const name = $("kb-ws-select").value;
        try {
          await apiJson(`/api/workspaces/${encodeURIComponent(name)}/activate`, { method: "POST" });
          showToast(`Active workspace: ${name}`, "ok");
          emit("app:refresh");
          await loadKnowledgeBase();
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      $("btn-ws-delete").addEventListener("click", async () => {
        const sel = $("kb-ws-select");
        const name = sel.value;
        if (!confirm(`Delete workspace '${name}' and all its chunks?`)) return;
        try {
          await apiJson(`/api/workspaces/${encodeURIComponent(name)}`, { method: "DELETE" });
          Array.from(sel.options).forEach((opt) => {
            if (opt.value === name) opt.remove();
          });
          if (!sel.options.length) {
            sel.add(new Option("default", "default", true, true));
          }
          const nextWs =
            appState.workspace !== name &&
            Array.from(sel.options).some((opt) => opt.value === appState.workspace)
              ? appState.workspace
              : sel.options[0].value;
          sel.value = nextWs;
          if (appState.workspace === name) {
            appState.workspace = nextWs;
            const sideWs = $("sidebar-ws");
            if (sideWs) sideWs.textContent = nextWs;
          }
          showToast(`Deleted workspace '${name}'`, "ok");
          emit("app:refresh");
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      const dz = $("dropzone");
      $("btn-browse-files").addEventListener("click", () => $("file-input").click());
      $("file-input").addEventListener("change", (e) => {
        uploadFiles(e.target.files);
        e.target.value = "";
      });
      dz.addEventListener("dragover", (e) => {
        e.preventDefault();
        dz.classList.add("dragover");
      });
      dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
      dz.addEventListener("drop", (e) => {
        e.preventDefault();
        dz.classList.remove("dragover");
        uploadFiles(e.dataTransfer.files);
      });

      $("kb-docs-body").addEventListener("click", async (e) => {
        const btn = e.target.closest("[data-del-doc]");
        if (!btn) return;
        const ws = $("kb-ws-select").value;
        try {
          await apiJson(
            `/api/workspaces/${encodeURIComponent(ws)}/documents/${encodeURIComponent(btn.dataset.delDoc)}`,
            { method: "DELETE" }
          );
          showToast("Document removed from index", "ok");
          emit("app:refresh");
          await loadKnowledgeBase();
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      $("btn-add-watch").addEventListener("click", async () => {
        const ws = $("kb-ws-select").value;
        const folder = $("watch-folder-input").value.trim();
        if (!folder) return;
        try {
          await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/watch`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ folder }),
          });
          $("watch-folder-input").value = "";
          showToast("Watched folder added", "ok");
          await loadKnowledgeBase();
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      $("watch-list").addEventListener("click", async (e) => {
        const btn = e.target.closest("[data-unwatch]");
        if (!btn) return;
        const ws = $("kb-ws-select").value;
        try {
          await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/watch`, {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ folder: btn.dataset.unwatch }),
          });
          showToast("Removed watched folder", "ok");
          await loadKnowledgeBase();
        } catch (err) {
          showToast(err.message, "err");
        }
      });

      $("btn-kb-reindex").addEventListener("click", async () => {
        const ws = $("kb-ws-select").value || appState.workspace;
        const btn = $("btn-kb-reindex");
        const prev = btn.innerHTML;
        btn.disabled = true;
        btn.textContent = "Re-indexing...";
        $("upload-status").textContent = `Re-indexing '${ws}' with current embedding model...`;
        try {
          const res = await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/reindex`, {
            method: "POST",
          });
          $("upload-status").textContent = `Re-indexed ${res.documents || 0} file(s), ${res.chunks || 0} chunks (${res.embed_model || ""}, dim=${res.embed_dim || 0})`;
          showToast(`Re-indexed '${ws}' (${res.chunks || 0} chunks)`, "ok");
          emit("app:refresh");
          await loadKnowledgeBase();
        } catch (err) {
          $("upload-status").textContent = `Re-index error: ${err.message}`;
          showToast(err.message || "Re-index failed", "err", 5000);
        } finally {
          btn.disabled = false;
          btn.innerHTML = prev;
        }
      });

      $("btn-sync-now").addEventListener("click", async () => {
        const ws = $("kb-ws-select").value;
        $("upload-status").textContent = "Syncing watched folders...";
        try {
          const res = await apiJson(`/api/workspaces/${encodeURIComponent(ws)}/sync`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              ocr: $("ingest-ocr").checked,
              vision: $("ingest-vision").checked,
              contextual: $("ingest-contextual").checked,
            }),
          });
          $("upload-status").textContent = `Synced: indexed=${res.sync.indexed}, deleted=${res.sync.deleted}, chunks=${res.sync.total_chunks}`;
          showToast("Workspace synced", "ok");
          emit("app:refresh");
          await loadKnowledgeBase();
        } catch (err) {
          $("upload-status").textContent = `Sync error: ${err.message}`;
          showToast(err.message, "err");
        }
      });

      $("btn-debug-search").addEventListener("click", runDebugSearch);
      $("debug-search-input").addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          runDebugSearch();
        }
      });

      on("app:state-synced", () => {
        const kbSel = $("kb-ws-select");
        if (kbSel) {
          const prev = kbSel.value;
          const current = appState.workspaces.includes(prev) ? prev : appState.workspace;
          kbSel.innerHTML = "";
          appState.workspaces.forEach((name) => {
            kbSel.add(new Option(name, name, false, name === current));
          });
          if (appState.activeView === "kb") {
            void loadKnowledgeBase();
          }
        }
      });
      on("kb:sync-active", () => $("btn-sync-now")?.click());
    },
  });
}
