// ==========================================================================
// Document Ingestion Pipeline — frontend logic
// ==========================================================================
const API_BASE = ""; // same-origin (FastAPI serves this frontend)

const state = {
  selectedFiles: [],
  results: [],       // processed document results from /api/upload
  filePreviews: {},  // document_id -> { url, type, name }
  activeDocId: null,
  activeStrategy: "fixed_size",
  activeTab: "preview",
  previewZoom: 100,
};

// ---- Navigation -----------------------------------------------------------
document.querySelectorAll(".nav-link").forEach(link => {
  link.addEventListener("click", (e) => {
    e.preventDefault();
    showView(link.dataset.view);
  });
});

function showView(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
  document.getElementById(`view-${name}`).classList.add("active");
  document.querySelector(`.nav-link[data-view="${name}"]`).classList.add("active");
  if (name === "benchmark") loadBenchmarkReport();
  if (name === "results") refreshRegistryHint();
}

// ---- API health check -------------------------------------------------------
async function checkHealth() {
  const pill = document.getElementById("apiStatus");
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (!res.ok) throw new Error("bad status");
    pill.classList.add("online");
    pill.classList.remove("offline");
    pill.lastChild.textContent = "API online";
  } catch (err) {
    pill.classList.add("offline");
    pill.classList.remove("online");
    pill.lastChild.textContent = "API offline";
  }
}
checkHealth();
setInterval(checkHealth, 15000);

// ---- Dropzone / file selection --------------------------------------------
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const fileCountBadge = document.getElementById("fileCountBadge");
const queueEl = document.getElementById("queue");

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});

["dragenter", "dragover"].forEach(evt => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); e.stopPropagation();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach(evt => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault(); e.stopPropagation();
    if (evt === "dragleave" && e.target !== dropzone) return;
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  const files = Array.from(e.dataTransfer.files || []);
  addFiles(files);
});
fileInput.addEventListener("change", () => {
  addFiles(Array.from(fileInput.files || []));
  fileInput.value = "";
});

function addFiles(files) {
  if (!files.length) return;
  state.selectedFiles.push(...files);
  renderQueuePending();
  updateUploadButton();
}

function updateUploadButton() {
  const n = state.selectedFiles.length;
  uploadBtn.disabled = n === 0;
  fileCountBadge.textContent = n ? `(${n})` : "";
}

function fileExt(name) {
  const parts = name.split(".");
  return parts.length > 1 ? parts.pop().toUpperCase() : "?";
}

function fmtBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function renderQueuePending() {
  queueEl.innerHTML = "";
  state.selectedFiles.forEach((file, idx) => {
    const item = document.createElement("div");
    item.className = "queue-item";
    item.id = `queue-item-${idx}`;
    item.innerHTML = `
      <div class="queue-icon">${fileExt(file.name)}</div>
      <div class="queue-info">
        <div class="queue-name">${escapeHtml(file.name)}</div>
        <div class="queue-sub">${fmtBytes(file.size)}</div>
      </div>
      <div class="queue-state pending">queued</div>
    `;
    queueEl.appendChild(item);
  });
}

function setQueueState(idx, stateName, label, subLabel) {
  const item = document.getElementById(`queue-item-${idx}`);
  if (!item) return;
  const stateEl = item.querySelector(".queue-state");
  stateEl.className = `queue-state ${stateName}`;
  stateEl.textContent = label;
  if (subLabel) item.querySelector(".queue-sub").textContent = subLabel;
}

// ---- Upload & process -------------------------------------------------------
uploadBtn.addEventListener("click", uploadAll);

async function uploadAll() {
  if (!state.selectedFiles.length) return;

  const strategies = Array.from(document.querySelectorAll(".chip input:checked")).map(i => i.value);
  if (strategies.length === 0) {
    showToast("Select at least one chunking strategy", "error");
    return;
  }

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Processing…";
  dropzone.classList.add("scanning");

  const filesSnapshot = [...state.selectedFiles];

  for (let idx = 0; idx < filesSnapshot.length; idx++) {
    setQueueState(idx, "processing", "processing…");
  }

  try {
    const formData = new FormData();
    filesSnapshot.forEach(f => formData.append("files", f));

    const url = `${API_BASE}/api/upload?strategies=${encodeURIComponent(strategies.join(","))}`;
    const res = await fetch(url, { method: "POST", body: formData });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Upload failed (${res.status}): ${errText}`);
    }

    const data = await res.json();

    // Map results back to queue rows (by filename order-of-appearance)
    const resultByName = {};
    data.results.forEach(r => { resultByName[r.filename] = r; });
    const errorByName = {};
    data.errors.forEach(e => { errorByName[e.filename] = e; });

    filesSnapshot.forEach((f, idx) => {
      if (resultByName[f.name]) {
        const r = resultByName[f.name];
        state.filePreviews[r.document_id] = {
          url: URL.createObjectURL(f),
          type: f.type,
          name: f.name,
        };
        state.results.push(r);
        if (r.duplicate_check.is_duplicate) {
          setQueueState(idx, "duplicate", "duplicate", `Matches "${r.duplicate_check.matched_document_name}" (${r.duplicate_check.duplicate_type}, ${(r.duplicate_check.similarity_score*100).toFixed(0)}%)`);
        } else {
          const totalChunks = Object.values(r.chunks).reduce((s, arr) => s + arr.length, 0);
          setQueueState(idx, "done", "done", `${r.metadata.word_count} words · ${totalChunks} chunks · ${r.timings_seconds.total}s`);
        }
      } else if (errorByName[f.name]) {
        setQueueState(idx, "error", "error", errorByName[f.name].error);
      }
    });

    renderDocList();
    showToast(`Processed ${data.processed_count} document(s)${data.error_count ? `, ${data.error_count} failed` : ""}`, data.error_count ? "error" : "success");

    if (data.processed_count > 0) {
      setTimeout(() => showView("results"), 600);
      if (!state.activeDocId && data.results.length) {
        selectDocument(data.results[0].document_id);
      }
    }

  } catch (err) {
    filesSnapshot.forEach((f, idx) => setQueueState(idx, "error", "error", err.message));
    showToast(err.message, "error");
  } finally {
    state.selectedFiles = [];
    updateUploadButton();
    uploadBtn.textContent = "Upload & Process";
    dropzone.classList.remove("scanning");
  }
}

// ---- Results view -----------------------------------------------------------
const docListItems = document.getElementById("docListItems");
const docDetail = document.getElementById("docDetail");

async function refreshRegistryHint() {
  const hint = document.getElementById("registryHint");
  if (!hint) return;
  try {
    const res = await fetch(`${API_BASE}/api/documents`);
    if (!res.ok) throw new Error("bad status");
    const data = await res.json();
    const n = (data.documents || []).length;
    hint.textContent = n
      ? `${n} document(s) in the duplicate registry (includes past uploads, not just this session).`
      : "Duplicate registry is empty — uploads will show as unique.";
  } catch {
    hint.textContent = "Duplicate check uses a saved registry of past uploads.";
  }
}

document.getElementById("clearRegistryBtn")?.addEventListener("click", async () => {
  if (!confirm("Clear the duplicate registry? All future uploads will be treated as new until matched again.")) return;
  try {
    const res = await fetch(`${API_BASE}/api/documents`, { method: "DELETE" });
    if (!res.ok) throw new Error("Failed to clear registry");
    showToast("Duplicate registry cleared", "success");
    refreshRegistryHint();
  } catch (err) {
    showToast(err.message, "error");
  }
});

refreshRegistryHint();

function renderDocList() {
  const countEl = document.getElementById("docCount");
  if (countEl) countEl.textContent = state.results.length;

  if (!state.results.length) {
    docListItems.innerHTML = `<p class="empty-hint">Nothing processed yet. Upload documents to see results here.</p>`;
    return;
  }
  docListItems.innerHTML = "";
  state.results.forEach(r => {
    const btn = document.createElement("button");
    btn.className = "doc-list-item" + (r.document_id === state.activeDocId ? " active" : "");
    const dup = r.duplicate_check.is_duplicate;
    btn.innerHTML = `
      <span class="doc-list-item-icon">${r.metadata.file_type.toUpperCase()}</span>
      <span class="doc-list-item-body">
        <span class="doc-list-item-name">${escapeHtml(r.filename)}</span>
        <span class="doc-list-item-meta">${r.metadata.word_count} words${dup ? " · duplicate" : ""}</span>
      </span>
    `;
    btn.addEventListener("click", () => selectDocument(r.document_id));
    docListItems.appendChild(btn);
  });
}

function selectDocument(docId) {
  state.activeDocId = docId;
  state.activeStrategy = null;
  state.activeTab = state.activeTab || "preview";
  state.previewZoom = 100;
  renderDocList();
  renderDocDetail();
}

function pdfPreviewSrc(url) {
  const base = url.split("#")[0];
  return `${base}#toolbar=0&navpanes=0&scrollbar=1&view=FitH`;
}

function renderDocPreviewContent(r) {
  const preview = state.filePreviews[r.document_id];
  if (!preview) {
    return `<div class="preview-empty">Preview unavailable for this session.</div>`;
  }

  const ext = (r.metadata.file_type || "").toLowerCase();

  if (ext === "pdf") {
    return `<iframe class="preview-iframe preview-iframe-pdf" id="previewFrame" src="${pdfPreviewSrc(preview.url)}" title="${escapeHtml(r.filename)}"></iframe>`;
  }
  if (["png", "jpg", "jpeg", "tiff", "bmp"].includes(ext)) {
    return `<img class="preview-img" id="previewImg" src="${preview.url}" alt="${escapeHtml(r.filename)}" data-preview-img>`;
  }
  if (["html", "htm"].includes(ext)) {
    return `<iframe class="preview-iframe preview-iframe-html" id="previewFrame" src="${preview.url}" title="${escapeHtml(r.filename)}"></iframe>`;
  }
  if (ext === "docx") {
    return `
      <div class="preview-scaler-wrap" id="previewScalerWrap">
        <div class="preview-docx" id="previewDocx">
          <div class="preview-loading">Loading DOCX preview…</div>
        </div>
      </div>`;
  }
  return `
    <div class="preview-placeholder">
      <div class="preview-placeholder-icon">${ext.toUpperCase()}</div>
      <p class="preview-placeholder-name">${escapeHtml(r.filename)}</p>
      <p class="preview-placeholder-sub">Inline preview is not available for ${ext.toUpperCase()} files. Use the other tabs to inspect extracted content.</p>
    </div>
  `;
}

function applyPreviewZoom(r) {
  const label = document.getElementById("previewZoomLabel");
  if (label) label.textContent = `${state.previewZoom}%`;

  const ext = (r.metadata.file_type || "").toLowerCase();
  const zoom = state.previewZoom / 100;
  const iframe = document.getElementById("previewFrame");
  const img = document.getElementById("previewImg");

  if (ext === "pdf" && iframe) {
    const pages = Math.max(1, r.metadata.num_pages || 1);
    const baseW = 820;
    const baseH = 1400 * pages;
    iframe.style.width = `${Math.round(baseW * zoom)}px`;
    iframe.style.height = `${Math.round(baseH * zoom)}px`;
    return;
  }

  if (["html", "htm"].includes(ext) && iframe) {
    const baseW = 900;
    const baseH = 900;
    iframe.style.width = `${Math.round(baseW * zoom)}px`;
    iframe.style.height = `${Math.round(baseH * zoom)}px`;
    return;
  }

  if (img && img.dataset.baseWidth) {
    const baseW = Number(img.dataset.baseWidth);
    const baseH = Number(img.dataset.baseHeight);
    img.style.width = `${Math.round(baseW * zoom)}px`;
    img.style.height = `${Math.round(baseH * zoom)}px`;
    return;
  }

  const docx = document.getElementById("previewDocx");
  const wrap = document.getElementById("previewScalerWrap");
  if (ext === "docx" && docx && wrap) {
    const baseW = 820;
    docx.style.width = `${baseW}px`;
    docx.style.transform = `scale(${zoom})`;
    docx.style.transformOrigin = "top left";
    wrap.style.width = `${Math.round(baseW * zoom)}px`;
    wrap.style.height = `${Math.round(docx.offsetHeight * zoom)}px`;
  }
}

async function loadDocxPreview(r) {
  const container = document.getElementById("previewDocx");
  if (!container) return;

  const preview = state.filePreviews[r.document_id];
  if (!preview) {
    container.innerHTML = `<div class="preview-empty">Preview unavailable for this session.</div>`;
    return;
  }
  if (typeof mammoth === "undefined") {
    container.innerHTML = `<div class="preview-empty">DOCX preview library failed to load. Check your internet connection and refresh.</div>`;
    return;
  }

  try {
    const response = await fetch(preview.url);
    const buffer = await response.arrayBuffer();
    const result = await mammoth.convertToHtml({ arrayBuffer: buffer });
    container.innerHTML = result.value
      ? `<div class="preview-docx-page">${result.value}</div>`
      : `<div class="preview-empty">Document appears empty.</div>`;
    applyPreviewZoom(r);
  } catch (err) {
    container.innerHTML = `<div class="preview-empty">Could not render DOCX preview: ${escapeHtml(err.message)}</div>`;
  }
}

function initPreviewControls(r) {
  const viewport = document.getElementById("previewViewport");
  if (!viewport) return;

  const ext = (r.metadata.file_type || "").toLowerCase();
  const img = document.getElementById("previewImg");

  if (ext === "docx") {
    loadDocxPreview(r);
  } else if (img) {
    const setImageBaseSize = () => {
      img.dataset.baseWidth = img.naturalWidth || 820;
      img.dataset.baseHeight = img.naturalHeight || 1160;
      applyPreviewZoom(r);
    };
    if (img.complete) setImageBaseSize();
    else img.addEventListener("load", setImageBaseSize, { once: true });
  } else {
    applyPreviewZoom(r);
  }

  document.querySelectorAll(".preview-tool-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const action = btn.dataset.zoom;
      if (action === "in") state.previewZoom = Math.min(300, state.previewZoom + 15);
      else if (action === "out") state.previewZoom = Math.max(25, state.previewZoom - 15);
      else if (action === "reset") state.previewZoom = 100;
      else if (action === "fit") {
        const baseWidth = ext === "pdf" || ext === "docx" ? 820 : (img?.dataset.baseWidth ? Number(img.dataset.baseWidth) : 900);
        const available = viewport.clientWidth - 48;
        state.previewZoom = Math.max(25, Math.min(300, Math.round((available / baseWidth) * 100)));
      }
      applyPreviewZoom(r);
    });
  });

  viewport.addEventListener("wheel", (e) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    state.previewZoom = Math.max(25, Math.min(300, state.previewZoom + (e.deltaY < 0 ? 10 : -10)));
    applyPreviewZoom(r);
  }, { passive: false });
}

function renderPreviewPanel(r) {
  const hasZoomablePreview = state.filePreviews[r.document_id] &&
    ["pdf", "docx", "png", "jpg", "jpeg", "tiff", "bmp", "html", "htm"].includes((r.metadata.file_type || "").toLowerCase());

  return `
    ${hasZoomablePreview ? `
      <div class="preview-toolbar">
        <button type="button" class="preview-tool-btn" data-zoom="out" title="Zoom out">−</button>
        <span class="preview-zoom-label" id="previewZoomLabel">${state.previewZoom}%</span>
        <button type="button" class="preview-tool-btn" data-zoom="in" title="Zoom in">+</button>
        <button type="button" class="preview-tool-btn" data-zoom="reset">Reset</button>
        <button type="button" class="preview-tool-btn" data-zoom="fit">Fit width</button>
        <span class="preview-toolbar-hint">Scroll to pan · Ctrl + scroll to zoom</span>
      </div>
    ` : ""}
    <div class="preview-viewport" id="previewViewport">
      ${renderDocPreviewContent(r)}
    </div>
  `;
}

function renderMetadataPanel(m, r, dup) {
  const rows = [
    ["Document ID", m.document_id],
    ["File type", m.file_type],
    ["Language", `${m.language_name} (${(m.language_confidence * 100).toFixed(0)}%)`],
    ["Extraction engine", m.extraction_engine || "n/a"],
    ["Pages", m.num_pages ?? "—"],
    ["Words", m.word_count],
    ["Characters", m.char_count],
    ["Sentences", m.sentence_count],
    ["File size", `${m.file_size_kb} KB`],
    ["Scanned / OCR", m.is_scanned_document ? `Yes · confidence ${m.ocr_confidence ?? "n/a"}` : "No"],
    ["Duplicate", dup.is_duplicate
      ? `${dup.duplicate_type} — matches "${dup.matched_document_name}" (${(dup.similarity_score * 100).toFixed(0)}%)`
      : "Unique"],
    ["Content hash", m.content_hash],
    ["File hash", m.file_hash],
    ["Processing time", `${r.timings_seconds.total}s`],
  ];

  return `
    <div class="metadata-grid">
      ${rows.map(([label, value]) => `
        <div class="metadata-row">
          <span class="metadata-key">${escapeHtml(label)}</span>
          <span class="metadata-val">${escapeHtml(String(value ?? "—"))}</span>
        </div>
      `).join("")}
    </div>
  `;
}

function renderDocDetail() {
  const r = state.results.find(x => x.document_id === state.activeDocId);
  if (!r) {
    docDetail.innerHTML = `<p class="empty-hint centered">Select a document from the sidebar to preview it and inspect metadata, cleaned text, and chunks.</p>`;
    return;
  }

  const m = r.metadata;
  const dup = r.duplicate_check;
  const strategies = Object.keys(r.chunks);
  if (!state.activeStrategy || !strategies.includes(state.activeStrategy)) {
    state.activeStrategy = strategies[0];
  }

  docDetail.innerHTML = `
    <div class="workspace-header">
      <div>
        <h2 class="detail-title">${escapeHtml(r.filename)}</h2>
        <div class="detail-badges">
          <span class="badge amber">${m.file_type.toUpperCase()}</span>
          <span class="badge">${m.extraction_engine || "n/a"}</span>
          ${m.is_scanned_document ? `<span class="badge">OCR · conf ${m.ocr_confidence ?? "n/a"}</span>` : ""}
          <span class="badge">${m.language_name}</span>
          ${dup.is_duplicate
            ? `<span class="badge dup" title="Matched: ${escapeHtml(dup.matched_document_name || "unknown")}">DUPLICATE · ${dup.duplicate_type}</span>`
            : `<span class="badge green">UNIQUE</span>`}
        </div>
      </div>
      <div class="metric-grid compact">
        <div class="metric-cell"><div class="metric-value">${m.word_count}</div><div class="metric-label">Words</div></div>
        <div class="metric-cell"><div class="metric-value">${m.num_pages ?? "—"}</div><div class="metric-label">Pages</div></div>
        <div class="metric-cell"><div class="metric-value">${Object.values(r.chunks).reduce((s, arr) => s + arr.length, 0)}</div><div class="metric-label">Chunks</div></div>
        <div class="metric-cell"><div class="metric-value">${r.timings_seconds.total}s</div><div class="metric-label">Time</div></div>
      </div>
    </div>

    <div class="workspace-tabs-area">
      <div class="tabs">
        <button class="tab-btn ${state.activeTab === "preview" ? "active" : ""}" data-tab="preview">Preview</button>
        <button class="tab-btn ${state.activeTab === "metadata" ? "active" : ""}" data-tab="metadata">Metadata</button>
        <button class="tab-btn ${state.activeTab === "text" ? "active" : ""}" data-tab="text">Cleaned Text</button>
        <button class="tab-btn ${state.activeTab === "chunks" ? "active" : ""}" data-tab="chunks">Chunking</button>
      </div>

      <div class="tab-panel ${state.activeTab === "preview" ? "active" : ""}" data-panel="preview">
        ${renderPreviewPanel(r)}
      </div>

      <div class="tab-panel ${state.activeTab === "metadata" ? "active" : ""}" data-panel="metadata">
        ${renderMetadataPanel(m, r, dup)}
      </div>

      <div class="tab-panel ${state.activeTab === "text" ? "active" : ""}" data-panel="text">
        <div class="text-block">${escapeHtml(r.extracted_text || "(no text extracted)")}</div>
      </div>

      <div class="tab-panel ${state.activeTab === "chunks" ? "active" : ""}" data-panel="chunks">
        <div class="chunk-strategy-tabs">
          ${strategies.map(s => `<button class="strategy-tab ${s === state.activeStrategy ? "active" : ""}" data-strategy="${s}">${strategyLabel(s)}</button>`).join("")}
        </div>
        <div id="chunkContent"></div>
      </div>
    </div>
  `;

  docDetail.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      state.activeTab = btn.dataset.tab;
      docDetail.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      docDetail.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      docDetail.querySelector(`.tab-panel[data-panel="${btn.dataset.tab}"]`).classList.add("active");
    });
  });

  docDetail.querySelectorAll(".strategy-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      state.activeStrategy = btn.dataset.strategy;
      docDetail.querySelectorAll(".strategy-tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderChunks(r);
    });
  });

  renderChunks(r);
  initPreviewControls(r);
}

function strategyLabel(s) {
  return { fixed_size: "Fixed-Size", recursive: "Recursive", semantic: "Semantic" }[s] || s;
}

function renderChunks(r) {
  const container = document.getElementById("chunkContent");
  if (!container) return;
  const chunks = r.chunks[state.activeStrategy] || [];
  const avgWords = chunks.length ? Math.round(chunks.reduce((s, c) => s + c.word_count, 0) / chunks.length) : 0;
  const time = r.timings_seconds.chunking[state.activeStrategy];

  container.innerHTML = `
    <div class="chunk-stats">${chunks.length} chunks · avg ${avgWords} words/chunk · generated in ${time}s</div>
    <div class="chunk-list">
      ${chunks.map(c => `
        <div class="chunk-card">
          <div class="chunk-card-head">
            <span class="chunk-id">${c.chunk_id}</span>
            <span class="chunk-wc">${c.word_count}w · ${c.char_count}ch</span>
          </div>
          <div class="chunk-text">${escapeHtml(truncate(c.text, 400))}</div>
        </div>
      `).join("")}
    </div>
  `;
}

// ---- Benchmark view -----------------------------------------------------------
let benchmarkLoaded = false;
async function loadBenchmarkReport() {
  const el = document.getElementById("benchmarkContent");
  try {
    const res = await fetch(`${API_BASE}/api/benchmark/report`);
    if (!res.ok) throw new Error("not_found");
    const report = await res.json();
    renderBenchmark(report);
    benchmarkLoaded = true;
  } catch (err) {
    el.innerHTML = `<p class="empty-hint">No benchmark report available yet. Run <code>backend/benchmark/benchmark_runner.py</code> to generate one, then reload this page.</p>`;
  }
}

function renderBenchmark(report) {
  const el = document.getElementById("benchmarkContent");
  const s = report.summary_by_strategy;
  const strategies = Object.keys(s);

  el.innerHTML = `
    <div class="bench-cards">
      ${strategies.map(name => `
        <div class="bench-card">
          <p class="bench-card-title">${strategyLabel(name)}</p>
          <div class="metric-grid">
            <div class="metric-cell"><div class="metric-value">${s[name].avg_processing_time_ms}ms</div><div class="metric-label">Avg time</div></div>
            <div class="metric-cell"><div class="metric-value">${s[name].avg_chunk_count}</div><div class="metric-label">Avg chunks</div></div>
            <div class="metric-cell"><div class="metric-value">${s[name].avg_chunk_size_words}</div><div class="metric-label">Avg words/chunk</div></div>
            <div class="metric-cell"><div class="metric-value">${s[name].avg_context_preservation}</div><div class="metric-label">Context score</div></div>
            <div class="metric-cell"><div class="metric-value">${s[name].avg_retrieval_quality}</div><div class="metric-label">Retrieval score</div></div>
            <div class="metric-cell"><div class="metric-value">${s[name].avg_memory_kb}KB</div><div class="metric-label">Avg memory</div></div>
          </div>
        </div>
      `).join("")}
    </div>

    <div class="bench-table-wrap">
      <table class="bench-table">
        <thead><tr>
          <th>Strategy</th><th>Documents</th><th>Avg time (ms)</th><th>Avg chunks</th>
          <th>Avg chunk size (words)</th><th>Std dev chunk size</th><th>Context preservation</th>
          <th>Retrieval quality</th><th>Memory (KB)</th>
        </tr></thead>
        <tbody>
          ${strategies.map(name => `
            <tr>
              <td class="bench-strategy-name">${strategyLabel(name)}</td>
              <td>${report.num_documents}</td>
              <td>${s[name].avg_processing_time_ms}</td>
              <td>${s[name].avg_chunk_count}</td>
              <td>${s[name].avg_chunk_size_words}</td>
              <td>${s[name].std_chunk_size_words}</td>
              <td>${s[name].avg_context_preservation}</td>
              <td>${s[name].avg_retrieval_quality}</td>
              <td>${s[name].avg_memory_kb}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>

    <div class="recommendation">
      <h3>Recommendation</h3>
      <p>${report.recommendation}</p>
    </div>
  `;
}

// ---- Helpers -----------------------------------------------------------
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}
function truncate(str, n) {
  if (!str) return "";
  return str.length > n ? str.slice(0, n) + "…" : str;
}
function showToast(msg, type = "") {
  const toast = document.getElementById("toast");
  toast.textContent = msg;
  toast.className = `toast show ${type}`;
  setTimeout(() => { toast.className = "toast"; }, 3800);
}
