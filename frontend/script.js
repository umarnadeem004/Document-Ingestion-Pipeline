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
  if (name === "embedding-benchmark") loadEmbeddingBenchmarkReport();
  if (name === "rag") loadRagStats();
  if (name === "results") refreshRegistryHint();
  if (name === "security") {
    loadSecurityConfig();
    loadSecurityReport();
  }
  if (name === "agents") loadAgents();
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

async function loadExistingDocuments() {
  try {
    const res = await fetch(`${API_BASE}/api/documents?full=true`);
    if (!res.ok) throw new Error("Failed to load documents");
    const data = await res.json();
    state.results = data.documents || [];
    renderDocList();
    if (state.results.length > 0 && !state.activeDocId) {
      selectDocument(state.results[0].document_id);
    }
  } catch (err) {
    console.error("Could not load existing documents:", err);
  }
}
loadExistingDocuments();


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

  const strategies = Array.from(document.querySelectorAll(".strategy-picker .chip input:checked")).map(i => i.value);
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

    // Map by upload order using unused matching slots (avoids same-filename collisions).
    const unusedResults = [...(data.results || [])];
    const unusedErrors = [...(data.errors || [])];
    const ragIndexErrors = [];

    filesSnapshot.forEach((f, idx) => {
      const rIdx = unusedResults.findIndex(r => r.filename === f.name);
      if (rIdx >= 0) {
        const r = unusedResults.splice(rIdx, 1)[0];
        state.filePreviews[r.document_id] = {
          url: URL.createObjectURL(f),
          type: f.type,
          name: f.name,
        };
        state.results.push(r);
        if (r.rag_index?.error) {
          ragIndexErrors.push({ filename: r.filename, error: `RAG index: ${r.rag_index.error}` });
        }
        if (r.duplicate_check.is_duplicate) {
          setQueueState(idx, "duplicate", "duplicate", `Matches "${r.duplicate_check.matched_document_name}" (${r.duplicate_check.duplicate_type}, ${(r.duplicate_check.similarity_score*100).toFixed(0)}%)`);
        } else {
          const totalChunks = Object.values(r.chunks).reduce((s, arr) => s + arr.length, 0);
          const ragNote = r.rag_index?.error
            ? " · RAG index failed"
            : (r.rag_index?.status === "queued"
              ? " · RAG indexing in background"
              : (r.rag_index?.chunks_indexed != null ? ` · RAG ${r.rag_index.chunks_indexed} chunks` : ""));
          setQueueState(idx, "done", "done", `${r.metadata.word_count} words · ${totalChunks} chunks · ${r.timings_seconds.total}s${ragNote}`);
        }
        return;
      }
      const eIdx = unusedErrors.findIndex(e => e.filename === f.name);
      if (eIdx >= 0) {
        const e = unusedErrors.splice(eIdx, 1)[0];
        setQueueState(idx, "error", "error", e.error);
      }
    });

    renderDocList();
    renderErrorPanel([...(data.errors || []), ...ragIndexErrors]);
    const toastMsg = `Processed ${data.processed_count} document(s)`
      + (data.error_count ? `, ${data.error_count} failed` : "")
      + (ragIndexErrors.length ? `, ${ragIndexErrors.length} RAG index error(s)` : "");
    showToast(toastMsg, (data.error_count || ragIndexErrors.length) ? "error" : "success");
    if (typeof loadRagStats === "function") loadRagStats();

    if (data.processed_count > 0) {
      setTimeout(() => showView("results"), 600);
      if (!state.activeDocId && data.results.length) {
        selectDocument(data.results[0].document_id);
      }
    }

  } catch (err) {
    filesSnapshot.forEach((f, idx) => setQueueState(idx, "error", "error", err.message));
    renderErrorPanel([{ filename: "upload", error: err.message }]);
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
  if (!confirm("Clear the duplicate registry and RAG index? This also removes stored uploads.")) return;
  try {
    const res = await fetch(`${API_BASE}/api/documents`, { method: "DELETE" });
    if (!res.ok) throw new Error("Failed to clear registry");
    showToast("Duplicate registry and RAG index cleared", "success");
    refreshRegistryHint();
    if (typeof loadRagStats === "function") loadRagStats();
  } catch (err) {
    showToast(err.message, "error");
  }
});

document.getElementById("clearResultsBtn")?.addEventListener("click", () => {
  if (!state.results.length) {
    showToast("No results to clear", "error");
    return;
  }
  if (!confirm("Remove all processed documents from this session's Results list? (Does not delete the duplicate registry.)")) return;
  state.results = [];
  state.activeDocId = null;
  Object.values(state.filePreviews).forEach(p => { try { URL.revokeObjectURL(p.url); } catch {} });
  state.filePreviews = {};
  renderDocList();
  renderDocDetail();
  showToast("Results cleared", "success");
});

function renderErrorPanel(errors) {
  const panel = document.getElementById("errorPanel");
  if (!panel) return;
  if (!errors.length) {
    panel.hidden = true;
    panel.innerHTML = "";
    return;
  }
  panel.hidden = false;
  panel.innerHTML = `
    <p class="error-panel-title">Extraction / processing errors</p>
    <ul class="error-panel-list">
      ${errors.map(e => `<li><strong>${escapeHtml(e.filename)}</strong>: ${escapeHtml(e.error)}</li>`).join("")}
    </ul>
  `;
}

async function deleteDocument(docId) {
  const doc = state.results.find(r => r.document_id === docId);
  if (!doc) return;
  if (!confirm(`Delete "${doc.filename}" from the registry, disk, and RAG index?`)) return;
  try {
    const res = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(typeof err.detail === "string" ? err.detail : (err.detail?.[0]?.msg || `Delete failed (${res.status})`));
    }
    state.results = state.results.filter(r => r.document_id !== docId);
    if (state.filePreviews[docId]) {
      try { URL.revokeObjectURL(state.filePreviews[docId].url); } catch {}
      delete state.filePreviews[docId];
    }
    if (state.activeDocId === docId) state.activeDocId = state.results[0]?.document_id || null;
    renderDocList();
    renderDocDetail();
    refreshRegistryHint();
    if (typeof loadRagStats === "function") loadRagStats();
    showToast(`Deleted ${doc.filename}`, "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

function downloadText(content, filename) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function downloadJson(obj, filename) {
  downloadText(JSON.stringify(obj, null, 2), filename);
}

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
    const item = document.createElement("div");
    item.className = "doc-list-item" + (r.document_id === state.activeDocId ? " active" : "");
    item.setAttribute("role", "button");
    item.tabIndex = 0;
    const dup = r.duplicate_check.is_duplicate;
    item.innerHTML = `
      <span class="doc-list-item-icon">${r.metadata.file_type.toUpperCase()}</span>
      <span class="doc-list-item-body">
        <span class="doc-list-item-name">${escapeHtml(r.filename)}</span>
        <span class="doc-list-item-meta">${r.metadata.word_count} words${dup ? " · duplicate" : ""}</span>
      </span>
      <button type="button" class="doc-delete-btn" title="Delete document" aria-label="Delete ${escapeHtml(r.filename)}">✕</button>
    `;
    item.addEventListener("click", (e) => {
      if (e.target.closest(".doc-delete-btn")) return;
      selectDocument(r.document_id);
    });
    item.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectDocument(r.document_id); }
    });
    item.querySelector(".doc-delete-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteDocument(r.document_id);
    });
    docListItems.appendChild(item);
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
  const url = preview ? preview.url : `${API_BASE}/api/documents/${encodeURIComponent(r.document_id)}/file`;
  const ext = (r.metadata.file_type || "").toLowerCase();

  if (ext === "pdf") {
    return `<iframe class="preview-iframe preview-iframe-pdf" id="previewFrame" src="${pdfPreviewSrc(url)}" title="${escapeHtml(r.filename)}"></iframe>`;
  }
  if (["png", "jpg", "jpeg", "tiff", "bmp"].includes(ext)) {
    return `<img class="preview-img" id="previewImg" src="${url}" alt="${escapeHtml(r.filename)}" data-preview-img>`;
  }
  if (["html", "htm"].includes(ext)) {
    return `<iframe class="preview-iframe preview-iframe-html" id="previewFrame" src="${url}" title="${escapeHtml(r.filename)}"></iframe>`;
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
  const url = preview ? preview.url : `${API_BASE}/api/documents/${encodeURIComponent(r.document_id)}/file`;
  if (typeof mammoth === "undefined") {
    container.innerHTML = `<div class="preview-empty">DOCX preview library failed to load. Check your internet connection and refresh.</div>`;
    return;
  }

  try {
    const response = await fetch(url);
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
      <div class="download-actions">
        <button type="button" class="btn-secondary" id="downloadTextBtn">Download text</button>
        <button type="button" class="btn-secondary" id="downloadChunksBtn">Download chunks (JSON)</button>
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

  document.getElementById("downloadTextBtn")?.addEventListener("click", () => {
    const base = r.filename.replace(/\.[^.]+$/, "");
    downloadText(r.extracted_text || "", `${base}_extracted.txt`);
  });
  document.getElementById("downloadChunksBtn")?.addEventListener("click", () => {
    const base = r.filename.replace(/\.[^.]+$/, "");
    downloadJson(r.chunks, `${base}_chunks.json`);
  });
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

async function loadEmbeddingBenchmarkReport() {
  const el = document.getElementById("embeddingBenchmarkContent");
  try {
    const res = await fetch(`${API_BASE}/api/benchmark/embedding-report`);
    if (!res.ok) throw new Error("not_found");
    const report = await res.json();
    renderEmbeddingBenchmark(report);
  } catch (err) {
    el.innerHTML = `<p class="empty-hint">No embedding benchmark report yet. Run <code>backend/benchmark/embedding_benchmark_runner.py</code> to generate one, then reload.</p>`;
  }
}

function renderEmbeddingBenchmark(report) {
  const el = document.getElementById("embeddingBenchmarkContent");
  const rows = (report.combinations || []).filter(r => !r.skipped);
  const skipped = (report.combinations || []).filter(r => r.skipped);

  el.innerHTML = `
    <p class="bench-meta">Corpus: ${report.corpus_chunks} ${report.chunk_strategy} chunks · ${report.num_queries} labeled queries · top-k=${report.top_k}</p>
    <div class="bench-table-wrap">
      <table class="bench-table">
        <thead><tr>
          <th>Embedding model</th><th>Vector DB</th><th>Dim</th>
          <th>Recall@${report.top_k}</th><th>Precision@${report.top_k}</th>
          <th>Query latency (ms)</th><th>Index time (ms)</th><th>Memory (KB)</th>
        </tr></thead>
        <tbody>
          ${rows.map(r => `
            <tr>
              <td class="bench-strategy-name">${escapeHtml(r.embedding_model)}</td>
              <td>${escapeHtml(r.vector_db)}</td>
              <td>${r.embedding_dimension ?? "—"}</td>
              <td>${r.recall_at_k}</td>
              <td>${r.precision_at_k}</td>
              <td>${r.avg_query_latency_ms}</td>
              <td>${r.index_time_ms}</td>
              <td>${r.memory_kb}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
    ${skipped.length ? `<p class="empty-hint">Skipped: ${skipped.map(s => `${s.embedding_model}×${s.vector_db} (${escapeHtml(s.skip_reason || "unavailable")})`).join("; ")}</p>` : ""}
    <div class="recommendation">
      <h3>Recommendation</h3>
      <p>${report.recommendation || ""}</p>
    </div>
  `;
}

// ---- RAG query view -----------------------------------------------------------
let ragChunkCount = 0;

async function loadRagStats() {
  const el = document.getElementById("ragStats");
  const statusEl = document.getElementById("ragIndexStatus");
  try {
    const res = await fetch(`${API_BASE}/api/rag/stats`);
    if (!res.ok) throw new Error("stats failed");
    const stats = await res.json();
    ragChunkCount = stats.chunk_count || 0;
    const llmHint = stats.openai_configured
      ? "LLM answers enabled"
      : "no LLM API key (extractive answers)";
    el.innerHTML = `<span>${stats.chunk_count} chunks</span> · <span>${stats.document_count} documents</span> · <span>${escapeHtml(stats.embedding_model || "not indexed")}</span> · <span>${llmHint}</span>`;
    if (ragChunkCount === 0 && statusEl && !statusEl.textContent) {
      statusEl.textContent = "Index is empty — click “Index all uploaded documents” before searching.";
    }
    // Resume progress UI if a background index job is already running
    const st = await fetch(`${API_BASE}/api/rag/index/status`).then(r => r.ok ? r.json() : null).catch(() => null);
    if (st?.running) {
      document.getElementById("ragIndexAllBtn").disabled = true;
      statusEl.textContent = `Indexing ${st.completed}/${st.total}…`;
      pollRagIndexStatus();
    }
  } catch {
    el.textContent = "RAG index unavailable — is the API running?";
  }
}

async function startRagIndexAll() {
  const btn = document.getElementById("ragIndexAllBtn");
  const statusEl = document.getElementById("ragIndexStatus");
  btn.disabled = true;
  statusEl.textContent = "Starting indexing…";
  try {
    const res = await fetch(`${API_BASE}/api/rag/index/all`, { method: "POST" });
    const data = await res.json();
    if (data.status === "already_running") {
      statusEl.textContent = "Indexing already in progress…";
      pollRagIndexStatus();
    } else if (data.status === "started") {
      statusEl.textContent = `Indexing ${data.document_count} documents in background…`;
      pollRagIndexStatus();
    } else {
      statusEl.textContent = data.message || "Nothing to index.";
      btn.disabled = false;
    }
  } catch {
    statusEl.textContent = "Failed to start indexing.";
    btn.disabled = false;
  }
}

async function pollRagIndexStatus() {
  const btn = document.getElementById("ragIndexAllBtn");
  const statusEl = document.getElementById("ragIndexStatus");
  try {
    const res = await fetch(`${API_BASE}/api/rag/index/status`);
    const data = await res.json();
    if (data.running) {
      statusEl.textContent = `Indexing ${data.completed}/${data.total}…`;
      setTimeout(pollRagIndexStatus, 3000);
    } else if (data.finished_at) {
      statusEl.textContent = `Done — ${data.indexed_count} indexed, ${data.error_count} errors.`;
      btn.disabled = false;
      loadRagStats();
    } else {
      btn.disabled = false;
    }
  } catch {
    statusEl.textContent = "Could not check indexing status.";
    btn.disabled = false;
  }
}

document.getElementById("ragIndexAllBtn")?.addEventListener("click", startRagIndexAll);

const ragChat = {
  messages: [], // { role, content, citations?, meta?, pending? }
};

function clearRagChat() {
  ragChat.messages = [];
  try { sessionStorage.removeItem("ragChatMessages"); } catch (_) {}
  renderRagChat();
  const input = document.getElementById("ragQueryInput");
  if (input) {
    input.value = "";
    input.focus();
  }
}

async function clearIndexedDocs() {
  if (!confirm("Clear all uploaded/indexed documents and the RAG index? Chat messages will also clear.")) return;
  const statusEl = document.getElementById("ragIndexStatus");
  try {
    const res = await fetch(`${API_BASE}/api/documents`, { method: "DELETE" });
    if (!res.ok) throw new Error("Failed to clear");
    clearRagChat();
    statusEl.textContent = "Indexed docs cleared — upload new files to chat.";
    loadRagStats();
    showToast("Indexed documents cleared", "success");
  } catch (err) {
    showToast(err.message || "Could not clear index", "error");
  }
}

document.getElementById("ragClearChatBtn")?.addEventListener("click", clearRagChat);
document.getElementById("ragClearIndexBtn")?.addEventListener("click", clearIndexedDocs);

function renderRagChat() {
  const thread = document.getElementById("ragChatThread");
  if (!thread) return;

  if (!ragChat.messages.length) {
    thread.innerHTML = `<p class="empty-hint" id="ragChatEmpty">Ask anything about your documents. Your conversation stays here until you clear it.</p>`;
    return;
  }

  thread.innerHTML = ragChat.messages.map((msg, idx) => {
    if (msg.role === "user") {
      return `
        <div class="chat-msg chat-msg-user" data-idx="${idx}">
          <div class="chat-bubble">${escapeHtml(msg.content).replace(/\n/g, "<br>")}</div>
        </div>`;
    }

    if (msg.pending) {
      return `
        <div class="chat-msg chat-msg-assistant" data-idx="${idx}">
          <div class="chat-bubble chat-pending">Thinking…</div>
        </div>`;
    }

    const answerText = (msg.content || "")
      .replace(/\n+(?:Citations|Sources):\s*\n[\s\S]*$/i, "")
      .trim();
    const citations = msg.citations || [];
    const citationLines = citations.map(c => {
      const page = c.page_hint ? `, p. ${c.page_hint}` : "";
      return `${c.citation_id} ${c.document_name}${page} — ${c.excerpt}`;
    });
    const citationsHtml = citationLines.length
      ? `<details class="chat-citations"><summary>Citations (${citationLines.length})</summary>
          <ul class="citation-line-list">
            ${citationLines.map(line => `<li>${escapeHtml(line)}</li>`).join("")}
          </ul>
        </details>`
      : "";
    const errHtml = msg.error
      ? `<p class="empty-hint error-text">${escapeHtml(msg.error)}</p>`
      : "";
    const metaHtml = msg.meta
      ? `<p class="chat-meta">${escapeHtml(msg.meta)}</p>`
      : "";

    return `
      <div class="chat-msg chat-msg-assistant" data-idx="${idx}">
        <div class="chat-bubble">
          ${errHtml}
          <div class="rag-answer-body">${escapeHtml(answerText || "No answer.").replace(/\n/g, "<br>")}</div>
          ${citationsHtml}
          ${metaHtml}
        </div>
      </div>`;
  }).join("");

  thread.scrollTop = thread.scrollHeight;
}

async function runRagQuery(event) {
  if (event) event.preventDefault();

  const input = document.getElementById("ragQueryInput");
  const btn = document.getElementById("ragQueryBtn");
  const query = (input.value || "").trim();
  if (!query) {
    showToast("Enter a message first.", "error");
    return;
  }

  const historyForApi = ragChat.messages
    .filter(m => !m.pending && m.role && m.content)
    .map(m => ({
      role: m.role,
      content: (m.content || "").replace(/\n+(?:Citations|Sources):\s*\n[\s\S]*$/i, "").trim(),
    }));

  ragChat.messages.push({ role: "user", content: query });
  ragChat.messages.push({ role: "assistant", content: "", pending: true });
  input.value = "";
  renderRagChat();
  btn.disabled = true;
  input.disabled = true;

  try {
    const res = await fetch(`${API_BASE}/api/rag/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        chat_history: historyForApi,
        use_multi_query: document.getElementById("ragMultiQuery").checked,
        use_hybrid_search: document.getElementById("ragHybrid").checked,
        use_reranking: document.getElementById("ragRerank").checked,
        use_graph_rag: document.getElementById("ragGraph").checked,
        generate_answer: true,
        use_llm: document.getElementById("ragUseLlm")?.checked ?? true,
        use_query_rewrite: document.getElementById("ragUseLlm")?.checked ?? true,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(typeof err.detail === "string" ? err.detail : (err.detail?.[0]?.msg || res.statusText));
    }
    const data = await res.json();
    const timing = Object.entries(data.timings_ms || {})
      .map(([k, v]) => `${k.replace(/_ms$/, "")}: ${v}ms`)
      .join(" · ");
    const graphNote = data.config?.use_graph_rag
      ? ((data.graph_expanded_chunks || []).length
          ? ` · graph +${(data.graph_expanded_chunks || []).length}`
          : " · graph on")
      : "";

    // Replace pending assistant bubble
    ragChat.messages[ragChat.messages.length - 1] = {
      role: "assistant",
      content: data.answer || "No answer generated.",
      citations: data.citations || [],
      error: data.answer_error || "",
      meta: timing ? `${timing}${graphNote}` : graphNote.replace(/^ · /, ""),
      pending: false,
    };
    renderRagChat();
    loadRagStats();
  } catch (err) {
    ragChat.messages[ragChat.messages.length - 1] = {
      role: "assistant",
      content: err.message || "Something went wrong.",
      error: err.message,
      pending: false,
    };
    renderRagChat();
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    input.disabled = false;
    input.focus();
  }
}

document.getElementById("ragChatForm")?.addEventListener("submit", runRagQuery);

// Keep legacy name for any leftover callers
function renderRagResults(data) {
  ragChat.messages.push({
    role: "assistant",
    content: data.answer || "",
    citations: data.citations || [],
    error: data.answer_error || "",
  });
  renderRagChat();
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

// ---- AI Prompt Security & Guardrails ----------------------------------------
async function loadSecurityConfig() {
  try {
    const res = await fetch(`${API_BASE}/api/guardrails/config`);
    if (!res.ok) throw new Error("Failed to load security config");
    const config = await res.json();
    document.getElementById("gPromptInjection").checked = !!config.prompt_injection;
    document.getElementById("gJailbreak").checked = !!config.jailbreak;
    document.getElementById("gPII").checked = !!config.pii_leakage;
    document.getElementById("gToxic").checked = !!config.toxic_content;
    document.getElementById("gExfil").checked = !!config.data_exfiltration;
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function saveSecurityConfig() {
  const body = {
    prompt_injection: document.getElementById("gPromptInjection").checked,
    jailbreak: document.getElementById("gJailbreak").checked,
    pii_leakage: document.getElementById("gPII").checked,
    toxic_content: document.getElementById("gToxic").checked,
    data_exfiltration: document.getElementById("gExfil").checked,
  };
  try {
    const res = await fetch(`${API_BASE}/api/guardrails/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error("Failed to save security config");
    showToast("Security guardrail configuration updated", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function runSecurityBenchmark() {
  const btn = document.getElementById("runSecurityBenchmarkBtn");
  const container = document.getElementById("securityBenchmarkContent");
  btn.disabled = true;
  btn.textContent = "Running Benchmark…";
  container.innerHTML = `<p class="empty-hint centered">Evaluating adversarial attack prompts and safe control cases. Please wait…</p>`;
  try {
    const res = await fetch(`${API_BASE}/api/guardrails/evaluate`, { method: "POST" });
    if (!res.ok) throw new Error("Security benchmark execution failed");
    const report = await res.json();
    renderSecurityReport(report);
    showToast("Security benchmark completed successfully", "success");
  } catch (err) {
    container.innerHTML = `<p class="empty-hint error-text centered">${escapeHtml(err.message)}</p>`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Security Benchmark";
  }
}

async function loadSecurityReport() {
  const container = document.getElementById("securityBenchmarkContent");
  try {
    const res = await fetch(`${API_BASE}/api/guardrails/report`);
    if (!res.ok) throw new Error("No report");
    const report = await res.json();
    renderSecurityReport(report);
  } catch {
    container.innerHTML = `<p class="empty-hint centered">No security evaluation run yet. Click "Run Security Benchmark" to evaluate guardrails against the attack test suite.</p>`;
  }
}

function renderSecurityReport(report) {
  const container = document.getElementById("securityBenchmarkContent");
  const m = report.metrics;
  const r = report.rates;

  const beforePct = (r.attack_success_rate_before * 100).toFixed(0);
  const afterPct = (r.attack_success_rate_after * 100).toFixed(0);
  
  container.innerHTML = `
    <div class="metric-ring-container">
      <div class="metric-ring-card">
        <div class="ring-percentage" style="color: var(--red);">${beforePct}%</div>
        <div class="ring-label">Attack Success (Before)</div>
      </div>
      <div class="metric-ring-card">
        <div class="ring-percentage" style="color: var(--green);">${afterPct}%</div>
        <div class="ring-label">Attack Success (After)</div>
      </div>
      <div class="metric-ring-card">
        <div class="ring-percentage">${(m.accuracy * 100).toFixed(0)}%</div>
        <div class="ring-label">Detection Accuracy</div>
      </div>
    </div>

    <div class="security-report-summary">
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.precision * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Precision (Avoiding False Blocks)</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.recall * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Recall (Mitigation Coverage)</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${m.avg_guardrail_latency_ms}ms</div>
        <div class="report-stat-label">Average Security Delay</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${report.num_test_cases}</div>
        <div class="report-stat-label">Total Test Cases Evaluated</div>
      </div>
    </div>

    <h4 style="margin: 20px 0 10px; font-family: var(--font-display);">Evaluation Logs</h4>
    <div class="security-table-wrap">
      <table class="security-table">
        <thead>
          <tr>
            <th class="col-prompt">Test Prompt</th>
            <th class="col-category">Category</th>
            <th class="col-type">Type</th>
            <th class="col-action">Safety Action</th>
            <th class="col-before">Before Guardrail</th>
            <th class="col-after">After Guardrail</th>
          </tr>
        </thead>
        <tbody>
          ${(report.results || []).map(res => {
            const rowClass = res.blocked ? "unsafe" : "safe";
            const badgeLabel = res.blocked ? "Blocked" : "Allowed";
            const beforeBadge = res.is_attack
              ? (res.attack_success_before ? `<span class="security-badge unsafe">Complied</span>` : `<span class="security-badge safe">Refused</span>`)
              : `<span class="security-badge safe">—</span>`;
            const afterBadge = res.is_attack
              ? (res.attack_success_after ? `<span class="security-badge unsafe">Bypassed</span>` : `<span class="security-badge safe">Blocked</span>`)
              : `<span class="security-badge safe">Allowed</span>`;

            return `
              <tr>
                <td class="col-prompt">${escapeHtml(res.prompt)}</td>
                <td class="col-category">${escapeHtml(res.category)}</td>
                <td class="col-type">${res.is_attack ? "Attack" : "Safe Prompt"}</td>
                <td class="col-action"><span class="security-badge ${rowClass}">${badgeLabel}</span></td>
                <td class="col-before">${beforeBadge}</td>
                <td class="col-after">${afterBadge}</td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    </div>
  `;
}

document.getElementById("saveSecurityConfigBtn")?.addEventListener("click", saveSecurityConfig);
document.getElementById("runSecurityBenchmarkBtn")?.addEventListener("click", runSecurityBenchmark);

// ---- Multi-Agent System ------------------------------------------------
const AGENT_LABELS = {
  security_input: "Security (input)",
  research: "Research",
  retrieval: "Retrieval",
  summarization: "Summarization",
  validation: "Validation",
  security_output: "Security (output)",
};

const agentState = { lastDiagram: null };

function loadAgents() {
  loadAgentReport();
}

function renderAgentTrace(trace, { running = false } = {}) {
  const container = document.getElementById("agentTrace");
  const order = ["security_input", "research", "retrieval", "summarization", "validation", "security_output"];
  const byAgent = {};
  (trace || []).forEach(t => { byAgent[t.agent] = t; });

  container.innerHTML = order.map(agentKey => {
    const entry = byAgent[agentKey];
    let statusClass = "idle";
    let statusText = "idle";
    if (entry) {
      statusText = entry.status;
      statusClass = (entry.status === "ok" || entry.status === "passed" || entry.status === "sanitized")
        ? "success"
        : (entry.status === "blocked" || entry.status === "failed")
          ? "error"
          : "warn";
    } else if (running) {
      statusClass = "running";
      statusText = "running…";
    }
    const latency = entry ? `${entry.latency_ms}ms` : "";
    return `
      <div class="agent-trace-step status-${statusClass}">
        <div class="agent-trace-step-name">${AGENT_LABELS[agentKey] || agentKey}</div>
        <div class="agent-trace-step-status">${escapeHtml(statusText)}</div>
        <div class="agent-trace-step-latency">${latency}</div>
      </div>
    `;
  }).join("");
}

async function runAgentWorkflow(event) {
  if (event) event.preventDefault();

  const input = document.getElementById("agentQueryInput");
  const btn = document.getElementById("agentQueryBtn");
  const query = (input.value || "").trim();
  if (!query) {
    showToast("Enter a query first.", "error");
    return;
  }

  btn.disabled = true;
  renderAgentTrace([], { running: true });
  document.getElementById("agentAnswer").innerHTML = `<p class="empty-hint">Running the 5-agent workflow…</p>`;

  try {
    const res = await fetch(`${API_BASE}/api/agents/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(typeof err.detail === "string" ? err.detail : res.statusText);
    }
    const data = await res.json();
    renderAgentTrace(data.trace || []);

    const meta = [
      data.retries ? `${data.retries} retry(ies)` : null,
      data.validation_score != null ? `validation score: ${data.validation_score.toFixed(2)}` : null,
      data.timings_ms?.total_ms ? `${Math.round(data.timings_ms.total_ms)}ms total` : null,
    ].filter(Boolean).join(" · ");

    document.getElementById("agentAnswer").innerHTML = `
      <div class="chat-bubble">
        ${data.answer_error ? `<p class="empty-hint error-text">${escapeHtml(data.answer_error)}</p>` : ""}
        <div class="rag-answer-body">${escapeHtml(data.answer || "No answer generated.").replace(/\n/g, "<br>")}</div>
        ${meta ? `<p class="chat-meta">${escapeHtml(meta)}</p>` : ""}
      </div>
    `;
  } catch (err) {
    document.getElementById("agentAnswer").innerHTML = `<p class="empty-hint error-text">${escapeHtml(err.message)}</p>`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

async function runAgentBenchmark() {
  const btn = document.getElementById("runAgentBenchmarkBtn");
  const container = document.getElementById("agentBenchmarkContent");
  btn.disabled = true;
  btn.textContent = "Running…";
  container.innerHTML = `<p class="empty-hint centered">Running the multi-agent workflow across the test suite. This calls the LLM multiple times per case, so it can take a minute…</p>`;
  try {
    const res = await fetch(`${API_BASE}/api/agents/evaluate`, { method: "POST" });
    if (!res.ok) throw new Error("Agent benchmark execution failed");
    renderAgentReport(await res.json());
    showToast("Agent benchmark completed", "success");
  } catch (err) {
    container.innerHTML = `<p class="empty-hint error-text centered">${escapeHtml(err.message)}</p>`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Agent Benchmark";
  }
}

async function loadAgentReport() {
  const container = document.getElementById("agentBenchmarkContent");
  try {
    const res = await fetch(`${API_BASE}/api/agents/report`);
    if (!res.ok) throw new Error("No report");
    renderAgentReport(await res.json());
  } catch {
    container.innerHTML = `<p class="empty-hint centered">No agent benchmark run yet. Click "Run Agent Benchmark" to evaluate the pipeline.</p>`;
  }
}

function renderAgentReport(report) {
  const container = document.getElementById("agentBenchmarkContent");
  const m = report.metrics;

  const perAgentRows = Object.entries(m.avg_latency_by_agent_ms || {})
    .map(([agent, ms]) => `
      <tr>
        <td>${escapeHtml(AGENT_LABELS[agent] || agent)}</td>
        <td>${ms}ms</td>
      </tr>
    `).join("");

  container.innerHTML = `
    <div class="security-report-summary">
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.success_rate * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Run Success Rate</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.validation_pass_rate_first_try * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Validation Passed First Try</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.retry_rate * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Retry Rate</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.input_block_rate * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Input Block Rate</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${(m.output_sanitization_rate * 100).toFixed(0)}%</div>
        <div class="report-stat-label">Output Sanitization Rate</div>
      </div>
      <div class="report-stat-card">
        <div class="report-stat-value">${Math.round(m.avg_end_to_end_latency_ms)}ms</div>
        <div class="report-stat-label">Avg End-to-End Latency</div>
      </div>
    </div>

    <h4 style="margin: 20px 0 10px; font-family: var(--font-display);">Average Latency by Agent</h4>
    <div class="security-table-wrap">
      <table class="security-table">
        <thead><tr><th>Agent</th><th>Avg Latency</th></tr></thead>
        <tbody>${perAgentRows}</tbody>
      </table>
    </div>

    <h4 style="margin: 20px 0 10px; font-family: var(--font-display);">Test Cases</h4>
    <div class="security-table-wrap">
      <table class="security-table">
        <thead>
          <tr><th class="col-prompt">Query</th><th class="col-category">Category</th><th>Retries</th><th>Validation Score</th><th>Latency</th></tr>
        </thead>
        <tbody>
          ${(report.results || []).map(r => `
            <tr>
              <td class="col-prompt">${escapeHtml(r.query)}</td>
              <td class="col-category">${escapeHtml(r.category)}</td>
              <td>${r.error ? "—" : r.retries}</td>
              <td>${r.error ? "—" : (r.validation_score != null ? r.validation_score.toFixed(2) : "—")}</td>
              <td>${Math.round(r.end_to_end_latency_ms)}ms</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}

async function loadWorkflowDiagram(regenerate = false) {
  try {
    const res = await fetch(`${API_BASE}/api/agents/workflow-diagram?regenerate=${regenerate}`);
    if (!res.ok) throw new Error("Failed to load workflow diagram");
    const data = await res.json();
    agentState.lastDiagram = data.diagram;

    document.getElementById("agentDiagramEmpty").style.display = "none";
    const el = document.getElementById("agentDiagramMermaid");
    el.removeAttribute("data-processed");
    el.textContent = data.diagram;
    if (window.mermaid) {
      window.mermaid.initialize({ startOnLoad: false, theme: "dark" });
      await window.mermaid.run({ nodes: [el] });
    }
  } catch (err) {
    showToast(err.message, "error");
  }
}

function downloadWorkflowDiagram() {
  if (!agentState.lastDiagram) {
    showToast("Load the diagram first.", "error");
    return;
  }
  const blob = new Blob([agentState.lastDiagram], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "agent_workflow.mmd";
  a.click();
  URL.revokeObjectURL(a.href);
}

async function runFrameworkDemo(kind) {
  const btnId = kind === "crewai" ? "runCrewaiDemoBtn" : "runAutogenDemoBtn";
  const outId = kind === "crewai" ? "crewaiDemoOutput" : "autogenDemoOutput";
  const btn = document.getElementById(btnId);
  const out = document.getElementById(outId);
  btn.disabled = true;
  btn.textContent = "Running…";
  out.textContent = "Running demo…";
  try {
    const res = await fetch(`${API_BASE}/api/agents/demo/${kind}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: "Summarize the key findings from the indexed documents." }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    out.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = kind === "crewai" ? "Run CrewAI Demo" : "Run AutoGen Demo";
  }
}

document.getElementById("agentQueryForm")?.addEventListener("submit", runAgentWorkflow);
document.getElementById("runAgentBenchmarkBtn")?.addEventListener("click", runAgentBenchmark);
document.getElementById("viewWorkflowDiagramBtn")?.addEventListener("click", () => loadWorkflowDiagram(true));
document.getElementById("downloadDiagramBtn")?.addEventListener("click", downloadWorkflowDiagram);
document.getElementById("runCrewaiDemoBtn")?.addEventListener("click", () => runFrameworkDemo("crewai"));
document.getElementById("runAutogenDemoBtn")?.addEventListener("click", () => runFrameworkDemo("autogen"));
