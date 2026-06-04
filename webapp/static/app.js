/* ══════════════════════════════════════════════════════════════
   MedXAI — Frontend JavaScript
   ══════════════════════════════════════════════════════════════ */

let currentTask = 'brain_tumor';
let currentFile = null;

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadSystemInfo();

  // Make entire dropzone clickable
  document.getElementById('dropzone').addEventListener('click', () => {
    document.getElementById('file-input').click();
  });
});

// ── System Info ───────────────────────────────────────────────────────────────
async function loadSystemInfo() {
  try {
    const res  = await fetch('/api/system');
    const data = await res.json();
    document.getElementById('si-device').textContent = data.device.toUpperCase();
    document.getElementById('si-gpu').textContent    = data.gpu_name    || '—';
    document.getElementById('si-torch').textContent  = data.pytorch;
    document.getElementById('si-cuda').textContent   = data.cuda_available ? '✅ Enabled' : '❌ Disabled';
    document.getElementById('sys-label').textContent = data.cuda_available
      ? `${data.gpu_name || 'GPU'} · CUDA`
      : 'CPU Mode';
  } catch (e) {
    document.getElementById('sys-label').textContent = 'Server Ready';
  }
}

// ── Task Selector ─────────────────────────────────────────────────────────────
function setTask(task) {
  currentTask = task;
  document.querySelectorAll('.nav-pill').forEach(p => p.classList.remove('active'));
  document.getElementById(`nav-${task === 'brain_tumor' ? 'brain' : 'bone'}`).classList.add('active');
  document.getElementById('task-badge').textContent = task === 'brain_tumor' ? 'Brain Tumor' : 'Bone Fracture';
  resetAll(false);   // clear results but keep sidebar
}

// ── File Handling ─────────────────────────────────────────────────────────────
function handleFileInput(input) {
  if (input.files && input.files[0]) {
    setFile(input.files[0]);
  }
}

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('dropzone').classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
}

function setFile(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  if (!['jpg','jpeg','png','bmp','webp'].includes(ext)) {
    showToast('❌ Please upload a JPG, PNG, BMP or WebP image.');
    return;
  }
  currentFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('preview-img').src     = e.target.result;
    document.getElementById('preview-name').textContent = file.name + ` (${(file.size/1024).toFixed(0)} KB)`;
    document.getElementById('dropzone').style.display   = 'none';
    document.getElementById('preview-wrap').style.display = 'block';
    document.getElementById('analyze-btn').disabled = false;
  };
  reader.readAsDataURL(file);
}

function clearPreview() {
  currentFile = null;
  document.getElementById('file-input').value      = '';
  document.getElementById('preview-wrap').style.display = 'none';
  document.getElementById('dropzone').style.display     = 'flex';
  document.getElementById('analyze-btn').disabled       = true;
  showEmpty();
}

// ── XAI Toggle All ────────────────────────────────────────────────────────────
function toggleAllXAI() {
  const checkboxes = document.querySelectorAll('.xai-options input[type=checkbox]');
  const anyChecked = Array.from(checkboxes).some(c => c.checked);
  checkboxes.forEach(c => { c.checked = !anyChecked; });
}

// ── Main Analysis ─────────────────────────────────────────────────────────────
async function analyze() {
  if (!currentFile) return;

  const xaiMethods = Array.from(
    document.querySelectorAll('.xai-options input:checked')
  ).map(c => c.value);

  // Show loading
  showLoading();
  animateProgressSteps();

  // Build form data
  const fd = new FormData();
  fd.append('file', currentFile);
  fd.append('task', currentTask);
  xaiMethods.forEach(m => fd.append('xai', m));

  // Disable button
  const btn  = document.getElementById('analyze-btn');
  const icon = document.getElementById('analyze-icon');
  const text = document.getElementById('analyze-text');
  btn.disabled  = true;
  btn.classList.add('loading');
  icon.textContent = '⏳';
  text.textContent = 'Analyzing…';

  try {
    const res  = await fetch('/api/predict', { method: 'POST', body: fd });
    const data = await res.json();

    if (!res.ok || data.error) {
      showError(data.error || 'Unknown server error');
      return;
    }
    renderResults(data);
  } catch (e) {
    showError('Network error: ' + e.message);
  } finally {
    btn.disabled     = false;
    btn.classList.remove('loading');
    icon.textContent = '⚡';
    text.textContent = 'Analyze Scan';
  }
}

// ── Render Results ────────────────────────────────────────────────────────────
function renderResults(data) {
  hide('empty-state');
  hide('loading-state');
  show('result-content');

  // Prediction banner
  document.getElementById('pred-class').textContent = data.prediction;
  document.getElementById('pred-task').textContent  =
    data.task === 'brain_tumor' ? '🧠 Brain Tumor Classification' : '🦴 Bone Fracture Detection';

  // Animate confidence ring
  animateRing(data.confidence);

  // Images
  document.getElementById('orig-img').src  = 'data:image/png;base64,' + data.original_b64;
  document.getElementById('prob-img').src  = 'data:image/png;base64,' + data.prob_chart_b64;

  // XAI tabs
  renderXAI(data.xai);

  // Prob bars
  renderProbBars(data.all_probs, data.prediction);

  // Scroll results into view
  document.getElementById('result-content').scrollIntoView({ behavior: 'smooth', block: 'start' });

  // Fade in
  document.getElementById('result-content').classList.add('fade-in');
}

function animateRing(conf) {
  const circ   = 2 * Math.PI * 32;   // circumference for r=32
  const offset = circ * (1 - conf);
  const circle = document.getElementById('ring-circle');
  const pctEl  = document.getElementById('conf-pct');

  // Inject gradient def into SVG
  const svg = circle.closest('svg');
  if (!svg.querySelector('#ringGrad')) {
    const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
    defs.innerHTML = `
      <linearGradient id="ringGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#58a6ff"/>
        <stop offset="100%" stop-color="#bc8cff"/>
      </linearGradient>`;
    svg.appendChild(defs);
  }

  circle.style.strokeDasharray  = `${circ} ${circ}`;
  circle.style.strokeDashoffset = circ;    // start empty
  requestAnimationFrame(() => {
    circle.style.strokeDashoffset = offset;
  });

  // Animate number
  let start = 0;
  const target = Math.round(conf * 100);
  const step   = () => {
    start = Math.min(start + 2, target);
    pctEl.textContent = start + '%';
    if (start < target) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function renderXAI(xai) {
  const tabs  = document.getElementById('xai-tabs');
  const panel = document.getElementById('xai-panel');
  tabs.innerHTML  = '';
  panel.innerHTML = '';

  const methodLabels = {
    gradcam:   'Grad-CAM',
    'gradcam++': 'Grad-CAM++',
    eigencam:  'EigenCAM',
    saliency:  'Saliency',
    shap:      'SHAP',
    lime:      'LIME',
  };

  const available = Object.keys(xai).filter(k => !k.endsWith('_error') && xai[k]);
  if (available.length === 0) {
    panel.innerHTML = '<p style="color:var(--text-muted);padding:20px 0;font-size:14px;">No XAI methods selected or all failed.</p>';
    return;
  }

  available.forEach((method, i) => {
    const tab = document.createElement('button');
    tab.className   = 'xai-tab' + (i === 0 ? ' active' : '');
    tab.textContent = methodLabels[method] || method;
    tab.onclick     = () => switchXAITab(method, tab);
    tabs.appendChild(tab);
  });

  // Build all panels (hidden except first)
  available.forEach((method, i) => {
    const div = document.createElement('div');
    div.id          = `xai-pane-${method}`;
    div.style.display = i === 0 ? 'block' : 'none';
    const img = document.createElement('img');
    img.src     = 'data:image/png;base64,' + xai[method];
    img.alt     = method;
    img.loading = 'lazy';
    div.appendChild(img);
    panel.appendChild(div);
  });
}

function switchXAITab(method, tabEl) {
  document.querySelectorAll('.xai-tab').forEach(t => t.classList.remove('active'));
  tabEl.classList.add('active');
  document.querySelectorAll('[id^="xai-pane-"]').forEach(p => p.style.display = 'none');
  const pane = document.getElementById(`xai-pane-${method}`);
  if (pane) { pane.style.display = 'block'; pane.classList.add('fade-in'); }
}

function renderProbBars(allProbs, topClass) {
  const container = document.getElementById('prob-bars');
  container.innerHTML = '';

  Object.entries(allProbs).forEach(([cls, prob]) => {
    const isWinner = cls === topClass;
    const row = document.createElement('div');
    row.className = 'prob-bar-row';
    row.innerHTML = `
      <span class="prob-bar-label">${cls}</span>
      <div class="prob-bar-track">
        <div class="prob-bar-fill ${isWinner ? 'winner' : 'other'}"
             style="transform:scaleX(${prob})"></div>
      </div>
      <span class="prob-bar-val">${(prob*100).toFixed(1)}%</span>`;
    container.appendChild(row);

    // Animate fill after a tick
    requestAnimationFrame(() => {
      const fill = row.querySelector('.prob-bar-fill');
      fill.style.transform = `scaleX(${prob})`;
    });
  });
}

// ── State Helpers ─────────────────────────────────────────────────────────────
function showEmpty()   { show('empty-state'); hide('loading-state'); hide('result-content'); }
function showLoading() { hide('empty-state'); show('loading-state'); hide('result-content'); }
function showError(msg) {
  hide('loading-state');
  show('empty-state');
  document.querySelector('.empty-state h3').textContent = '⚠ Analysis Failed';
  document.querySelector('.empty-state p').textContent  = msg;
}

function show(id) { const el = document.getElementById(id); if (el) el.style.display = ''; }
function hide(id) { const el = document.getElementById(id); if (el) el.style.display = 'none'; }

function resetAll(clearSidebar = true) {
  showEmpty();
  document.querySelector('.empty-state h3').textContent = 'Upload a scan to begin';
  document.querySelector('.empty-state p').textContent  =
    'Choose Brain Tumor or Bone Fracture mode, upload an image, select XAI methods and click Analyze.';
  if (clearSidebar) {
    clearPreview();
  }
}

// ── Progress Steps Animation ───────────────────────────────────────────────────
function animateProgressSteps() {
  const steps = ['ps-infer', 'ps-gradcam', 'ps-saliency', 'ps-done'];
  steps.forEach(id => {
    const el = document.getElementById(id);
    el.classList.remove('active', 'done');
  });

  let i = 0;
  const intervals = [400, 1200, 2400, 3600];
  steps.forEach((id, idx) => {
    setTimeout(() => {
      if (idx > 0) {
        document.getElementById(steps[idx-1]).classList.remove('active');
        document.getElementById(steps[idx-1]).classList.add('done');
      }
      document.getElementById(id).classList.add('active');
    }, intervals[idx]);
  });
}

// ── Toast ─────────────────────────────────────────────────────────────────────
function showToast(msg) {
  const t = document.createElement('div');
  t.style.cssText = `
    position: fixed; bottom: 24px; right: 24px; z-index: 999;
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 12px 18px;
    color: #e6edf3; font-size: 13px;
    box-shadow: 0 4px 20px #00000060;
    animation: fade-in 0.3s ease;
  `;
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3000);
}
