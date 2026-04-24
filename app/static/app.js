/**
 * app/static/app.js
 * Dashboard JavaScript — handles image upload, API calls, charts, and UI updates.
 */

/* ─────────────────────────────────────────────────────────────────
   DOM Elements
───────────────────────────────────────────────────────────────── */
const dropzone      = document.getElementById('dropzone');
const fileInput     = document.getElementById('file-input');
const dropContent   = document.getElementById('drop-content');
const previewImg    = document.getElementById('preview-img');
const recognizeBtn  = document.getElementById('recognize-btn');
const resultCard    = document.getElementById('result-card');
const loadingOvl    = document.getElementById('loading-overlay');
const zoneSelect    = document.getElementById('zone-select');

let selectedFile = null;
let occupancyChart = null;

/* ─────────────────────────────────────────────────────────────────
   Image Drop / Select
───────────────────────────────────────────────────────────────── */
dropzone.addEventListener('click', () => fileInput.click());

dropzone.addEventListener('dragover', e => {
  e.preventDefault();
  dropzone.classList.add('active');
});

dropzone.addEventListener('dragleave', () => dropzone.classList.remove('active'));

dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.classList.remove('active');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) setFile(file);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

function setFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    previewImg.classList.remove('hidden');
    dropContent.classList.add('hidden');
  };
  reader.readAsDataURL(file);
  recognizeBtn.disabled = false;
}

/* ─────────────────────────────────────────────────────────────────
   Recognize Button
───────────────────────────────────────────────────────────────── */
recognizeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  showLoading(true);

  const formData = new FormData();
  formData.append('image', selectedFile);
  formData.append('zone', zoneSelect.value);

  try {
    const res  = await fetch('/api/recognize', { method: 'POST', body: formData });
    const data = await res.json();
    showLoading(false);

    if (data.error) {
      alert('Error: ' + data.error);
      return;
    }

    displayResult(data);
    refreshDashboard();

  } catch (err) {
    showLoading(false);
    alert('Network error: ' + err.message);
  }
});

/* ─────────────────────────────────────────────────────────────────
   Display Recognition Result
───────────────────────────────────────────────────────────────── */
function displayResult(data) {
  resultCard.classList.remove('hidden');

  document.getElementById('plate-text').textContent = data.plate_text || '——';

  const conf = data.confidence ? (data.confidence * 100).toFixed(1) + '%' : '—';
  document.getElementById('res-confidence').textContent   = conf;
  document.getElementById('res-method').textContent       = data.segmentation_method || '—';
  document.getElementById('res-corners').textContent      = data.corners_found ?? '—';
  document.getElementById('res-perspective').textContent  = data.perspective_corrected ? '✅ Yes' : '❌ No';
  document.getElementById('res-duplicate').textContent    = data.is_duplicate ? '⚠ Duplicate' : '✅ New';
  document.getElementById('res-zone').textContent         = data.zone || '—';

  // Flash plate
  const pd = document.getElementById('plate-display');
  pd.style.transform = 'scale(1.03)';
  setTimeout(() => { pd.style.transform = 'scale(1)'; pd.style.transition = 'transform 0.3s'; }, 200);
}

/* ─────────────────────────────────────────────────────────────────
   Simulator
───────────────────────────────────────────────────────────────── */
async function simulate(action) {
  const plate   = document.getElementById('sim-plate').value.trim().toUpperCase();
  const zone    = document.getElementById('sim-zone').value;
  const simRes  = document.getElementById('sim-result');

  if (!plate) {
    showSimResult('Enter a plate number first.', 'error');
    return;
  }

  try {
    const res  = await fetch('/api/simulate', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ action, plate, zone })
    });
    const data = await res.json();
    const msg  = action === 'entry'
      ? `✅ ${plate} entered ${zone}`
      : `🚪 ${plate} exited (${data.status?.event?.duration_minutes ?? 0} min)`;
    showSimResult(msg, 'success');
    refreshDashboard();
  } catch(err) {
    showSimResult('Error: ' + err.message, 'error');
  }
}

function showSimResult(msg, type) {
  const el = document.getElementById('sim-result');
  el.textContent = msg;
  el.className = 'sim-result ' + type;
  setTimeout(() => el.className = 'sim-result', 4000);
}

/* ─────────────────────────────────────────────────────────────────
   Dashboard Refresh
───────────────────────────────────────────────────────────────── */
async function refreshDashboard() {
  await Promise.all([
    updateAnalytics(),
    updateOccupancy(),
    updateEvents(),
    updateVehiclesTable()
  ]);
}

async function updateAnalytics() {
  try {
    const res  = await fetch('/api/analytics');
    const data = await res.json();
    document.getElementById('stat-active').textContent    = data.active_vehicles ?? 0;
    document.getElementById('stat-entries').textContent   = data.total_entries   ?? 0;
    document.getElementById('stat-occupancy').textContent = (data.occupancy_pct  ?? 0) + '%';
    document.getElementById('stat-available').textContent = data.total_available ?? 0;
  } catch(e) { console.warn('Analytics fetch failed', e); }
}

async function updateOccupancy() {
  try {
    const res  = await fetch('/api/occupancy');
    const data = await res.json();
    renderZoneStatus(data);
    renderOccupancyChart(data);
  } catch(e) { console.warn('Occupancy fetch failed', e); }
}

function renderZoneStatus(zones) {
  const container = document.getElementById('zone-status-list');
  container.innerHTML = zones.map(z => `
    <div class="zone-item">
      <div class="zone-name">${z.zone}</div>
      <div class="zone-bar-wrap">
        <div class="zone-bar-bg">
          <div class="zone-bar-fill ${z.status}"
               style="width: ${z.occupancy_pct}%"></div>
        </div>
      </div>
      <div class="zone-count">${z.occupied}/${z.capacity}</div>
    </div>
  `).join('');
}

function renderOccupancyChart(zones) {
  const ctx    = document.getElementById('occupancy-chart').getContext('2d');
  const labels = zones.map(z => z.zone);
  const occ    = zones.map(z => z.occupied);
  const avail  = zones.map(z => z.available);

  if (occupancyChart) occupancyChart.destroy();

  occupancyChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'Occupied',
          data: occ,
          backgroundColor: 'rgba(108,99,255,0.7)',
          borderRadius: 6,
        },
        {
          label: 'Available',
          data: avail,
          backgroundColor: 'rgba(0,212,255,0.25)',
          borderRadius: 6,
        }
      ]
    },
    options: {
      responsive: true,
      plugins: {
        legend: {
          labels: { color: '#8892b0', font: { size: 12 } }
        }
      },
      scales: {
        x: {
          stacked: true,
          ticks:  { color: '#8892b0' },
          grid:   { color: 'rgba(255,255,255,0.04)' }
        },
        y: {
          stacked: true,
          ticks:  { color: '#8892b0' },
          grid:   { color: 'rgba(255,255,255,0.04)' }
        }
      }
    }
  });
}

async function updateEvents() {
  try {
    const res    = await fetch('/api/events?limit=15');
    const events = await res.json();
    const list   = document.getElementById('events-list');

    if (!events.length) {
      list.innerHTML = '<div class="event-empty">No events yet. Recognize a plate or use the simulator.</div>';
      return;
    }

    list.innerHTML = events.map(ev => `
      <div class="event-item">
        <span class="event-badge badge-${ev.type.toLowerCase()}">${ev.type}</span>
        <span class="event-plate">${ev.plate}</span>
        <span class="event-zone">${ev.zone}</span>
        <span class="event-time">${formatTime(ev.timestamp)}</span>
      </div>
    `).join('');
  } catch(e) { console.warn('Events fetch failed', e); }
}

async function updateVehiclesTable() {
  try {
    const res      = await fetch('/api/active-vehicles');
    const vehicles = await res.json();
    const tbody    = document.getElementById('vehicles-body');

    if (!vehicles.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="empty-row">No vehicles currently parked.</td></tr>';
      return;
    }

    tbody.innerHTML = vehicles.map(v => `
      <tr>
        <td style="font-family:'JetBrains Mono',monospace;font-weight:600;">${v.plate}</td>
        <td>${v.zone}</td>
        <td>${v.entry_time}</td>
        <td>${v.duration_min} min</td>
      </tr>
    `).join('');
  } catch(e) { console.warn('Vehicles fetch failed', e); }
}

/* ─────────────────────────────────────────────────────────────────
   Helpers
───────────────────────────────────────────────────────────────── */
function showLoading(show) {
  loadingOvl.classList.toggle('hidden', !show);
}

function formatTime(isoStr) {
  try {
    const d = new Date(isoStr);
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  } catch { return isoStr; }
}

/* ─────────────────────────────────────────────────────────────────
   Init — auto-refresh every 10 seconds
───────────────────────────────────────────────────────────────── */
refreshDashboard();
setInterval(refreshDashboard, 10_000);
