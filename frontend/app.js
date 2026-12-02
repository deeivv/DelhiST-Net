/**
 * DelhiST-Net Frontend Application Controller
 * High-performance, reactive spatio-temporal dashboard for academic presentation.
 */

// Application State
const state = {
  currentCity: 'bbsr', // 'bbsr' or 'delhi'
  currentTab: 'digital-twin',
  currentModel: 'delhist',
  currentScenarioIdx: 0,
  currentHorizon: 0, // 0..5 (+1h to +6h)
  isPlaying: false,
  playSpeed: 1,
  playTimer: null,
  mapMode: 'prediction', // 'prediction' or 'error'
  roadFilter: 'all',
  activeLayers: {
    road_graph: true,
    dynamic_graph: true,
    tooltips: true
  },
  selectedNode: null,
  currentSlide: 1,
  totalSlides: 5,

  // Loaded Data
  data: {
    bbsr: { nodes: [], edges: [], scenarios: [] },
    delhi: { nodes: [], edges: [], scenarios: [] },
    benchmarks: null
  },

  // Map references
  map: null,
  nodeMarkers: [],
  roadPolylines: [],
  dynamicPolylines: [],

  // Chart references
  charts: {
    historyForecast: null,
    benchmarkMae: null,
    benchmarkF1: null,
    monsoonSensitivity: null,
    horizonDrift: null
  }
};

// ============================================================================
// Initialization
// ============================================================================
document.addEventListener('DOMContentLoaded', async () => {
  if (window.lucide) lucide.createIcons();
  initMap();
  await loadAllData();
  setupScenarioOptions();
  renderDigitalTwin();
  renderBenchmarkView();
  initMonsoonLab();
  renderPaperAnalytics();
  setupFiguresGallery();
  if (window.lucide) lucide.createIcons();

  // Auto-start live forecast stream so the map immediately animates across horizons
  if (!state.isPlaying) {
    togglePlay();
  }
});

// Keyboard shortcuts for presentation slides and modals
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeNodeModal();
    closeHelpModal();
    closeLightbox();
  } else if (state.currentTab === 'teacher-viva') {
    if (e.key === 'ArrowRight') nextSlide();
    if (e.key === 'ArrowLeft') prevSlide();
  }
});

// ============================================================================
// Data Loading
// ============================================================================
async function loadAllData() {
  try {
    const [
      bbsrNodes, bbsrEdges, bbsrScenarios,
      delhiNodes, delhiEdges, delhiScenarios,
      paperMetrics
    ] = await Promise.all([
      fetch('data/bbsr_nodes.json').then(r => r.json()),
      fetch('data/bbsr_edges.json').then(r => r.json()),
      fetch('data/bbsr_scenarios.json').then(r => r.json()),
      fetch('data/delhi_nodes.json').then(r => r.json()),
      fetch('data/delhi_edges.json').then(r => r.json()),
      fetch('data/delhi_scenarios.json').then(r => r.json()),
      fetch('data/paper_metrics.json').then(r => r.json())
    ]);

    state.data.bbsr.nodes = bbsrNodes;
    state.data.bbsr.edges = bbsrEdges;
    state.data.bbsr.scenarios = bbsrScenarios;

    state.data.delhi.nodes = delhiNodes;
    state.data.delhi.edges = delhiEdges;
    state.data.delhi.scenarios = delhiScenarios;

    state.data.benchmarks = paperMetrics;
    console.log('DelhiST-Net datasets loaded successfully');
  } catch (err) {
    console.error('Failed to load local demo data:', err);
  }
}

// ============================================================================
// Leaflet Map Setup
// ============================================================================
function initMap() {
  // Bhubaneswar center by default
  state.map = L.map('map', {
    zoomControl: false,
    attributionControl: false
  }).setView([20.2961, 85.8245], 13);

  L.control.zoom({ position: 'bottomright' }).addTo(state.map);

  // Keyless OpenStreetMap tile layer (styled dark via CSS filter)
  const tileLayer = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19
  });
  tileLayer.addTo(state.map);
}

// ============================================================================
// City & Dataset Switcher
// ============================================================================
function switchCity(city) {
  if (state.currentCity === city) return;
  state.currentCity = city;
  state.currentScenarioIdx = 0;
  state.currentHorizon = 0;

  // Update city buttons
  const bbsrBtn = document.getElementById('city-btn-bbsr');
  const delhiBtn = document.getElementById('city-btn-delhi');

  if (city === 'bbsr') {
    bbsrBtn.className = 'city-btn px-2.5 py-1 rounded-md text-xs font-medium bg-blue-600 text-white transition flex items-center space-x-1.5';
    delhiBtn.className = 'city-btn px-2.5 py-1 rounded-md text-xs font-medium text-slate-400 hover:text-slate-100 transition flex items-center space-x-1.5';
    if (state.map) state.map.flyTo([20.2961, 85.8245], 13);
    document.getElementById('road-filter-trunk').textContent = 'Trunk';
    document.getElementById('road-filter-primary').textContent = 'Primary';
    document.getElementById('road-filter-secondary').textContent = 'Secondary';
  } else {
    delhiBtn.className = 'city-btn px-2.5 py-1 rounded-md text-xs font-medium bg-blue-600 text-white transition flex items-center space-x-1.5';
    bbsrBtn.className = 'city-btn px-2.5 py-1 rounded-md text-xs font-medium text-slate-400 hover:text-slate-100 transition flex items-center space-x-1.5';
    if (state.map) state.map.flyTo([28.5850, 77.1650], 12);
    document.getElementById('road-filter-trunk').textContent = 'FRC 1-2';
    document.getElementById('road-filter-primary').textContent = 'FRC 3-4';
    document.getElementById('road-filter-secondary').textContent = 'FRC 5-6';
  }

  setupScenarioOptions();
  renderDigitalTwin();
  renderBenchmarkView();
  if (state.currentTab === 'benchmark') renderBenchmarkCharts();
  initMonsoonLab();
  renderPaperAnalytics();
  if (state.currentTab === 'paper-analytics') renderPaperCharts();
}

// ============================================================================
// Navigation Tabs Switcher
// ============================================================================
function switchTab(tabId) {
  state.currentTab = tabId;
  const tabs = ['digital-twin', 'benchmark', 'monsoon-lab', 'paper-analytics', 'teacher-viva'];

  tabs.forEach(t => {
    const el = document.getElementById(`view-${t}`);
    const btn = document.getElementById(`tab-btn-${t}`);
    if (t === tabId) {
      el.classList.remove('hidden');
      btn.className = 'nav-tab px-3 py-1.5 rounded-md text-xs font-medium flex items-center space-x-1.5 transition bg-blue-600 text-white';
    } else {
      el.classList.add('hidden');
      btn.className = 'nav-tab px-3 py-1.5 rounded-md text-xs font-medium flex items-center space-x-1.5 transition text-slate-400 hover:text-slate-100';
    }
  });

  if (tabId === 'digital-twin' && state.map) {
    setTimeout(() => state.map.invalidateSize(), 150);
  }
  if (tabId === 'benchmark') {
    renderBenchmarkCharts();
  }
  if (tabId === 'paper-analytics') {
    renderPaperCharts();
  }
  if (window.lucide) lucide.createIcons();
}

// ============================================================================
// Scenario Dropdown Population
// ============================================================================
function setupScenarioOptions() {
  const select = document.getElementById('scenario-select');
  select.innerHTML = '';
  const currentCityData = state.data[state.currentCity];
  if (!currentCityData || !currentCityData.scenarios) return;

  currentCityData.scenarios.forEach((sc, idx) => {
    const opt = document.createElement('option');
    opt.value = idx;
    opt.textContent = `${sc.title} (IST: ${sc.hour_ist}:00)`;
    select.appendChild(opt);
  });
  select.value = state.currentScenarioIdx;
}

function onScenarioSelect(idx) {
  state.currentScenarioIdx = parseInt(idx, 10);
  renderDigitalTwin();
}

// ============================================================================
// Render Digital Twin Map & Network
// ============================================================================
function renderDigitalTwin() {
  const isBBSR = state.currentCity === 'bbsr';
  const cityData = state.data[state.currentCity];
  if (!cityData || !cityData.nodes.length || !cityData.scenarios.length) return;

  const scenario = cityData.scenarios[state.currentScenarioIdx];
  const h = state.currentHorizon;

  // 1. Update HUD Stats & Banner
  document.getElementById('hud-city-label').textContent = isBBSR ? 'Bhubaneswar Speed Network' : 'Delhi Probe Volume Network';
  document.getElementById('hud-metric-unit').textContent = isBBSR ? 'km/h' : 'probes/h';
  document.getElementById('hud-avg-label').textContent = isBBSR ? 'Avg Speed' : 'Avg Volume';
  document.getElementById('hud-bottleneck-label').textContent = isBBSR ? 'Bottlenecks' : 'High Demand';

  // Weather Banner
  const w = scenario.weather;
  document.getElementById('hud-weather-temp').textContent = `${w.temperature}°C`;
  document.getElementById('hud-weather-rain').textContent = `${w.precipitation} mm/h`;
  const badge = document.getElementById('hud-weather-badge');
  if (w.precipitation > 2.5) {
    badge.textContent = 'Monsoon Rain';
    badge.className = 'px-1.5 py-0.5 rounded text-[10px] font-medium bg-rose-950/60 text-rose-300 border border-rose-800/60';
  } else if (w.precipitation > 0) {
    badge.textContent = 'Light Rain';
    badge.className = 'px-1.5 py-0.5 rounded text-[10px] font-medium bg-blue-950/60 text-blue-300 border border-blue-800/60';
  } else {
    badge.textContent = 'Clear / Dry';
    badge.className = 'px-1.5 py-0.5 rounded text-[10px] font-medium bg-emerald-950/60 text-emerald-300 border border-emerald-800/50';
  }

  // Target Forecast Time (converted to IST +05:30)
  const dateObj = new Date(scenario.timestamp_start);
  dateObj.setHours(dateObj.getHours() + h + 1);
  const istStr = dateObj.toLocaleString('en-IN', {
    timeZone: 'Asia/Kolkata',
    month: 'short',
    day: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false
  });
  document.getElementById('timeline-target-time').textContent = `${istStr} IST`;
  document.getElementById('timeline-origin-info').textContent = `12h History -> +${h + 1}h Forecast Horizon`;

  // Get active values based on model
  let values;
  if (state.currentModel === 'ground_truth') {
    values = isBBSR ? scenario.ground_truth_speed[h] : scenario.ground_truth_volume[h];
  } else if (scenario.predictions[state.currentModel]) {
    values = scenario.predictions[state.currentModel][h];
  } else {
    values = scenario.predictions['delhist'][h];
  }

  // Calculate network average and bottleneck counts
  let sum = 0, count = 0, bottlenecks = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    sum += v;
    count++;
    if (isBBSR) {
      if (v < 20) bottlenecks++;
    } else {
      if (v > 650) bottlenecks++;
    }
  }
  const avg = count > 0 ? (sum / count).toFixed(1) : 0;
  document.getElementById('hud-avg-speed').textContent = avg;
  document.getElementById('hud-bottlenecks').textContent = bottlenecks;

  // Approximate current window error vs ground truth
  const gt = isBBSR ? scenario.ground_truth_speed[h] : scenario.ground_truth_volume[h];
  let maeSum = 0;
  for (let i = 0; i < values.length; i++) {
    maeSum += Math.abs(values[i] - gt[i]);
  }
  const currMae = (maeSum / values.length).toFixed(isBBSR ? 3 : 1);
  document.getElementById('hud-curr-error').textContent = currMae;

  // Update Top-Center Live Prediction Insight Banner
  const insightEl = document.getElementById('live-insight-text');
  if (insightEl) {
    const unit = isBBSR ? 'km/h' : 'probes/h';
    const modelLabel = state.currentModel === 'delhist' ? 'DelhiST-Net' : state.currentModel.toUpperCase();
    const bnWord = isBBSR
      ? `${bottlenecks} bottleneck${bottlenecks === 1 ? '' : 's'}`
      : `${bottlenecks} high-demand link${bottlenecks === 1 ? '' : 's'}`;
    if (state.mapMode === 'error') {
      insightEl.textContent = `+${h + 1}h Accuracy Check (${modelLabel}) · Network MAE ${currMae} ${unit} vs Observed Ground Truth`;
    } else {
      insightEl.textContent = `+${h + 1}h Forecast (${modelLabel}) · Avg ${avg} ${unit} · ${bnWord} · MAE ${currMae} ${unit} vs Actual`;
    }
  }

  // Update Legend Labels, Counts & Live Regime Bar
  let c1 = 0, c2 = 0, c3 = 0;
  if (isBBSR) {
    document.getElementById('legend-label-1').textContent = 'Free-Flow (>35 km/h)';
    document.getElementById('legend-label-2').textContent = 'Mild Delay (20-35 km/h)';
    document.getElementById('legend-label-3').textContent = 'Severe Congestion (<20 km/h)';
    values.forEach(v => { if (v >= 35) c1++; else if (v >= 20) c2++; else c3++; });
  } else {
    document.getElementById('legend-label-1').textContent = 'Low Demand (<350/h)';
    document.getElementById('legend-label-2').textContent = 'Medium Demand (350-650/h)';
    document.getElementById('legend-label-3').textContent = 'High Demand (>650/h)';
    values.forEach(v => { if (v < 350) c1++; else if (v <= 650) c2++; else c3++; });
  }
  document.getElementById('legend-count-1').textContent = c1;
  document.getElementById('legend-count-2').textContent = c2;
  document.getElementById('legend-count-3').textContent = c3;

  const totalNodes = Math.max(1, c1 + c2 + c3);
  document.getElementById('regime-bar-1').style.width = `${(c1 / totalNodes * 100).toFixed(1)}%`;
  document.getElementById('regime-bar-2').style.width = `${(c2 / totalNodes * 100).toFixed(1)}%`;
  document.getElementById('regime-bar-3').style.width = `${(c3 / totalNodes * 100).toFixed(1)}%`;

  // Populate Priority Hotspots Quick-Jump List
  const listEl = document.getElementById('bottleneck-quick-list');
  if (listEl) {
    const indexed = values.map((v, i) => ({ idx: i, val: v, node: cityData.nodes[i] }));
    indexed.sort((a, b) => isBBSR ? a.val - b.val : b.val - a.val);
    const top4 = indexed.slice(0, 4);
    const unit = isBBSR ? 'km/h' : 'probes/h';
    listEl.innerHTML = top4.map(item => {
      const roadLabel = item.node.road_type || `FRC ${item.node.frc}`;
      return `
        <button onclick="focusNode(${item.idx})" class="w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-dark-950/80 hover:bg-slate-800/80 border border-slate-800/70 hover:border-rose-500/40 transition text-left">
          <span class="truncate text-slate-200 font-medium">#${item.idx} <span class="text-slate-400 font-normal">(${roadLabel})</span></span>
          <span class="font-mono text-rose-400 font-semibold shrink-0 ml-2">${Number(item.val).toFixed(1)} ${unit}</span>
        </button>
      `;
    }).join('');
  }

  // 2. Render Road Network Physical Polylines
  clearMapLayers();

  if (state.activeLayers.road_graph) {
    const nodes = cityData.nodes;
    cityData.edges.forEach(([u, v, weight]) => {
      const n1 = nodes[u];
      const n2 = nodes[v];
      if (n1 && n2) {
        const poly = L.polyline([[n1.lat, n1.lon], [n2.lat, n2.lon]], {
          color: '#334155',
          weight: 1.5,
          opacity: 0.55
        }).addTo(state.map);
        state.roadPolylines.push(poly);
      }
    });
  }

  // 3. Render DelhiST-Net Dynamic Learned Attention Edges (Cyan Glowing Links)
  if (state.activeLayers.dynamic_graph && scenario.dynamic_links) {
    const nodes = cityData.nodes;
    scenario.dynamic_links.forEach(([u, v, weight]) => {
      const n1 = nodes[u];
      const n2 = nodes[v];
      if (n1 && n2) {
        const poly = L.polyline([[n1.lat, n1.lon], [n2.lat, n2.lon]], {
          color: '#22d3ee',
          weight: 2.2,
          opacity: 0.85,
          className: 'dynamic-edge-anim',
          dashArray: '4, 6'
        }).addTo(state.map);
        state.dynamicPolylines.push(poly);
      }
    });
  }

  // 4. Render Road Nodes as Interactive Circle Markers
  cityData.nodes.forEach((node, idx) => {
    // Check road class filter (supports BBSR road_type and Delhi FRC)
    if (state.roadFilter !== 'all') {
      if (isBBSR) {
        const rType = (node.road_type || '').toLowerCase();
        if (state.roadFilter === 'trunk' && !rType.includes('trunk')) return;
        if (state.roadFilter === 'primary' && !rType.includes('primary')) return;
        if (state.roadFilter === 'secondary' && !rType.includes('secondary')) return;
      } else {
        const frc = Number(node.frc || 3);
        if (state.roadFilter === 'trunk' && frc > 2) return;
        if (state.roadFilter === 'primary' && (frc < 3 || frc > 4)) return;
        if (state.roadFilter === 'secondary' && frc < 5) return;
      }
    }

    const val = values[idx];
    const actualVal = gt[idx];
    const absErr = Math.abs(val - actualVal);
    const isSevere = isBBSR ? (val < 20) : (val > 650);
    const color = state.mapMode === 'error' ? getErrorColor(absErr, isBBSR) : getNodeColor(val, isBBSR);

    if (state.mapMode === 'prediction' && isSevere) {
      const halo = L.circleMarker([node.lat, node.lon], {
        radius: 12,
        fillColor: '#f43f5e',
        color: '#f43f5e',
        weight: 2,
        opacity: 0.75,
        fillOpacity: 0.16,
        className: 'bottleneck-pulse',
        interactive: false
      }).addTo(state.map);
      state.nodeMarkers.push(halo);
    }

    const marker = L.circleMarker([node.lat, node.lon], {
      radius: isSevere ? 6.5 : 4.5,
      fillColor: color,
      color: '#ffffff',
      weight: 0.8,
      opacity: 0.9,
      fillOpacity: 0.88
    }).addTo(state.map);

    // Rich live comparison hover tooltip (Predicted vs Actual vs Error)
    const roadClass = node.road_type || `FRC ${node.frc}`;
    const unit = isBBSR ? 'km/h' : 'probes/h';
    const diff = (val - actualVal).toFixed(1);
    const diffSign = Number(diff) > 0 ? `+${diff}` : diff;
    marker.bindTooltip(`
      <div class="custom-node-tooltip">
        <div class="font-bold text-cyan-400">Node #${node.index} (${roadClass})</div>
        <div class="text-xs text-white mt-1">Predicted: <strong>${Number(val).toFixed(1)} ${unit}</strong></div>
        <div class="text-[11px] text-slate-300">Observed: <span class="font-mono">${Number(actualVal).toFixed(1)} ${unit}</span> <span class="text-cyan-300">(Δ ${diffSign})</span></div>
        <div class="text-[10px] text-gray-400 mt-0.5">Length: ${node.length_m} m | Degree: ${node.degree}</div>
        <div class="text-[10px] text-amber-300 mt-1">Click for 6h Forecast &amp; Signal Plan</div>
      </div>
    `, { sticky: true });

    marker.on('click', () => openNodeModal(node, idx));
    state.nodeMarkers.push(marker);
  });
}

function getErrorColor(err, isBBSR) {
  if (isBBSR) {
    if (err < 1.0) return '#10b981'; // Accurate (<1 km/h)
    if (err < 2.5) return '#f59e0b'; // Moderate (1-2.5 km/h)
    return '#f43f5e'; // High error (>2.5 km/h)
  } else {
    if (err < 50) return '#10b981';
    if (err < 120) return '#f59e0b';
    return '#f43f5e';
  }
}

function getNodeColor(val, isBBSR) {
  if (isBBSR) {
    if (val >= 35) return '#10b981'; // Green (Free flow)
    if (val >= 20) return '#f59e0b'; // Amber (Mild delay)
    return '#f43f5e'; // Red (Severe congestion)
  } else {
    if (val < 350) return '#06b6d4'; // Cyan (Low demand)
    if (val <= 650) return '#f59e0b'; // Amber (Medium demand)
    return '#f43f5e'; // Rose (High demand)
  }
}

function clearMapLayers() {
  state.roadPolylines.forEach(p => state.map.removeLayer(p));
  state.roadPolylines = [];
  state.dynamicPolylines.forEach(p => state.map.removeLayer(p));
  state.dynamicPolylines = [];
  state.nodeMarkers.forEach(m => state.map.removeLayer(m));
  state.nodeMarkers = [];
}

// ============================================================================
// Time & Horizon Playback Engine
// ============================================================================
function setHorizon(h) {
  state.currentHorizon = h;
  for (let i = 0; i < 6; i++) {
    const btn = document.getElementById(`h-btn-${i}`);
    if (i === h) {
      btn.className = 'h-btn px-2.5 py-1 rounded text-xs font-medium bg-blue-600 text-white transition';
    } else {
      btn.className = 'h-btn px-2.5 py-1 rounded text-xs font-medium text-slate-400 hover:text-slate-100 transition';
    }
  }
  renderDigitalTwin();
}

function stepHorizon(delta) {
  let next = state.currentHorizon + delta;
  if (next < 0) next = 5;
  if (next > 5) next = 0;
  setHorizon(next);
}

function togglePlay() {
  state.isPlaying = !state.isPlaying;
  const icon = document.getElementById('play-icon');
  const streamLbl = document.getElementById('live-stream-label');
  if (state.isPlaying) {
    if (icon) icon.setAttribute('data-lucide', 'pause');
    if (streamLbl) streamLbl.textContent = 'LIVE FORECAST';
    startPlaybackLoop();
  } else {
    if (icon) icon.setAttribute('data-lucide', 'play');
    if (streamLbl) streamLbl.textContent = 'PAUSED';
    stopPlaybackLoop();
  }
  if (window.lucide) lucide.createIcons();
}

function startPlaybackLoop() {
  stopPlaybackLoop();
  const interval = 1800 / state.playSpeed;
  state.playTimer = setInterval(() => {
    stepHorizon(1);
    if (state.currentHorizon === 0) {
      // Loop to next scenario when horizon rolls over
      const currentCityData = state.data[state.currentCity];
      if (currentCityData && currentCityData.scenarios) {
        state.currentScenarioIdx = (state.currentScenarioIdx + 1) % currentCityData.scenarios.length;
        document.getElementById('scenario-select').value = state.currentScenarioIdx;
      }
    }
  }, interval);
}

function stopPlaybackLoop() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
}

function setPlaySpeed(speed) {
  state.playSpeed = speed;
  [1, 2, 4].forEach(s => {
    const el = document.getElementById(`speed-${s}x`);
    if (s === speed) {
      el.className = 'px-2 py-0.5 rounded bg-blue-600 text-white font-medium';
    } else {
      el.className = 'px-2 py-0.5 rounded hover:text-slate-100';
    }
  });
  if (state.isPlaying) {
    startPlaybackLoop();
  }
}

// ============================================================================
// Model & Layer Controls
// ============================================================================
function onModelChange(modelName) {
  state.currentModel = modelName;
  renderDigitalTwin();
}

function setMapMode(mode) {
  state.mapMode = mode;
  const predBtn = document.getElementById('map-mode-prediction');
  const errBtn = document.getElementById('map-mode-error');
  if (predBtn && errBtn) {
    if (mode === 'prediction') {
      predBtn.className = 'py-1.5 px-2 rounded-md bg-cyan-600 text-white font-medium transition';
      errBtn.className = 'py-1.5 px-2 rounded-md bg-dark-800 text-slate-300 hover:text-white transition';
    } else {
      errBtn.className = 'py-1.5 px-2 rounded-md bg-cyan-600 text-white font-medium transition';
      predBtn.className = 'py-1.5 px-2 rounded-md bg-dark-800 text-slate-300 hover:text-white transition';
    }
  }
  renderDigitalTwin();
}

function toggleLayer(layerKey, isChecked) {
  state.activeLayers[layerKey] = isChecked;
  renderDigitalTwin();
}

function toggleTooltips(show) {
  state.activeLayers.tooltips = show;
  state.nodeMarkers.forEach(m => {
    if (show) m.openTooltip(); else m.closeTooltip();
  });
}

function filterRoadType(type) {
  state.roadFilter = type;
  ['all', 'trunk', 'primary', 'secondary'].forEach(t => {
    const btn = document.getElementById(`road-filter-${t}`);
    if (t === type) {
      btn.className = 'road-filter-btn py-1 rounded bg-blue-600 text-white font-medium';
    } else {
      btn.className = 'road-filter-btn py-1 rounded bg-dark-800 text-slate-400 hover:text-slate-100';
    }
  });
  renderDigitalTwin();
}

// ============================================================================
// Node Detail Inspector Modal
// ============================================================================
function openNodeModal(node, nodeIdx) {
  state.selectedNode = { node, nodeIdx };
  const isBBSR = state.currentCity === 'bbsr';
  const cityData = state.data[state.currentCity];
  const scenario = cityData.scenarios[state.currentScenarioIdx];

  document.getElementById('modal-node-id-badge').textContent = `Node #${nodeIdx}`;
  document.getElementById('modal-node-title').textContent = isBBSR ?
    `${node.road_type.toUpperCase()} Corridor Segment` : `Delhi Urban Link (FRC ${node.frc})`;
  document.getElementById('modal-node-coords').textContent = `Lat: ${node.lat.toFixed(4)}, Lon: ${node.lon.toFixed(4)}`;
  document.getElementById('modal-node-type').textContent = node.road_type || `FRC ${node.frc}`;
  document.getElementById('modal-node-length').textContent = `${node.length_m} m`;
  document.getElementById('modal-node-speedlimit').textContent = isBBSR ? `${node.speed_limit} km/h` : `${node.speed_limit || 50} km/h`;
  document.getElementById('modal-node-degree').textContent = `${node.degree} edges`;

  // Softmax Congestion Probabilities
  const probs = isBBSR ? scenario.congestion_probs[state.currentHorizon][nodeIdx] :
                         scenario.demand_probs[state.currentHorizon][nodeIdx];

  document.getElementById('modal-prob-free').textContent = `${(probs[0] * 100).toFixed(1)}%`;
  document.getElementById('modal-prob-mild').textContent = `${(probs[1] * 100).toFixed(1)}%`;
  document.getElementById('modal-prob-heavy').textContent = `${(probs[2] * 100).toFixed(1)}%`;

  // Adaptive Signal Timing Recommendation
  const sigBadge = document.getElementById('modal-signal-badge');
  const sigPlan = document.getElementById('modal-signal-plan');
  const sigGreen = document.getElementById('modal-signal-green');
  if (sigBadge && sigPlan && sigGreen) {
    const heavyPct = probs[2] * 100;
    const mildPct = probs[1] * 100;
    if (heavyPct >= 30) {
      sigBadge.textContent = 'Priority Flush';
      sigBadge.className = 'px-1.5 py-0.5 rounded text-[10px] font-medium bg-rose-950/70 text-rose-300 border border-rose-800/60';
      sigPlan.textContent = `High bottleneck risk (${heavyPct.toFixed(1)}%). Extend green phase by +25s and meter upstream inflow.`;
      sigGreen.textContent = '60s';
      sigGreen.className = 'text-base font-bold font-mono text-rose-400';
    } else if (mildPct >= 35 || heavyPct >= 12) {
      sigBadge.textContent = 'Extended Green';
      sigBadge.className = 'px-1.5 py-0.5 rounded text-[10px] font-medium bg-amber-950/70 text-amber-300 border border-amber-800/60';
      sigPlan.textContent = `Moderate queue build-up. Add +15s corridor green extension to prevent spillback.`;
      sigGreen.textContent = '50s';
      sigGreen.className = 'text-base font-bold font-mono text-amber-400';
    } else {
      sigBadge.textContent = 'Normal Cycle';
      sigBadge.className = 'px-1.5 py-0.5 rounded text-[10px] font-medium bg-emerald-950/70 text-emerald-300 border border-emerald-800/50';
      sigPlan.textContent = `Maintain standard 35s green split; free-flow capacity is stable.`;
      sigGreen.textContent = '35s';
      sigGreen.className = 'text-base font-bold font-mono text-emerald-400';
    }
  }

  renderNodeChart(nodeIdx, isBBSR, scenario);
  document.getElementById('node-modal').classList.remove('hidden');
}

function closeNodeModal() {
  document.getElementById('node-modal').classList.add('hidden');
}

function renderNodeChart(nodeIdx, isBBSR, scenario) {
  const ctx = document.getElementById('modal-chart-history-forecast').getContext('2d');
  if (state.charts.historyForecast) {
    state.charts.historyForecast.destroy();
  }

  // 12 History points
  const histVals = scenario.history.map(row => row[nodeIdx]);
  const histLabels = Array.from({ length: 12 }, (_, i) => `H-${12 - i}h`);

  // 6 Forecast points
  const fcLabels = ['+1h', '+2h', '+3h', '+4h', '+5h', '+6h'];
  const labels = [...histLabels, ...fcLabels];

  // Ground Truth curve
  const gtFuture = isBBSR ?
    scenario.ground_truth_speed.map(row => row[nodeIdx]) :
    scenario.ground_truth_volume.map(row => row[nodeIdx]);
  const gtData = [...histVals, ...gtFuture];

  // DelhiST-Net curve
  const delhistFc = scenario.predictions['delhist'].map(row => row[nodeIdx]);
  const delhistData = [...new Array(11).fill(null), histVals[11], ...delhistFc];

  // Comparison baseline curve (selected model if different from delhist/ground_truth, else STGCN)
  const cmpKey = (state.currentModel !== 'delhist' && state.currentModel !== 'ground_truth' && scenario.predictions[state.currentModel])
    ? state.currentModel
    : 'stgcn';
  const cmpLabelMap = {
    delhist_static: 'DelhiST-Net (Static)',
    delhist_dynamic: 'DelhiST-Net (Dynamic Only)',
    stgcn: 'STGCN (Baseline)',
    agcrn: 'AGCRN (Baseline)',
    astgcn: 'ASTGCN (Baseline)',
    lstm: 'LSTM (Baseline)',
    historical_average: 'Historical Average'
  };
  const cmpFc = scenario.predictions[cmpKey] ?
    scenario.predictions[cmpKey].map(row => row[nodeIdx]) : delhistFc;
  const cmpData = [...new Array(11).fill(null), histVals[11], ...cmpFc];

  state.charts.historyForecast = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Ground Truth (Observed)',
          data: gtData,
          borderColor: '#10b981',
          borderWidth: 2.2,
          pointRadius: 2,
          tension: 0.25
        },
        {
          label: 'DelhiST-Net (Our Model)',
          data: delhistData,
          borderColor: '#06b6d4',
          borderWidth: 2.5,
          borderDash: [5, 4],
          pointRadius: 3,
          tension: 0.25
        },
        {
          label: cmpLabelMap[cmpKey] || cmpKey.toUpperCase(),
          data: cmpData,
          borderColor: '#f43f5e',
          borderWidth: 1.8,
          borderDash: [2, 2],
          pointRadius: 2,
          tension: 0.25
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          labels: { color: '#9ca3af', font: { size: 11 } }
        }
      },
      scales: {
        x: {
          grid: { color: 'rgba(75, 85, 99, 0.2)' },
          ticks: { color: '#9ca3af', font: { size: 10 } }
        },
        y: {
          grid: { color: 'rgba(75, 85, 99, 0.2)' },
          ticks: { color: '#9ca3af', font: { size: 10 } },
          title: {
            display: true,
            text: isBBSR ? 'Speed (km/h)' : 'Volume (probes/h)',
            color: '#6b7280',
            font: { size: 10 }
          }
        }
      }
    }
  });
}

// ============================================================================
// Benchmark View Logic
// ============================================================================
function renderBenchmarkView() {
  if (!state.data.benchmarks) return;
  const isBBSR = state.currentCity === 'bbsr';
  const dataKey = isBBSR ? 'bbsr_baselines' : 'delhi_baselines';
  const tableData = state.data.benchmarks[dataKey] || [];

  document.getElementById('bench-dataset-badge').textContent = isBBSR ?
    'Bhubaneswar (Speed km/h)' : 'New Delhi (Probe Volume)';

  // Update Top KPI Cards dynamically from real paper metrics
  const ourRow = tableData.find(r => (r['Model'] || '').includes('DelhiST-Net (full)'));
  const stgcnRow = tableData.find(r => (r['Model'] || '').startsWith('STGCN'));
  const persRow = tableData.find(r => (r['Model'] || '').toLowerCase().includes('persistence'));
  if (ourRow) {
    document.getElementById('card-mae').textContent = `${ourRow['MAE']}`;
    if (persRow && typeof persRow['MAE'] === 'number' && typeof ourRow['MAE'] === 'number') {
      const pct = (((ourRow['MAE'] - persRow['MAE']) / persRow['MAE']) * 100).toFixed(1);
      document.getElementById('card-mae-sub').textContent = `${pct}% vs Persistence`;
    } else {
      document.getElementById('card-mae-sub').textContent = isBBSR ? 'km/h error' : 'probes/h error';
    }
    document.getElementById('card-mae-desc').textContent = isBBSR
      ? 'Mean Absolute Error over 700 segments'
      : 'Mean Absolute Error over 500 segments';

    document.getElementById('card-f1-title').textContent = isBBSR
      ? 'Macro F1 (Congestion)'
      : 'Macro F1 (Demand Regime)';
    document.getElementById('card-f1').textContent = `${ourRow['Macro F1']}`;
    if (stgcnRow && typeof stgcnRow['Macro F1'] === 'number' && typeof ourRow['Macro F1'] === 'number') {
      const f1Gain = (((ourRow['Macro F1'] - stgcnRow['Macro F1']) / stgcnRow['Macro F1']) * 100).toFixed(1);
      document.getElementById('card-f1-sub').textContent = `+${f1Gain}% vs STGCN`;
    }
    const balAcc = typeof ourRow['Bal. acc.'] === 'number' ? `${(ourRow['Bal. acc.'] * 100).toFixed(1)}%` : ourRow['Bal. acc.'];
    document.getElementById('card-balacc').textContent = balAcc;
    const paramsK = typeof ourRow['Params'] === 'number' ? `${(ourRow['Params'] / 1000).toFixed(1)}K` : '–';
    document.getElementById('card-params').textContent = paramsK;
    document.getElementById('card-windows').textContent = isBBSR ? '52 test windows' : '79 test windows';
  }

  // Populate Leaderboard Table
  const tbody = document.getElementById('benchmark-table-body');
  tbody.innerHTML = '';

  tableData.forEach((row, idx) => {
    const tr = document.createElement('tr');
    const isOurModel = (row['Model'] || '').includes('DelhiST-Net');
    tr.className = isOurModel ? 'bg-blue-950/25 border-l-2 border-blue-500' : 'hover:bg-dark-800/60';

    tr.innerHTML = `
      <td class="p-3 font-mono ${idx < 3 ? 'text-slate-200 font-semibold' : 'text-slate-500'}">#${idx + 1}</td>
      <td class="p-3 font-medium ${isOurModel ? 'text-blue-300' : 'text-slate-200'}">
        ${row['Model']}
      </td>
      <td class="p-3 font-mono font-semibold text-white">${row['MAE']}</td>
      <td class="p-3 font-mono text-gray-400">${row['RMSE']}</td>
      <td class="p-3 font-mono text-gray-400">${row['MAPE (%)'] || '–'}</td>
      <td class="p-3 font-mono text-gray-400">${row['R²'] || '–'}</td>
      <td class="p-3 font-mono font-bold text-indigo-400">${row['Macro F1'] || '–'}</td>
      <td class="p-3 font-mono text-emerald-400">${row['Bal. acc.'] || '–'}</td>
      <td class="p-3 font-mono text-gray-500">${row['Params'] || '–'}</td>
    `;
    tbody.appendChild(tr);
  });
}

function renderBenchmarkCharts() {
  if (!state.data.benchmarks) return;
  const isBBSR = state.currentCity === 'bbsr';
  const tableData = state.data.benchmarks[isBBSR ? 'bbsr_baselines' : 'delhi_baselines'] || [];

  // Deduplicate repeated model names and filter valid regression rows
  const seen = new Set();
  const regModels = tableData.filter(r => {
    const name = r['Model'] || '';
    if (seen.has(name) || typeof r['MAE'] !== 'number') return false;
    seen.add(name);
    return true;
  }).slice(0, 8);

  const labels = regModels.map(r => r['Model'].replace('DelhiST-Net', 'DelhiST'));
  const maeVals = regModels.map(r => r['MAE']);
  const rmseVals = regModels.map(r => r['RMSE']);

  // MAE Chart
  const ctxMae = document.getElementById('chart-benchmark-mae').getContext('2d');
  if (state.charts.benchmarkMae) state.charts.benchmarkMae.destroy();
  state.charts.benchmarkMae = new Chart(ctxMae, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [
        { label: 'MAE', data: maeVals, backgroundColor: '#06b6d4', borderRadius: 4 },
        { label: 'RMSE', data: rmseVals, backgroundColor: '#6366f1', borderRadius: 4 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#9ca3af', font: { size: 10 } } } },
      scales: {
        x: { ticks: { color: '#9ca3af', font: { size: 9 }, maxRotation: 25 } },
        y: { ticks: { color: '#9ca3af', font: { size: 10 } } }
      }
    }
  });

  // Classification Chart (only models with classification metrics)
  const seenCls = new Set();
  const clsModels = tableData.filter(r => {
    const name = r['Model'] || '';
    if (seenCls.has(name) || typeof r['Macro F1'] !== 'number') return false;
    seenCls.add(name);
    return true;
  }).slice(0, 8);

  const clsLabels = clsModels.map(r => r['Model'].replace('DelhiST-Net', 'DelhiST'));
  const f1Vals = clsModels.map(r => r['Macro F1']);
  const balAccVals = clsModels.map(r => typeof r['Bal. acc.'] === 'number' ? r['Bal. acc.'] : 0);

  const ctxF1 = document.getElementById('chart-benchmark-f1').getContext('2d');
  if (state.charts.benchmarkF1) state.charts.benchmarkF1.destroy();
  state.charts.benchmarkF1 = new Chart(ctxF1, {
    type: 'bar',
    data: {
      labels: clsLabels,
      datasets: [
        { label: 'Macro F1', data: f1Vals, backgroundColor: '#8b5cf6', borderRadius: 4 },
        { label: 'Balanced Accuracy', data: balAccVals, backgroundColor: '#10b981', borderRadius: 4 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#9ca3af', font: { size: 10 } } } },
      scales: {
        x: { ticks: { color: '#9ca3af', font: { size: 9 }, maxRotation: 25 } },
        y: { min: 0.6, max: 0.88, ticks: { color: '#9ca3af', font: { size: 10 } } }
      }
    }
  });
}

// ============================================================================
// Monsoon & Context Laboratory Logic
// ============================================================================
function initMonsoonLab() {
  onSimUpdate();
}

function onSimUpdate() {
  const rain = parseFloat(document.getElementById('sim-slider-rain').value);
  const temp = parseFloat(document.getElementById('sim-slider-temp').value);
  const shock = parseFloat(document.getElementById('sim-slider-shock').value);

  document.getElementById('slider-rain-val').textContent = `${rain.toFixed(1)} mm/h`;
  document.getElementById('slider-temp-val').textContent = `${temp.toFixed(1)} °C`;
  document.getElementById('slider-shock-val').textContent = `${shock.toFixed(0)}%`;

  // Calculate simulated speed degradation:
  // Base free speed ~ 34.0 km/h
  // Rain impact: non-linear drop
  const rainPenalty = Math.pow(rain / 5.0, 1.15) * 4.2;
  const shockPenalty = (shock / 100.0) * 8.5;
  const predSpeed = Math.max(12.5, 33.8 - rainPenalty - shockPenalty).toFixed(1);
  const speedDelta = (((predSpeed - 33.8) / 33.8) * 100).toFixed(1);

  document.getElementById('sim-res-speed').textContent = `${predSpeed} km/h`;
  document.getElementById('sim-res-speed-delta').textContent = `${speedDelta}%`;

  // Congestion probability
  const heavyProb = Math.min(88, Math.max(3.5, 3.5 + (rain * 2.8) + (shock * 0.45))).toFixed(1);
  document.getElementById('sim-res-heavy-prob').textContent = `${heavyProb}%`;
  document.getElementById('sim-res-heavy-delta').textContent = `+${(heavyProb - 3.5).toFixed(1)}%`;

  // Active top-k attention edges
  const activeAttn = Math.min(120, Math.floor(25 + (rain * 3.5) + (shock * 0.5)));
  document.getElementById('sim-res-attn').textContent = `${activeAttn} Active`;

  renderMonsoonSensitivityChart(rain);
}

function renderMonsoonSensitivityChart(currentRain) {
  const ctx = document.getElementById('chart-monsoon-sensitivity').getContext('2d');
  if (state.charts.monsoonSensitivity) state.charts.monsoonSensitivity.destroy();

  const rainLevels = [0, 2, 5, 8, 12, 16, 20, 25];
  const delhiStSpeeds = rainLevels.map(r => Math.max(13, 33.8 - Math.pow(r / 5.0, 1.15) * 4.2));
  const stgcnSpeeds = rainLevels.map(r => 33.5 - (r * 0.25)); // STGCN blind to rain

  state.charts.monsoonSensitivity = new Chart(ctx, {
    type: 'line',
    data: {
      labels: rainLevels.map(r => `${r} mm/h`),
      datasets: [
        {
          label: 'DelhiST-Net (Context Adaptive)',
          data: delhiStSpeeds,
          borderColor: '#06b6d4',
          backgroundColor: 'rgba(6, 182, 212, 0.15)',
          fill: true,
          tension: 0.35,
          borderWidth: 2.5
        },
        {
          label: 'STGCN (Context Blind)',
          data: stgcnSpeeds,
          borderColor: '#9ca3af',
          borderDash: [4, 4],
          tension: 0.2,
          borderWidth: 1.8
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#9ca3af', font: { size: 11 } } }
      },
      scales: {
        x: { ticks: { color: '#9ca3af', font: { size: 10 } } },
        y: {
          ticks: { color: '#9ca3af', font: { size: 10 } },
          title: { display: true, text: 'Network Speed (km/h)', color: '#6b7280' }
        }
      }
    }
  });
}

// ============================================================================
// Paper Analytics Charts, Ablation Table & Gallery
// ============================================================================
function renderPaperAnalytics() {
  if (!state.data.benchmarks) return;
  const isBBSR = state.currentCity === 'bbsr';

  const badge = document.getElementById('paper-dataset-badge');
  if (badge) badge.textContent = isBBSR ? 'Bhubaneswar (km/h)' : 'New Delhi (probes/h)';
  const ablLabel = document.getElementById('ablation-dataset-label');
  if (ablLabel) ablLabel.textContent = isBBSR ? 'Bhubaneswar Speed Benchmark' : 'New Delhi Probe Volume Benchmark';

  const tbody = document.getElementById('ablation-table-body');
  if (tbody) {
    const ablData = state.data.benchmarks[isBBSR ? 'bbsr_ablation' : 'delhi_ablation'] || [];
    tbody.innerHTML = '';
    ablData.forEach(row => {
      const tr = document.createElement('tr');
      const isFull = (row['Model'] || '').includes('(full)');
      tr.className = isFull ? 'bg-blue-950/25 border-l-2 border-blue-500' : 'hover:bg-dark-800/60';
      tr.innerHTML = `
        <td class="p-3 font-medium ${isFull ? 'text-blue-300' : 'text-slate-200'}">${row['Model']}</td>
        <td class="p-3 font-mono text-slate-100">${row['MAE']}</td>
        <td class="p-3 font-mono text-slate-400">${row['RMSE']}</td>
        <td class="p-3 font-mono text-slate-400">${row['R²'] ?? '–'}</td>
        <td class="p-3 font-mono font-medium text-blue-400">${row['Macro F1'] ?? '–'}</td>
        <td class="p-3 font-mono text-emerald-400">${row['Bal. acc.'] ?? '–'}</td>
        <td class="p-3 font-mono text-slate-500">${row['Params'] ?? '–'}</td>
      `;
      tbody.appendChild(tr);
    });
  }
}

function renderPaperCharts() {
  if (!state.data.benchmarks) return;
  const isBBSR = state.currentCity === 'bbsr';
  const perHorizon = state.data.benchmarks[isBBSR ? 'bbsr_per_horizon' : 'delhi_per_horizon'] || [];

  const horizons = perHorizon.map(h => `+${h.horizon}h`);
  const maeVals = perHorizon.map(h => h.reg_mae);
  const rmseVals = perHorizon.map(h => h.reg_rmse);

  const ctx = document.getElementById('chart-horizon-drift').getContext('2d');
  if (state.charts.horizonDrift) state.charts.horizonDrift.destroy();
  state.charts.horizonDrift = new Chart(ctx, {
    type: 'line',
    data: {
      labels: horizons,
      datasets: [
        {
          label: isBBSR ? 'DelhiST-Net MAE (km/h)' : 'DelhiST-Net MAE (probes/h)',
          data: maeVals,
          borderColor: '#06b6d4',
          borderWidth: 2.5,
          tension: 0.2
        },
        {
          label: isBBSR ? 'DelhiST-Net RMSE (km/h)' : 'DelhiST-Net RMSE (probes/h)',
          data: rmseVals,
          borderColor: '#6366f1',
          borderWidth: 2,
          tension: 0.2
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#9ca3af' } } },
      scales: {
        x: { ticks: { color: '#9ca3af' } },
        y: { ticks: { color: '#9ca3af' } }
      }
    }
  });
}

function setupFiguresGallery() {
  const figures = [
    { name: 'training_curves.png', title: 'Loss & Validation Convergence' },
    { name: 'mae_by_horizon_bbsr.png', title: 'MAE by Horizon (Bhubaneswar)' },
    { name: 'mae_by_horizon_delhi.png', title: 'MAE by Horizon (Delhi)' },
    { name: 'confusion_bbsr_speed.png', title: 'Congestion Confusion Matrix (BBSR)' },
    { name: 'confusion_delhi_volume.png', title: 'Demand Confusion Matrix (Delhi)' },
    { name: 'error_by_weather_bbsr_speed.png', title: 'Error by Weather (BBSR)' },
    { name: 'error_by_weather_delhi_volume.png', title: 'Error by Weather (Delhi)' },
    { name: 'error_by_hour_bbsr_speed.png', title: 'Diurnal Error Profile (BBSR)' },
    { name: 'error_by_hour_delhi_volume.png', title: 'Diurnal Error Profile (Delhi)' },
    { name: 'spatial_error_bbsr_speed.png', title: 'Spatial Error Map (BBSR)' },
    { name: 'spatial_error_delhi_volume.png', title: 'Spatial Error Map (Delhi)' },
    { name: 'parity_bbsr_speed.png', title: 'Parity Scatter Plot (BBSR)' },
    { name: 'parity_delhi_volume.png', title: 'Parity Scatter Plot (Delhi)' }
  ];

  const grid = document.getElementById('figures-gallery-grid');
  grid.innerHTML = '';
  figures.forEach(fig => {
    const card = document.createElement('div');
    card.className = 'bg-dark-950 rounded-md overflow-hidden border border-slate-800/80 hover:border-blue-500/60 cursor-pointer transition p-2 space-y-1.5 group';
    card.onclick = () => openLightbox(`assets/figures/${fig.name}`, fig.title);

    card.innerHTML = `
      <div class="h-28 bg-dark-950 rounded overflow-hidden flex items-center justify-center">
        <img src="assets/figures/${fig.name}" alt="${fig.title}" class="max-h-full object-contain group-hover:scale-105 transition">
      </div>
      <span class="text-[11px] font-medium text-gray-300 block truncate">${fig.title}</span>
    `;
    grid.appendChild(card);
  });
}

function openLightbox(src, title) {
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox-title').textContent = title;
  document.getElementById('lightbox-modal').classList.remove('hidden');
}

function closeLightbox() {
  document.getElementById('lightbox-modal').classList.add('hidden');
}

// ============================================================================
// Teacher Presentation Slide Controller
// ============================================================================
function nextSlide() {
  if (state.currentSlide < state.totalSlides) {
    goToSlide(state.currentSlide + 1);
  }
}

function prevSlide() {
  if (state.currentSlide > 1) {
    goToSlide(state.currentSlide - 1);
  }
}

function goToSlide(n) {
  state.currentSlide = n;
  for (let i = 1; i <= state.totalSlides; i++) {
    const slide = document.getElementById(`slide-${i}`);
    const dot = document.getElementById(`slide-dot-${i}`);
    if (i === n) {
      slide.classList.remove('hidden');
      slide.classList.add('slide-active');
      if (dot) dot.className = 'slide-dot w-7 h-7 rounded text-xs font-medium bg-blue-600 text-white transition';
    } else {
      slide.classList.add('hidden');
      slide.classList.remove('slide-active');
      if (dot) dot.className = 'slide-dot w-7 h-7 rounded text-xs font-medium bg-dark-800 text-slate-400 hover:text-white transition';
    }
  }
  document.getElementById('slide-indicator').textContent = `${n} / ${state.totalSlides}`;
}

// Help Modal
function openHelpModal() {
  document.getElementById('help-modal').classList.remove('hidden');
}
function closeHelpModal() {
  document.getElementById('help-modal').classList.add('hidden');
}

// Theme Toggle (Obsidian Dark vs Daylight Atlas)
function toggleTheme() {
  document.body.classList.toggle('theme-light');
}

// Quick-jump to a bottleneck node on the map and open its inspector
function focusNode(nodeIdx) {
  const cityData = state.data[state.currentCity];
  const node = cityData && cityData.nodes[nodeIdx];
  if (!node) return;
  if (state.map) {
    state.map.flyTo([node.lat, node.lon], 15, { duration: 0.7 });
  }
  openNodeModal(node, nodeIdx);
}

// One-click Monsoon Lab presets
function applyWeatherPreset(rain, temp, shock) {
  const rEl = document.getElementById('sim-slider-rain');
  const tEl = document.getElementById('sim-slider-temp');
  const sEl = document.getElementById('sim-slider-shock');
  if (rEl && tEl && sEl) {
    rEl.value = rain;
    tEl.value = temp;
    sEl.value = shock;
    onSimUpdate();
  }
}
