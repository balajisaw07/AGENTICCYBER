/**
 * GenAI Fraud Shield — Dashboard JavaScript
 * All data fetched dynamically from the FastAPI backend.
 * Zero hardcoded content — everything comes from the pipeline outputs.
 */

const API = "http://localhost:8000";

// ── Chart.js defaults ───────────────────────────────────────────────────────
Chart.defaults.color = "#94a3b8";
Chart.defaults.font.family = "'JetBrains Mono', monospace";
Chart.defaults.font.size = 11;

// ── State ────────────────────────────────────────────────────────────────────
let allAttacks = [];
let prCurveChart = null;
let attackBreakdownChart = null;
let loopChart = null;
let simEventSource = null;

// ── Tab navigation ────────────────────────────────────────────────────────────

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`panel-${tab}`).classList.add("active");

    // Lazy-load panel data
    if (tab === "taxonomy" && allAttacks.length === 0) loadTaxonomy();
    if (tab === "detect")   loadDetectionDashboard();
    if (tab === "loop")     loadLoopResults();
  });
});

// ── Health check ──────────────────────────────────────────────────────────────

async function checkHealth() {
  const dot = document.getElementById("status-dot");
  const txt = document.getElementById("status-text");
  try {
    const res = await fetch(`${API}/health`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    dot.className = "status-dot online";
    const parts = [];
    if (data.taxonomy_ready) parts.push("Taxonomy ✓");
    if (data.dataset_ready)  parts.push("Dataset ✓");
    if (data.model_ready)    parts.push(`Model R${data.latest_model_round} ✓`);
    txt.textContent = parts.length ? parts.join(" · ") : "API online";
  } catch {
    dot.className = "status-dot offline";
    txt.textContent = "API offline — start backend";
  }
}

setInterval(checkHealth, 10000);
checkHealth();

// ════════════════════════════════════════════════════════════════════════════
// PANEL 1: TAXONOMY
// ════════════════════════════════════════════════════════════════════════════

async function loadTaxonomy() {
  try {
    const [taxRes, sumRes] = await Promise.all([
      fetch(`${API}/api/taxonomy`),
      fetch(`${API}/api/taxonomy/summary`),
    ]);
    const taxData = await taxRes.json();
    const sumData = await sumRes.json();

    allAttacks = taxData.attacks || [];

    // Header counts
    document.getElementById("taxonomy-count").textContent  = allAttacks.length;
    document.getElementById("channel-count").textContent   = Object.keys(sumData.channels || {}).length;
    document.getElementById("showing-count").textContent   = allAttacks.length;

    // Populate filter dropdowns dynamically
    populateFilter("filter-category", sumData.categories || {});
    populateChannelFilter(sumData.channels || {});

    // Build summary bar
    buildSummaryBar(sumData);

    // Build attack filter for sim panel
    populateSimAttackFilter(allAttacks);

    // Render cards
    renderAttackCards(allAttacks);

  } catch (err) {
    document.getElementById("attack-grid").innerHTML =
      `<div class="loading-placeholder">
        <p style="color:var(--danger)">⚠ Could not load taxonomy<br>
        <small>Make sure the backend is running: <code>uvicorn webapp.backend.main:app --reload</code></small></p>
      </div>`;
    console.error("Taxonomy load error:", err);
  }
}

function populateFilter(selectId, options) {
  const sel = document.getElementById(selectId);
  Object.keys(options).sort().forEach(cat => {
    const opt = document.createElement("option");
    opt.value = cat;
    opt.textContent = `${cat} (${options[cat]})`;
    sel.appendChild(opt);
  });
}

function populateChannelFilter(channels) {
  const sel = document.getElementById("filter-channel");
  Object.keys(channels).sort().forEach(ch => {
    const opt = document.createElement("option");
    opt.value = ch;
    opt.textContent = `${ch} (${channels[ch]})`;
    sel.appendChild(opt);
  });
}

function buildSummaryBar(sumData) {
  const bar = document.getElementById("taxonomy-summary-bar");
  const difficulties = sumData.difficulty_distribution || {};
  const colors = { Low: "#10b981", Medium: "#f59e0b", High: "#ef4444", "Very High": "#a78bfa" };
  bar.innerHTML = Object.entries(difficulties).map(([d, n]) =>
    `<div class="summary-chip" data-difficulty="${d}">
      <span style="color:${colors[d]||'#94a3b8'}">●</span>
      <span>${d}</span>
      <span class="chip-count">${n}</span>
    </div>`
  ).join("") +
  Object.entries(sumData.categories || {}).slice(0, 5).map(([cat, n]) =>
    `<div class="summary-chip">
      <span class="chip-count">${n}</span> <span>${cat}</span>
    </div>`
  ).join("");

  bar.querySelectorAll(".summary-chip[data-difficulty]").forEach(chip => {
    chip.addEventListener("click", () => {
      document.getElementById("filter-difficulty").value = chip.dataset.difficulty;
      applyFilters();
    });
  });
}

function renderAttackCards(attacks) {
  const grid = document.getElementById("attack-grid");
  if (!attacks.length) {
    grid.innerHTML = `<div class="loading-placeholder"><p>No attacks match your filters</p></div>`;
    return;
  }
  grid.innerHTML = attacks.map(atk => `
    <div class="attack-card" data-id="${atk.id}" tabindex="0">
      <div class="attack-card-header">
        <span class="attack-id">${atk.id}</span>
        <span class="difficulty-badge ${(atk.detection_difficulty||'').replace(' ','-')}">${atk.detection_difficulty}</span>
      </div>
      <div class="attack-name">${escHtml(atk.name)}</div>
      <div class="attack-technique">⚡ ${escHtml(atk.genai_technique || '')}</div>
      <div class="attack-channels">
        ${(atk.channels || []).map(ch => `<span class="channel-tag">${ch}</span>`).join('')}
      </div>
      <div class="attack-footer">
        <span class="attack-category">${escHtml(atk.category || '')}</span>
        <span class="view-details">View details →</span>
      </div>
    </div>
  `).join("");

  grid.querySelectorAll(".attack-card").forEach(card => {
    card.addEventListener("click", () => openAttackModal(card.dataset.id));
    card.addEventListener("keydown", e => { if (e.key === "Enter") openAttackModal(card.dataset.id); });
  });
}

function applyFilters() {
  const category   = document.getElementById("filter-category").value;
  const channel    = document.getElementById("filter-channel").value;
  const difficulty = document.getElementById("filter-difficulty").value;
  const search     = document.getElementById("search-attacks").value.toLowerCase();

  const filtered = allAttacks.filter(atk => {
    if (category   && atk.category !== category) return false;
    if (channel    && !(atk.channels || []).includes(channel)) return false;
    if (difficulty && atk.detection_difficulty !== difficulty) return false;
    if (search && !atk.name.toLowerCase().includes(search) &&
        !atk.genai_technique?.toLowerCase().includes(search) &&
        !atk.category?.toLowerCase().includes(search)) return false;
    return true;
  });

  document.getElementById("showing-count").textContent = filtered.length;
  renderAttackCards(filtered);
}

["filter-category","filter-channel","filter-difficulty"].forEach(id =>
  document.getElementById(id).addEventListener("change", applyFilters)
);
document.getElementById("search-attacks").addEventListener("input", applyFilters);

function openAttackModal(attackId) {
  const atk = allAttacks.find(a => a.id === attackId);
  if (!atk) return;

  const sig = atk.behavioral_signature || {};
  const params = atk.injection_params || {};

  document.getElementById("modal-content").innerHTML = `
    <div class="modal-title">${escHtml(atk.name)}</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:1rem">
      <span class="attack-id">${atk.id}</span>
      <span class="difficulty-badge ${(atk.detection_difficulty||'').replace(' ','-')}">${atk.detection_difficulty}</span>
      <span class="channel-tag">${escHtml(atk.category||'')}</span>
    </div>

    <div class="modal-field">
      <div class="modal-field-label">GenAI Technique</div>
      <div class="modal-field-value" style="color:var(--accent3)">⚡ ${escHtml(atk.genai_technique||'')}</div>
    </div>
    <div class="modal-field">
      <div class="modal-field-label">Control Bypassed</div>
      <div class="modal-field-value">🔓 ${escHtml(atk.control_bypassed||'')}</div>
    </div>
    <div class="modal-field">
      <div class="modal-field-label">Payment Channels</div>
      <div class="attack-channels">${(atk.channels||[]).map(c => `<span class="channel-tag">${c}</span>`).join('')}</div>
    </div>
    <div class="modal-field">
      <div class="modal-field-label">Behavioral Signature</div>
      <div class="modal-field-value mono">${JSON.stringify(sig, null, 2)}</div>
    </div>
    <div class="modal-field">
      <div class="modal-field-label">Injection Parameters (used by generator)</div>
      <div class="modal-field-value mono">${JSON.stringify(params, null, 2)}</div>
    </div>
    <div class="modal-field">
      <div class="modal-field-label">Real-World Grounding</div>
      <div class="modal-field-value">📚 ${escHtml(atk.real_world_grounding||'')}</div>
    </div>
    <div class="modal-field">
      <div class="modal-field-label">Why It's Hard to Detect</div>
      <div class="modal-field-value" style="color:var(--warning)">⚠ ${escHtml(atk.evasion_characteristics||'')}</div>
    </div>
    ${atk.estimated_annual_loss_usd ? `
    <div class="modal-field">
      <div class="modal-field-label">Estimated Annual Loss</div>
      <div class="modal-field-value" style="color:var(--danger)">💰 ${escHtml(atk.estimated_annual_loss_usd)}</div>
    </div>` : ''}
  `;

  document.getElementById("attack-modal").style.display = "flex";
}

document.getElementById("modal-close").addEventListener("click", () => {
  document.getElementById("attack-modal").style.display = "none";
});
document.getElementById("attack-modal").addEventListener("click", e => {
  if (e.target === document.getElementById("attack-modal"))
    document.getElementById("attack-modal").style.display = "none";
});

// ════════════════════════════════════════════════════════════════════════════
// PANEL 2: SIMULATE
// ════════════════════════════════════════════════════════════════════════════

const simCountSlider = document.getElementById("sim-count");
const simCountVal    = document.getElementById("sim-count-val");
simCountSlider.addEventListener("input", () => {
  simCountVal.textContent = simCountSlider.value;
});

function populateSimAttackFilter(attacks) {
  const sel = document.getElementById("sim-attack-filter");
  sel.innerHTML = '<option value="">All attack types</option>';
  attacks.forEach(atk => {
    const opt = document.createElement("option");
    opt.value = atk.id;
    opt.textContent = `${atk.id} — ${atk.name.substring(0, 40)}`;
    sel.appendChild(opt);
  });
}

document.getElementById("btn-run-sim").addEventListener("click", async () => {
  const btn = document.getElementById("btn-run-sim");
  btn.disabled = true;
  btn.innerHTML = '<div class="spinner" style="width:16px;height:16px;border-width:2px"></div> Generating...';

  // Clear previous
  document.getElementById("transaction-feed").innerHTML = "";
  document.getElementById("sim-total").textContent  = "0";
  document.getElementById("sim-fraud").textContent  = "0";
  document.getElementById("sim-legit").textContent  = "0";
  document.getElementById("sim-fraud-rate").textContent = "0%";
  document.getElementById("feed-status").textContent = "Live";
  document.getElementById("feed-status").className  = "feed-badge live";

  if (simEventSource) simEventSource.close();

  const n = parseInt(simCountSlider.value);
  const selectedAttacks = [...document.getElementById("sim-attack-filter").selectedOptions]
    .map(o => o.value).filter(v => v);

  try {
    await fetch(`${API}/api/simulate`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ n_transactions: n, attack_ids: selectedAttacks.length ? selectedAttacks : null }),
    });

    // Connect SSE
    simEventSource = new EventSource(`${API}/api/simulation-stream`);
    let total = 0, fraud = 0, legit = 0;

    simEventSource.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.event === "complete") {
        document.getElementById("feed-status").textContent = `Done (${data.stats.total} txns)`;
        document.getElementById("feed-status").className = "feed-badge";
        btn.disabled = false;
        btn.innerHTML = '<span class="btn-icon">⚡</span> Run Simulation';
        simEventSource.close();
        return;
      }

      total++;
      if (data.is_fraud) fraud++; else legit++;

      document.getElementById("sim-total").textContent  = total;
      document.getElementById("sim-fraud").textContent  = fraud;
      document.getElementById("sim-legit").textContent  = legit;
      document.getElementById("sim-fraud-rate").textContent = `${(fraud/total*100).toFixed(1)}%`;

      appendFeedRow(data);
    };

    simEventSource.onerror = () => {
      document.getElementById("feed-status").textContent = "Complete";
      document.getElementById("feed-status").className = "feed-badge";
      btn.disabled = false;
      btn.innerHTML = '<span class="btn-icon">⚡</span> Run Simulation';
    };

  } catch (err) {
    console.error("Simulation error:", err);
    btn.disabled = false;
    btn.innerHTML = '<span class="btn-icon">⚡</span> Run Simulation';
  }
});

function appendFeedRow(txn) {
  const feed = document.getElementById("transaction-feed");
  const empty = feed.querySelector(".feed-empty");
  if (empty) empty.remove();

  const isFraud = txn.is_fraud === 1;
  const time = txn.timestamp ? txn.timestamp.substring(11, 19) : "--:--:--";
  const amount = `₹${txn.amount?.toLocaleString("en-IN") || "0"}`;
  const countries = `${txn.sender_country || "?"} → ${txn.receiver_country || "?"}`;

  const row = document.createElement("div");
  row.className = `feed-row ${isFraud ? "fraud-row" : "legit-row"}`;
  row.innerHTML = `
    <span class="txn-time">${time}</span>
    <span class="txn-amount">${amount}</span>
    <span class="txn-tag ${isFraud ? 'fraud-tag' : 'legit-tag'}">${txn.channel || "?"}</span>
    <span style="font-size:0.78rem;color:var(--text-secondary)">${txn.merchant_category || "?"}</span>
    <span style="font-size:0.75rem;color:var(--text-muted);font-family:var(--font-mono)">${countries}</span>
    <span>
      ${isFraud
        ? `<span class="fraud-tag">🔴 FRAUD</span> ${txn.attack_id ? `<span class="attack-tag">${txn.attack_id}</span>` : ''}`
        : `<span class="legit-tag">🟢 LEGIT</span>`
      }
    </span>
  `;

  feed.insertBefore(row, feed.firstChild);

  // Keep max 100 rows in DOM
  while (feed.children.length > 100) feed.removeChild(feed.lastChild);
}

// ════════════════════════════════════════════════════════════════════════════
// PANEL 3: DETECT
// ════════════════════════════════════════════════════════════════════════════

async function loadDetectionDashboard() {
  try {
    const res = await fetch(`${API}/api/metrics`);
    if (!res.ok) {
      showDetectPlaceholder("No model trained yet. Run: python defend/train_classifier.py");
      return;
    }
    const metrics = await res.json();
    renderMetrics(metrics);
    renderConfusionMatrix(metrics);
    renderPRCurve(metrics);
    renderFeatureImportance(metrics);
    renderAttackBreakdown(metrics);
  } catch (err) {
    showDetectPlaceholder("Backend not available");
  }
  loadFlaggedTransactions();
}

function showDetectPlaceholder(msg) {
  document.querySelectorAll(".metric-val").forEach(el => el.textContent = "—");
}

function renderMetrics(m) {
  const set = (id, val, fmt="f4") => {
    const el = document.getElementById(id);
    if (!el) return;
    el.querySelector(".metric-val").textContent = fmt === "pct"
      ? `${(val * 100).toFixed(2)}%`
      : val?.toFixed(4) || "—";
  };
  set("metric-prauc",     m.pr_auc);
  set("metric-f1",        m.f1);
  set("metric-precision", m.precision);
  set("metric-recall",    m.recall);
  set("metric-fpr",       m.fpr);
  document.getElementById("metric-round").querySelector(".metric-val").textContent = `R${m.round}`;
}

function renderConfusionMatrix(m) {
  document.getElementById("cm-tp").textContent = (m.true_positives || 0).toLocaleString();
  document.getElementById("cm-fp").textContent = (m.false_positives || 0).toLocaleString();
  document.getElementById("cm-tn").textContent = (m.true_negatives || 0).toLocaleString();
  document.getElementById("cm-fn").textContent = (m.false_negatives || 0).toLocaleString();
}

function renderPRCurve(m) {
  const ctx = document.getElementById("pr-curve-chart");
  if (!ctx) return;
  if (prCurveChart) prCurveChart.destroy();

  const pr = m.pr_curve || {};
  prCurveChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: (pr.recall || []).map(r => r.toFixed(2)),
      datasets: [{
        label: `PR-AUC = ${m.pr_auc?.toFixed(4)}`,
        data: pr.precision || [],
        borderColor: "#6366f1",
        backgroundColor: "rgba(99,102,241,0.08)",
        borderWidth: 2,
        pointRadius: 0,
        fill: true,
        tension: 0.3,
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { position: "top" },
        tooltip: { callbacks: {
          label: (ctx) => `Precision: ${ctx.raw?.toFixed(3)} @ Recall: ${ctx.label}`,
        }},
      },
      scales: {
        x: { title: { display:true, text:"Recall" }, grid: { color:"rgba(255,255,255,0.05)" }},
        y: { title: { display:true, text:"Precision" }, min:0, max:1, grid: { color:"rgba(255,255,255,0.05)" }},
      },
    },
  });
}

function renderFeatureImportance(m) {
  const list = document.getElementById("feature-importance-list");
  const features = m.feature_importance || [];
  if (!features.length) { list.innerHTML = `<div class="loading-sm">No feature data</div>`; return; }

  const maxImp = Math.max(...features.map(f => f.importance));
  list.innerHTML = features.map(f => {
    const pct = (f.importance / maxImp * 100).toFixed(1);
    return `<div class="feature-bar-row">
      <span class="feature-bar-name">${f.feature}</span>
      <div class="feature-bar-track"><div class="feature-bar-fill" style="width:${pct}%"></div></div>
      <span class="feature-bar-val">${f.importance.toFixed(4)}</span>
    </div>`;
  }).join("");
}

function renderAttackBreakdown(m) {
  const ctx = document.getElementById("attack-breakdown-chart");
  if (!ctx) return;
  if (attackBreakdownChart) attackBreakdownChart.destroy();

  const breakdown = (m.attack_breakdown || []).slice(0, 20);
  if (!breakdown.length) return;

  const colors = breakdown.map(a =>
    a.detection_rate >= 0.9 ? "rgba(16,185,129,0.7)"
    : a.detection_rate >= 0.7 ? "rgba(245,158,11,0.7)"
    : "rgba(239,68,68,0.7)"
  );

  attackBreakdownChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: breakdown.map(a => `${a.attack_id}`),
      datasets: [{
        label: "Detection Rate",
        data: breakdown.map(a => +(a.detection_rate * 100).toFixed(1)),
        backgroundColor: colors,
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display:false },
        tooltip: { callbacks: {
          title: (items) => {
            const atk = breakdown[items[0].dataIndex];
            return `${atk.attack_id}: ${atk.attack_name?.substring(0,40) || ""}`;
          },
          label: (ctx) => `Detection: ${ctx.raw}% (${breakdown[ctx.dataIndex].detected}/${breakdown[ctx.dataIndex].total_samples})`,
        }},
      },
      scales: {
        x: { min:0, max:100, title:{display:true,text:"Detection Rate (%)"}, grid:{color:"rgba(255,255,255,0.05)"} },
        y: { grid:{display:false} },
      },
    },
  });
}

async function loadFlaggedTransactions() {
  try {
    const res = await fetch(`${API}/api/flagged-transactions?limit=20&min_score=0.5`);
    if (!res.ok) { document.getElementById("flagged-feed").innerHTML = `<div class="loading-sm">No model available</div>`; return; }
    const data = await res.json();
    renderFlaggedFeed(data.flagged || []);
  } catch {
    document.getElementById("flagged-feed").innerHTML = `<div class="loading-sm">Could not load</div>`;
  }
}

document.getElementById("btn-refresh-flagged").addEventListener("click", loadFlaggedTransactions);

function renderFlaggedFeed(transactions) {
  const feed = document.getElementById("flagged-feed");
  if (!transactions.length) {
    feed.innerHTML = `<div class="loading-sm">No flagged transactions</div>`;
    return;
  }
  feed.innerHTML = transactions.map(txn => {
    const score = txn.fraud_score;
    const scoreClass = score >= 0.9 ? "score-critical" : score >= 0.7 ? "score-high" : "score-medium";
    const amount = `₹${(txn.amount || 0).toLocaleString("en-IN")}`;
    return `
      <div class="flagged-row" data-txn="${txn.transaction_id}">
        <span class="flagged-score ${scoreClass}">${(score * 100).toFixed(0)}%</span>
        <div class="flagged-info">
          <div class="flagged-id">${txn.transaction_id || "—"}</div>
          <div class="flagged-detail">${amount} · ${txn.channel || "?"} · ${txn.merchant_category || "?"}</div>
          ${txn.attack_name ? `<div class="flagged-attack">🎯 ${txn.attack_name}</div>` : ''}
        </div>
        <button class="flagged-explain-btn" data-txn="${txn.transaction_id}">🤖 Explain</button>
      </div>`;
  }).join("");

  feed.querySelectorAll(".flagged-explain-btn").forEach(btn => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      showExplanation(btn.dataset.txn);
    });
  });
}

async function showExplanation(txnId) {
  const panel = document.getElementById("explanation-panel");
  const body  = document.getElementById("explanation-body");
  body.innerHTML = `<div style="text-align:center;padding:3rem"><div class="spinner" style="margin:0 auto 1rem"></div><p>Gemini is analyzing...</p></div>`;
  panel.style.display = "block";

  try {
    const res = await fetch(`${API}/api/explain/${txnId}`);
    if (!res.ok) throw new Error("Not found");
    const exp = await res.json();
    renderExplanation(exp);
  } catch (err) {
    body.innerHTML = `<p style="color:var(--danger)">Could not generate explanation: ${err.message}</p>`;
  }
}

function renderExplanation(exp) {
  const body = document.getElementById("explanation-body");
  const shap = (exp.shap_features || []).slice(0, 6);

  body.innerHTML = `
    <div class="exp-risk-badge ${exp.risk_level || 'MEDIUM'}">${exp.risk_level || 'MEDIUM'} RISK</div>
    
    <div class="action-block">
      Recommended Action: ${exp.recommended_action || "MANUAL REVIEW"}
    </div>

    <div class="exp-field">
      <div class="exp-field-label">Fraud Score</div>
      <div class="exp-field-val" style="font-family:var(--font-mono);font-size:1.2rem;color:var(--danger)">${((exp.fraud_score||0)*100).toFixed(1)}%</div>
    </div>

    <div class="exp-field">
      <div class="exp-field-label">Analyst Rationale (Gemini)</div>
      <div class="exp-field-val">${escHtml(exp.rationale || "")}</div>
    </div>

    <div class="exp-field">
      <div class="exp-field-label">Key Risk Signals</div>
      <div class="exp-signals">
        ${(exp.key_risk_signals || []).map(s => `<div class="exp-signal">${escHtml(s)}</div>`).join("")}
      </div>
    </div>

    <div class="exp-field">
      <div class="exp-field-label">Attack Pattern</div>
      <div class="exp-field-val" style="color:var(--accent2)">${escHtml(exp.attack_pattern || "Unknown")}</div>
    </div>

    <div class="exp-field">
      <div class="exp-field-label">SHAP Feature Attribution</div>
      <div class="shap-bar-mini">
        ${shap.map(f => `
          <div class="shap-row">
            <span class="shap-feat">${f.feature}</span>
            <span class="shap-val ${f.shap_value > 0 ? 'pos' : 'neg'}">${f.shap_value > 0 ? '+' : ''}${f.shap_value.toFixed(4)}</span>
            <span style="font-size:0.7rem;color:var(--text-muted)">${f.direction}</span>
          </div>`).join("")}
      </div>
    </div>

    ${exp.analyst_note ? `
    <div class="exp-field">
      <div class="exp-field-label">Analyst Note</div>
      <div class="exp-field-val" style="color:var(--text-muted);font-style:italic">${escHtml(exp.analyst_note)}</div>
    </div>` : ''}
  `;
}

document.getElementById("exp-close").addEventListener("click", () => {
  document.getElementById("explanation-panel").style.display = "none";
});

// ════════════════════════════════════════════════════════════════════════════
// PANEL 4: LOOP
// ════════════════════════════════════════════════════════════════════════════

async function loadLoopResults() {
  try {
    const res = await fetch(`${API}/api/loop-results`);
    const data = await res.json();
    const rounds = (data.rounds || []).filter(r => r.split === "test" || !r.split);
    renderLoopChart(rounds);
    renderLoopTable(rounds);
  } catch {
    /* ignore — backend might not have results yet */
  }
}

function renderLoopChart(rounds) {
  const ctx = document.getElementById("loop-chart");
  if (!ctx) return;
  if (loopChart) loopChart.destroy();

  if (!rounds.length) {
    ctx.parentElement.innerHTML = `<div class="loading-sm" style="padding:4rem;text-align:center">
      Run the loop to see results here
    </div>`;
    return;
  }

  const labels = rounds.map(r => `Round ${r.round}`);

  loopChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "PR-AUC (primary)",
          data: rounds.map(r => r.pr_auc),
          borderColor: "#6366f1",
          backgroundColor: "rgba(99,102,241,0.1)",
          borderWidth: 3,
          pointRadius: 6,
          pointBackgroundColor: "#6366f1",
          fill: true,
          yAxisID: "y",
          tension: 0.4,
        },
        {
          label: "F1-Score",
          data: rounds.map(r => r.f1),
          borderColor: "#10b981",
          borderWidth: 2,
          pointRadius: 5,
          fill: false,
          yAxisID: "y",
          tension: 0.4,
          borderDash: [4, 4],
        },
        {
          label: "FPR (False +ve Rate)",
          data: rounds.map(r => r.fpr),
          borderColor: "#ef4444",
          borderWidth: 2,
          pointRadius: 5,
          fill: false,
          yAxisID: "y2",
          tension: 0.4,
          borderDash: [2, 4],
        },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { position: "top" },
        tooltip: { callbacks: {
          label: (ctx) => `${ctx.dataset.label}: ${ctx.raw?.toFixed(4)}`,
        }},
        annotation: {
          annotations: rounds.length > 1 ? [{
            type: "label",
            xValue: rounds.length - 1,
            yValue: rounds[rounds.length-1].pr_auc,
            content: [`+${(rounds[rounds.length-1].pr_auc - rounds[0].pr_auc).toFixed(4)}`, "improvement"],
            color: "#6366f1",
          }] : [],
        },
      },
      scales: {
        x: { grid: { color: "rgba(255,255,255,0.05)" } },
        y: {
          type: "linear", position: "left",
          min: 0, max: 1,
          title: { display:true, text:"PR-AUC / F1" },
          grid: { color: "rgba(255,255,255,0.05)" },
        },
        y2: {
          type: "linear", position: "right",
          min: 0,
          title: { display:true, text:"False Positive Rate" },
          grid: { display:false },
        },
      },
    },
  });
}

function renderLoopTable(rounds) {
  const tbody = document.getElementById("loop-results-tbody");
  if (!rounds.length) return;

  const bestPR = Math.max(...rounds.map(r => r.pr_auc));

  tbody.innerHTML = rounds.map((r, i) => {
    const delta = i > 0 ? r.pr_auc - rounds[i-1].pr_auc : null;
    const isBest = r.pr_auc === bestPR;
    return `<tr class="${isBest ? 'best-round' : ''}">
      <td>${r.round}${isBest ? ' ⭐' : ''}</td>
      <td>${r.pr_auc?.toFixed(4)}</td>
      <td>${r.f1?.toFixed(4)}</td>
      <td>${r.precision?.toFixed(4)}</td>
      <td>${r.recall?.toFixed(4)}</td>
      <td>${r.fpr?.toFixed(4)}</td>
      <td>${r.false_negatives || "—"}</td>
      <td>${delta !== null
        ? `<span class="${delta > 0 ? 'delta-pos' : 'delta-neg'}">${delta > 0 ? '+' : ''}${delta.toFixed(4)}</span>`
        : "—"}</td>
    </tr>`;
  }).join("");
}

// Loop run button
document.getElementById("btn-run-loop").addEventListener("click", async () => {
  const n = parseInt(document.getElementById("loop-rounds").value) || 1;
  const btn = document.getElementById("btn-run-loop");
  const badge = document.getElementById("loop-status-badge");

  btn.disabled = true;
  badge.textContent = "Running...";
  badge.className = "loop-status-badge running";

  // Activate stepper
  ["step-generate","step-train","step-evaluate","step-mutate"].forEach((id,i) => {
    setTimeout(() => {
      document.querySelectorAll(".step").forEach(s => s.classList.remove("active"));
      document.getElementById(id)?.classList.add("active");
    }, i * 15000);
  });

  try {
    await fetch(`${API}/api/run-loop`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ n_rounds: n }),
    });
    pollLoopStatus();
  } catch (err) {
    badge.textContent = "Error";
    badge.className = "loop-status-badge";
    btn.disabled = false;
  }
});

function pollLoopStatus() {
  const interval = setInterval(async () => {
    try {
      const res = await fetch(`${API}/api/loop-status`);
      const data = await res.json();

      if (!data.running) {
        clearInterval(interval);
        document.getElementById("btn-run-loop").disabled = false;
        document.getElementById("loop-status-badge").textContent = "Done ✓";
        document.getElementById("loop-status-badge").className = "loop-status-badge done";
        document.querySelectorAll(".step").forEach(s => s.classList.remove("active"));
        document.querySelectorAll(".step").forEach(s => s.classList.add("done"));
        loadLoopResults();

        // Log mutation event
        const log = document.getElementById("mutation-log");
        const entry = document.createElement("div");
        entry.className = "log-entry";
        entry.innerHTML = `
          <div class="log-entry-header">🔄 Loop Round Completed — ${new Date().toLocaleTimeString()}</div>
          <div class="log-entry-body">Gemini analyzed false negatives and generated harder attack variants. Model retrained on augmented dataset. Results updated.</div>`;
        log.querySelector(".log-empty")?.remove();
        log.insertBefore(entry, log.firstChild);
      }
    } catch { clearInterval(interval); }
  }, 5000);
}

// ── Utility ────────────────────────────────────────────────────────────────────

function escHtml(str) {
  return String(str || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

// ── Init ───────────────────────────────────────────────────────────────────────

window.addEventListener("DOMContentLoaded", () => {
  loadTaxonomy();  // Load taxonomy on page load
});
