const TYPE_COLORS = {
  Crop: "#0d9488",
  DiseasePest: "#e11d48",
  Symptom: "#d97706",
  Environment: "#f59e0b",
  Sensor: "#2563eb",
  AIModel: "#7c3aed",
  Treatment: "#059669",
  Deployment: "#334155",
};

const PARAM_META = {
  w_sem: "语义相似度启发权重",
  w_struct: "图结构跳数启发权重",
  w_conf: "三元组置信度代价权重",
  c_puct: "MCTS PUCT 探索系数",
  lambda_cal: "小样本分布校准系数",
  tau_abstain: "对比检索幻觉拒答阈值",
};

let graphData = null;
let savedResults = null;
let activePreset = null;

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

function setupTabs() {
  document.querySelectorAll("#main-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#main-tabs .tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function renderPresets(presets) {
  const container = document.getElementById("preset-list");
  container.innerHTML = "";
  presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.className = `preset-item ${p.id.includes("trap") ? "trap" : ""}`;
    btn.innerHTML = `<span class="preset-tag">${p.tag}</span><div class="preset-title">${p.title}</div>`;
    btn.addEventListener("click", () => {
      activePreset = p;
      document.getElementById("question-input").value = p.question;
      document.getElementById("target-type-select").value = p.target_type || "";
      runReasoning(false);
    });
    container.appendChild(btn);
  });
}

function renderSubgraphSVG(result) {
  const svg = document.getElementById("kg-svg");
  if (!graphData) return;

  const entityMap = Object.fromEntries(graphData.entities.map((e) => [e.id, e]));
  const startId = result?.start_entity?.id;
  const bestNodes = result?.best_path ? result.best_path.nodes.map((n) => n.id) : [];
  const bestEdgeKeys = new Set(
    (result?.best_path?.edges || []).map((e) => `${e.source}|${e.relation}|${e.target}`)
  );

  // Collect focal subgraph: nodes from top 4 candidate paths + immediate conflicts from startId
  const focalNodeIds = new Set();
  if (startId) focalNodeIds.add(startId);
  (result?.candidate_paths || []).slice(0, 4).forEach((cp) => {
    cp.nodes.forEach((n) => focalNodeIds.add(n.id));
  });
  // Include conflict edges connected to focal nodes so user can visually see hallucination traps
  const focalEdges = [];
  const seenE = new Set();
  graphData.edges.forEach((e) => {
    const k = `${e.source}|${e.relation}|${e.target}`;
    if (seenE.has(k)) return;
    if (focalNodeIds.has(e.source) && focalNodeIds.has(e.target)) {
      focalEdges.push(e);
      seenE.add(k);
    } else if (e.is_conflict && e.source === startId) {
      focalNodeIds.add(e.target);
      focalEdges.push(e);
      seenE.add(k);
    }
  });

  // Layered left-to-right layout by shortest hop distance from startId
  const depth = { [startId]: 0 };
  const queue = [startId];
  while (queue.length > 0) {
    const cur = queue.shift();
    focalEdges.forEach((e) => {
      if (e.source === cur && depth[e.target] === undefined) {
        depth[e.target] = Math.min(4, depth[cur] + 1);
        queue.push(e.target);
      }
    });
  }
  // Ensure best path nodes have monotonic increasing layer
  bestNodes.forEach((nid, i) => { depth[nid] = i; });
  focalNodeIds.forEach((nid) => {
    if (depth[nid] === undefined) depth[nid] = 1;
  });

  const layers = {};
  focalNodeIds.forEach((nid) => {
    const d = depth[nid];
    if (!layers[d]) layers[d] = [];
    layers[d].push(nid);
  });

  const layerKeys = Object.keys(layers).map(Number).sort((a, b) => a - b);
  const W = 820, H = 460;
  const xPad = 88;
  const xStep = layerKeys.length > 1 ? (W - xPad * 2) / (layerKeys.length - 1) : 0;

  const pos = {};
  layerKeys.forEach((lk, li) => {
    const list = layers[lk];
    // Put bestPath node near vertical center for visual clarity
    list.sort((a, b) => (bestNodes.includes(b) ? 1 : 0) - (bestNodes.includes(a) ? 1 : 0));
    const x = layerKeys.length === 1 ? W / 2 : xPad + li * xStep;
    const yStep = (H - 100) / Math.max(1, list.length);
    list.forEach((nid, idx) => {
      const y = list.length === 1 ? H / 2 : 64 + yStep * (idx + 0.5);
      pos[nid] = { x, y };
    });
  });

  let html = `
    <defs>
      <marker id="arrow-muted" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
      </marker>
      <marker id="arrow-best" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
      </marker>
      <marker id="arrow-bad" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
      </marker>
      <filter id="glow">
        <feGaussianBlur stdDeviation="2.5" result="blur"/>
        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
      </filter>
    </defs>
  `;

  // Draw edges
  focalEdges.forEach((e) => {
    const p1 = pos[e.source], p2 = pos[e.target];
    if (!p1 || !p2) return;
    const k = `${e.source}|${e.relation}|${e.target}`;
    const isBest = bestEdgeKeys.has(k);
    const isBad = e.is_conflict || e.is_distractor;
    const stroke = isBest ? "#0f766e" : isBad ? "#dc2626" : "#cbd5e1";
    const width = isBest ? 3.5 : isBad ? 2 : 1.5;
    const dash = isBad ? 'stroke-dasharray="6 4"' : "";
    const marker = isBest ? "url(#arrow-best)" : isBad ? "url(#arrow-bad)" : "url(#arrow-muted)";
    const mx = (p1.x + p2.x) / 2;
    const my = (p1.y + p2.y) / 2 - (isBad ? 16 : 8);

    html += `<path d="M ${p1.x} ${p1.y} Q ${mx} ${my} ${p2.x} ${p2.y}" fill="none" stroke="${stroke}" stroke-width="${width}" ${dash} marker-end="${marker}" ${isBest ? 'filter="url(#glow)"' : ''} />`;
    if (isBest || isBad) {
      const lbl = isBad ? `${e.relation} (${e.is_conflict ? '冲突' : '噪声'}:${e.confidence})` : `${e.relation} (${e.confidence})`;
      html += `<text x="${mx}" y="${my - 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${isBest ? '#0f766e' : '#b91c1c'}">${lbl}</text>`;
    }
  });

  // Draw nodes
  focalNodeIds.forEach((nid) => {
    const ent = entityMap[nid];
    const p = pos[nid];
    if (!ent || !p) return;
    const color = TYPE_COLORS[ent.etype] || "#475569";
    const isBestNode = bestNodes.includes(nid);
    const isStart = nid === startId;
    const r = isBestNode || isStart ? 21 : 16;

    if (ent.is_tail) {
      html += `<circle cx="${p.x}" cy="${p.y}" r="${r + 6}" fill="none" stroke="${color}" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.85"/>`;
    }
    html += `<circle cx="${p.x}" cy="${p.y}" r="${r}" fill="${color}" stroke="${isBestNode ? '#0f172a' : '#fff'}" stroke-width="${isBestNode ? 3 : 2}" />`;
    const shortType = ent.etype.slice(0, 3).toUpperCase();
    html += `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#fff">${shortType}</text>`;
    const tailTag = ent.is_tail ? " [长尾]" : "";
    html += `<rect x="${p.x - 56}" y="${p.y + r + 5}" width="112" height="19" rx="4" fill="rgba(255,255,255,0.92)" stroke="#e2e8f0" stroke-width="0.8"/>`;
    html += `<text x="${p.x}" y="${p.y + r + 18}" text-anchor="middle" font-size="11" font-weight="${isBestNode ? '700' : '500'}" fill="#0f172a">${ent.name.slice(0, 9)}${tailTag}</text>`;
  });

  svg.innerHTML = html;
}

function renderResultPanel(res) {
  document.getElementById("latency-tag").textContent = `${res.latency_ms} ms`;
  const banner = document.getElementById("verdict-banner");
  if (res.abstained) {
    banner.className = "verdict-banner blocked";
    banner.innerHTML = `
      <div class="verdict-kicker">HALLUCINATION GUARD · 已触发风险阻断与拒答</div>
      <div class="verdict-main">拒绝编造答案（证据冲突 / 置信度不足）</div>
    `;
  } else {
    banner.className = "verdict-banner verified";
    banner.innerHTML = `
      <div class="verdict-kicker">VERIFIED MULTI-HOP ANSWER · 正向证据链已通过核验</div>
      <div class="verdict-main">${res.answer_name || "--"}</div>
    `;
  }

  document.getElementById("m-contrastive").textContent = res.contrastive_margin.toFixed(3);
  document.getElementById("m-risk").textContent = `${(res.hallucination_risk * 100).toFixed(1)}%`;
  document.getElementById("m-algo").textContent = res.best_path ? res.best_path.source_algo : "Abstained";
  document.getElementById("explanation-text").textContent = res.explanation;

  const chainEl = document.getElementById("evidence-chain");
  chainEl.innerHTML = "";
  if (res.best_path && res.best_path.edges.length > 0) {
    res.best_path.edges.forEach((e, idx) => {
      const div = document.createElement("div");
      div.className = `hop-card ${e.is_distractor ? "bad" : ""}`;
      div.innerHTML = `
        <div class="hop-head">
          <span>Hop ${idx + 1}: ${e.source_name} → ${e.target_name}</span>
          <span class="hop-rel">${e.relation} · conf=${e.confidence}</span>
        </div>
        <div class="hop-ev">${e.evidence}</div>
      `;
      chainEl.appendChild(div);
    });
  } else {
    chainEl.innerHTML = `<div class="hop-card bad"><div class="hop-head"><span>阻断诊断</span><span class="hop-rel">Contrastive Guard</span></div><div class="hop-ev">${res.conflict_detail || res.abstain_reason}</div></div>`;
  }

  const calEl = document.getElementById("calibration-box");
  if (res.calibration_diagnostics && res.calibration_diagnostics.length > 0) {
    calEl.innerHTML = res.calibration_diagnostics
      .slice(0, 3)
      .map(
        (c) => `
      <div class="cal-item">
        <div style="display:flex;justify-content:space-between;font-weight:700;">
          <span>${c.name}（长尾实体）</span>
          <span style="color:#047857;">+${(c.alignment_gain * 100).toFixed(1)}% 对齐增益</span>
        </div>
        <div class="cal-bar-row">
          <span style="width:42px;">校准前</span>
          <div class="cal-bar"><div class="cal-fill-raw" style="width:${Math.max(5, c.raw_alignment * 100)}%"></div></div>
          <span style="width:36px;text-align:right;">${c.raw_alignment.toFixed(2)}</span>
        </div>
        <div class="cal-bar-row">
          <span style="width:42px;">校准后</span>
          <div class="cal-bar"><div class="cal-fill-new" style="width:${Math.max(5, c.calibrated_alignment * 100)}%"></div></div>
          <span style="width:36px;text-align:right;font-weight:700;color:#0f766e;">${c.calibrated_alignment.toFixed(2)}</span>
        </div>
      </div>`
      )
      .join("");
  } else {
    calEl.innerHTML = `<span class="muted">当前推理链未涉及长尾低资源实体（所有节点均为高资源基类实体）。</span>`;
  }

  renderSubgraphSVG(res);
}

async function runReasoning(compareAll = false) {
  const question = document.getElementById("question-input").value.trim();
  if (!question) return;
  const mode = document.getElementById("mode-select").value;
  const targetType = document.getElementById("target-type-select").value || null;
  const startEntity = activePreset && activePreset.question === question ? activePreset.start_entity : null;

  const btnRun = document.getElementById("btn-run");
  const btnCmp = document.getElementById("btn-compare");
  btnRun.disabled = true;
  btnCmp.disabled = true;

  try {
    const data = await fetchJSON("/api/reason", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode, start_entity: startEntity, target_type: targetType, compare_all: compareAll }),
    });

    const cmpBox = document.getElementById("compare-box");
    if (compareAll && data.comparison) {
      renderResultPanel(data.primary);
      cmpBox.classList.remove("hidden");
      const tbody = document.querySelector("#compare-table tbody");
      tbody.innerHTML = data.comparison
        .map(
          (r) => `
        <tr>
          <td><strong>${r.mode.toUpperCase()}</strong></td>
          <td>${r.abstained ? '<span class="tag-block">拒答/拦截</span>' : '<span class="tag-ok">输出答案</span>'}</td>
          <td>${r.answer_name || "（已阻断幻觉）"}</td>
          <td>${r.best_path ? r.best_path.hops : "-"}</td>
          <td>${r.contrastive_margin.toFixed(3)}</td>
          <td>${r.latency_ms} ms</td>
        </tr>`
        )
        .join("");
    } else {
      cmpBox.classList.add("hidden");
      renderResultPanel(data);
    }
  } finally {
    btnRun.disabled = false;
    btnCmp.disabled = false;
  }
}

function renderGAChart(gaData) {
  if (!gaData || !gaData.history || gaData.history.length === 0) return;
  document.getElementById("ga-best-fit").textContent = `Best Fit: ${gaData.best_fitness}`;

  const pGrid = document.getElementById("ga-params-grid");
  pGrid.innerHTML = Object.entries(gaData.best_params)
    .map(
      ([k, v]) => `
    <div class="param-tile">
      <div class="param-name">${k}</div>
      <div class="param-val">${Number(v).toFixed(3)}</div>
      <div class="param-desc">${PARAM_META[k] || k}</div>
    </div>`
    )
    .join("");

  const tbody = document.querySelector("#ga-log-table tbody");
  tbody.innerHTML = gaData.history
    .map(
      (h) => `
    <tr>
      <td>第 ${h.generation} 代</td>
      <td><strong>${h.best_fitness.toFixed(2)}</strong></td>
      <td>${h.mean_fitness.toFixed(2)}</td>
      <td>${h.best_hits_at_1.toFixed(1)}%</td>
      <td>${h.best_hallucination_rate.toFixed(1)}%</td>
    </tr>`
    )
    .join("");

  const hist = gaData.history;
  const svg = document.getElementById("ga-chart-svg");
  const W = 680, H = 340, pad = { l: 55, r: 24, t: 28, b: 44 };
  const allVals = hist.flatMap((h) => [h.best_fitness, h.mean_fitness, h.worst_fitness]);
  const yMin = Math.floor(Math.min(...allVals) - 3);
  const yMax = Math.ceil(Math.max(...allVals) + 2);
  const xScale = (g) => pad.l + ((g - 1) / Math.max(1, hist.length - 1)) * (W - pad.l - pad.r);
  const yScale = (v) => H - pad.b - ((v - yMin) / Math.max(1, yMax - yMin)) * (H - pad.t - pad.b);

  const linePath = (key) =>
    hist.map((h, i) => `${i === 0 ? "M" : "L"} ${xScale(h.generation).toFixed(1)} ${yScale(h[key]).toFixed(1)}`).join(" ");

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const val = yMin + ((yMax - yMin) * i) / 4;
    const y = yScale(val);
    grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>`;
    grid += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(0)}</text>`;
  }

  svg.innerHTML = `
    ${grid}
    <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#94a3b8"/>
    <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#94a3b8"/>
    <path d="${linePath("worst_fitness")}" fill="none" stroke="#cbd5e1" stroke-width="1.8" stroke-dasharray="4 3"/>
    <path d="${linePath("mean_fitness")}" fill="none" stroke="#2563eb" stroke-width="2.2"/>
    <path d="${linePath("best_fitness")}" fill="none" stroke="#0f766e" stroke-width="3"/>
    ${hist.map((h) => `<circle cx="${xScale(h.generation)}" cy="${yScale(h.best_fitness)}" r="3.5" fill="#0f766e"/>`).join("")}
    <text x="${W / 2}" y="${H - 10}" text-anchor="middle" font-size="12" fill="#334155">遗传算法进化代数 (Generation)</text>
    <text x="16" y="${H / 2}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90 16 ${H / 2})">联合适应度 (Fitness)</text>
    <g transform="translate(${W - 260}, 12)">
      <line x1="0" y1="6" x2="18" y2="6" stroke="#0f766e" stroke-width="3"/><text x="23" y="10" font-size="11" fill="#0f172a">全局最优</text>
      <line x1="82" y1="6" x2="100" y2="6" stroke="#2563eb" stroke-width="2.2"/><text x="105" y="10" font-size="11" fill="#0f172a">种群均值</text>
      <line x1="164" y1="6" x2="182" y2="6" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 3"/><text x="187" y="10" font-size="11" fill="#64748b">种群最差</text>
    </g>
  `;
}

function renderBenchmark(benchData, sensitivityData) {
  if (!benchData || !benchData.methods) return;
  document.getElementById("bench-meta").textContent = `${benchData.split.toUpperCase()} Split · ${benchData.num_queries} 题`;

  const tbody = document.querySelector("#bench-table tbody");
  tbody.innerHTML = benchData.methods
    .map(
      (m, idx) => `
    <tr class="${idx === benchData.methods.length - 1 ? "highlight" : ""}">
      <td>${m.model}</td>
      <td>${m.hits_at_1.toFixed(1)}</td>
      <td>${m.hits_at_3.toFixed(1)}</td>
      <td>${m.path_f1.toFixed(1)}</td>
      <td>${m.tail_hits_at_1.toFixed(1)}</td>
      <td style="color:${m.hallucination_rate <= 5 ? '#047857' : '#b91c1c'};font-weight:700;">${m.hallucination_rate.toFixed(1)}</td>
      <td>${m.abstention_f1.toFixed(1)}</td>
      <td>${m.avg_latency_ms.toFixed(2)}</td>
    </tr>`
    )
    .join("");

  // Grouped Bar Chart (Hits@1, Tail Hits@1, Hallucination Rate)
  const svg = document.getElementById("ablation-chart-svg");
  const W = 640, H = 310, pad = { l: 46, r: 18, t: 30, b: 64 };
  const ms = benchData.methods;
  const gW = (W - pad.l - pad.r) / ms.length;
  const yS = (v) => H - pad.b - (v / 100) * (H - pad.t - pad.b);

  let bars = "";
  for (let v = 0; v <= 100; v += 25) {
    const y = yS(v);
    bars += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>`;
    bars += `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${v}%</text>`;
  }

  ms.forEach((m, i) => {
    const cx = pad.l + i * gW + gW / 2;
    const bw = 15;
    const vals = [
      { v: m.hits_at_1, c: "#0f766e" },
      { v: m.tail_hits_at_1, c: "#2563eb" },
      { v: m.hallucination_rate, c: "#dc2626" },
    ];
    vals.forEach((item, j) => {
      const x = cx - 24 + j * (bw + 2);
      const y = yS(item.v);
      const h = H - pad.b - y;
      bars += `<rect x="${x}" y="${y}" width="${bw}" height="${Math.max(1, h)}" rx="3" fill="${item.c}"/>`;
    });
    const shortName = m.model.replace(" (Ours)", "").replace(" Baseline", "").replace("Hybrid + Few-Shot Cal", "Hybrid+Cal");
    bars += `<text x="${cx}" y="${H - pad.b + 16}" text-anchor="middle" font-size="10" fill="#334155">${shortName}</text>`;
  });

  svg.innerHTML = `
    ${bars}
    <g transform="translate(175, 8)">
      <rect x="0" y="0" width="11" height="11" rx="2" fill="#0f766e"/><text x="15" y="10" font-size="11" fill="#0f172a">Hits@1 ↑</text>
      <rect x="85" y="0" width="11" height="11" rx="2" fill="#2563eb"/><text x="100" y="10" font-size="11" fill="#0f172a">长尾 Tail Hits@1 ↑</text>
      <rect x="215" y="0" width="11" height="11" rx="2" fill="#dc2626"/><text x="230" y="10" font-size="11" fill="#0f172a">幻觉率 ↓</text>
    </g>
  `;

  // Calibration Sensitivity Chart
  if (sensitivityData && sensitivityData.length > 0) {
    const sSvg = document.getElementById("sensitivity-chart-svg");
    const xS = (i) => pad.l + (i / Math.max(1, sensitivityData.length - 1)) * (W - pad.l - pad.r - 12);
    const pNo = sensitivityData.map((d, i) => `${i === 0 ? "M" : "L"} ${xS(i)} ${yS(d.tail_hits1_without_cal)}`).join(" ");
    const pYes = sensitivityData.map((d, i) => `${i === 0 ? "M" : "L"} ${xS(i)} ${yS(d.tail_hits1_with_cal)}`).join(" ");

    let sGrid = "";
    for (let v = 0; v <= 100; v += 25) {
      const y = yS(v);
      sGrid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>`;
      sGrid += `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${v}%</text>`;
    }
    const xTicks = sensitivityData
      .map((d, i) => `<text x="${xS(i)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="11" fill="#334155">σ=${d.tail_noise_std.toFixed(2)}</text>`)
      .join("");
    const dots = sensitivityData
      .map(
        (d, i) => `
      <circle cx="${xS(i)}" cy="${yS(d.tail_hits1_without_cal)}" r="4" fill="#94a3b8"/>
      <circle cx="${xS(i)}" cy="${yS(d.tail_hits1_with_cal)}" r="4.5" fill="#0f766e"/>
      <text x="${xS(i)}" y="${yS(d.tail_hits1_with_cal) - 8}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f766e">${d.tail_hits1_with_cal.toFixed(0)}%</text>
    `
      )
      .join("");

    sSvg.innerHTML = `
      ${sGrid}
      <path d="${pNo}" fill="none" stroke="#94a3b8" stroke-width="2.4" stroke-dasharray="5 4"/>
      <path d="${pYes}" fill="none" stroke="#0f766e" stroke-width="3"/>
      ${dots}
      ${xTicks}
      <text x="${W / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" fill="#334155">长尾小样本实体特征漂移噪声强度 (σ)</text>
      <g transform="translate(180, 8)">
        <line x1="0" y1="6" x2="18" y2="6" stroke="#0f766e" stroke-width="3"/><text x="23" y="10" font-size="11" fill="#0f172a">启用特征分布校准 (Ours)</text>
        <line x1="175" y1="6" x2="193" y2="6" stroke="#94a3b8" stroke-width="2.4" stroke-dasharray="5 4"/><text x="198" y="10" font-size="11" fill="#64748b">无校准基线</text>
      </g>
    `;
  }
}

async function init() {
  setupTabs();
  const [health, graph, results] = await Promise.all([
    fetchJSON("/api/health"),
    fetchJSON("/api/graph"),
    fetchJSON("/api/results"),
  ]);

  graphData = graph;
  savedResults = results;

  document.getElementById("stat-entities").textContent = `实体: ${health.entities}`;
  document.getElementById("stat-edges").textContent = `关系边: ${health.edges}`;
  document.getElementById("stat-tail").textContent = `长尾实体: ${health.tail_entities}`;

  renderPresets(graph.presets);

  if (results && results.ga_optimization) {
    renderGAChart(results.ga_optimization);
  }
  if (results && results.test_benchmark) {
    renderBenchmark(results.test_benchmark, results.calibration_sensitivity);
  }

  document.getElementById("btn-run").addEventListener("click", () => runReasoning(false));
  document.getElementById("btn-compare").addEventListener("click", () => runReasoning(true));

  document.getElementById("btn-run-ga").addEventListener("click", async (e) => {
    e.target.disabled = true;
    e.target.textContent = "进化优化中...";
    try {
      const out = await fetchJSON("/api/ga-optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pop_size: 12, generations: 15 }),
      });
      renderGAChart(out);
    } finally {
      e.target.disabled = false;
      e.target.textContent = "实时重跑 GA 进化（15代）";
    }
  });

  document.getElementById("btn-run-bench").addEventListener("click", async (e) => {
    e.target.disabled = true;
    e.target.textContent = "评测运行中...";
    try {
      const out = await fetchJSON("/api/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ split: "test" }),
      });
      renderBenchmark(out, savedResults?.calibration_sensitivity);
    } finally {
      e.target.disabled = false;
      e.target.textContent = "实时重跑测试集评测";
    }
  });

  // Auto-run first curated 4-hop tail scenario on initial load
  if (graph.presets && graph.presets.length > 0) {
    activePreset = graph.presets[0];
    document.getElementById("question-input").value = activePreset.question;
    document.getElementById("target-type-select").value = activePreset.target_type || "";
    await runReasoning(false);
  }
}

init().catch((err) => console.error("Init error:", err));
