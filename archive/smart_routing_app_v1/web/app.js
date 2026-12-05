// NeuroRoute — interface web
const $ = id => document.getElementById(id);
const COLORS = { static: "#94a3b8", reactive: "#f59e0b", ann: "#60a5fa", rl: "#34d399" };
const SHORT = { static: "Statique", reactive: "Réactif", ann: "ANN seul", rl: "ANN + RL" };

const api = {
  get: u => fetch(u).then(r => r.json()),
  post: (u, b) => fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b || {}) }).then(r => r.json()),
};

let NET = null, STATE = null, STATUS = null;
let clickMode = "route", routeA = null, routeB = null, ROUTES = null, hiddenRoutes = new Set();

// ---------------------------------------------------------------- onglets
document.querySelectorAll(".tab").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tabpane").forEach(p => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "compare") renderCompare();
  if (b.dataset.tab === "train") renderTraining();
  if (b.dataset.tab === "live") resizeMap();
});

// ---------------------------------------------------------------- carte
const cv = $("map");
let view = { s: 1, ox: 0, oy: 0 };

function resizeMap() {
  const dpr = window.devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  if (!NET) return;
  const pad = 60, W = cv.clientWidth, H = cv.clientHeight;
  const s = Math.min((W - 2 * pad) / NET.width, (H - 2 * pad - 30) / NET.height);
  view = { s, ox: (W - NET.width * s) / 2, oy: (H - NET.height * s) / 2 + 18, dpr };
  draw();
}
window.addEventListener("resize", resizeMap);
const P = (x, y) => [view.ox + x * view.s, view.oy + y * view.s];

function densColor(d) {
  const stops = [[0, [34, 197, 94]], [0.25, [234, 179, 8]], [0.45, [249, 115, 22]], [0.65, [239, 68, 68]], [0.9, [127, 29, 29]]];
  d = Math.max(0, Math.min(0.9, d));
  for (let i = 1; i < stops.length; i++) {
    if (d <= stops[i][0]) {
      const [a, ca] = stops[i - 1], [b, cb] = stops[i], t = (d - a) / (b - a);
      return `rgb(${ca.map((c, k) => Math.round(c + (cb[k] - c) * t)).join(",")})`;
    }
  }
  return "rgb(127,29,29)";
}

function edgeGeom(e) {
  const a = NET.nodes[e.from], b = NET.nodes[e.to];
  const [x1, y1] = P(a.x, a.y), [x2, y2] = P(b.x, b.y);
  const L = Math.hypot(x2 - x1, y2 - y1), dx = (x2 - x1) / L, dy = (y2 - y1) / L;
  const off = 3.2 + e.lanes;               // côté droit de la chaussée
  const nx = -dy * off, ny = dx * off, sh = 9;
  return [x1 + nx + dx * sh, y1 + ny + dy * sh, x2 + nx - dx * sh, y2 + ny - dy * sh];
}

function draw() {
  if (!NET) return;
  const ctx = cv.getContext("2d");
  ctx.setTransform(view.dpr || 1, 0, 0, view.dpr || 1, 0, 0);
  const W = cv.clientWidth, H = cv.clientHeight;
  ctx.clearRect(0, 0, W, H);

  // rivière
  const [, ry1] = P(0, NET.river[0]), [, ry2] = P(0, NET.river[1]);
  const g = ctx.createLinearGradient(0, ry1, 0, ry2);
  g.addColorStop(0, "#0c2a44"); g.addColorStop(0.5, "#103a5c"); g.addColorStop(1, "#0c2a44");
  ctx.fillStyle = g; ctx.fillRect(0, ry1 + 10, W, ry2 - ry1 - 20);
  ctx.fillStyle = "#2b5d85"; ctx.font = "italic 12px Segoe UI"; ctx.textAlign = "left";
  ctx.fillText("Rivière", 14, (ry1 + ry2) / 2 + 4);

  // centre-ville
  const cx = NET.cbd.map(i => NET.nodes[i].x), cy = NET.cbd.map(i => NET.nodes[i].y);
  const [bx1, by1] = P(Math.min(...cx), Math.min(...cy)), [bx2, by2] = P(Math.max(...cx), Math.max(...cy));
  ctx.fillStyle = "rgba(34,211,238,0.06)"; ctx.strokeStyle = "rgba(34,211,238,0.25)"; ctx.setLineDash([5, 5]);
  ctx.fillRect(bx1 - 22, by1 - 22, bx2 - bx1 + 44, by2 - by1 + 44);
  ctx.strokeRect(bx1 - 22, by1 - 22, bx2 - bx1 + 44, by2 - by1 + 44); ctx.setLineDash([]);
  ctx.fillStyle = "rgba(34,211,238,0.7)"; ctx.font = "600 11px Segoe UI";
  ctx.fillText("CENTRE-VILLE", bx1 - 18, by2 + 36);
  ctx.fillStyle = "#4b5d72"; ctx.fillText("QUARTIERS NORD (résidentiel)", P(0, 0)[0], P(0, 0)[1] - 16);

  // routes
  const showPred = $("showPred").checked && STATE && STATE.pred_ratio;
  NET.edges.forEach(e => {
    const [x1, y1, x2, y2] = edgeGeom(e);
    let d = STATE && STATE.dens ? STATE.dens[e.id] : 0;
    if (showPred) d = Math.min(0.9, (STATE.pred_ratio[e.id] - 1) / 4);
    ctx.strokeStyle = STATE && STATE.dens ? densColor(d) : (e.lanes > 1 ? "#3b4a5c" : "#2a3644");
    ctx.lineWidth = e.lanes > 1 ? 5 : 3; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  });

  // itinéraires proposés
  if (ROUTES) {
    const order = ["static", "reactive", "ann", "rl"];
    order.forEach((k, idx) => {
      const r = ROUTES[k]; if (!r || hiddenRoutes.has(k) || !r.path.length) return;
      ctx.strokeStyle = COLORS[k]; ctx.lineWidth = 4; ctx.globalAlpha = 0.9; ctx.lineJoin = "round";
      const o = (idx - 1.5) * 4.5;
      ctx.beginPath();
      r.path.forEach((eid, i) => {
        const e = NET.edges[eid], a = NET.nodes[e.from], b = NET.nodes[e.to];
        const [x1, y1] = P(a.x, a.y), [x2, y2] = P(b.x, b.y);
        const L = Math.hypot(x2 - x1, y2 - y1), nx = -(y2 - y1) / L * o, ny = (x2 - x1) / L * o;
        if (i === 0) ctx.moveTo(x1 + nx, y1 + ny);
        ctx.lineTo(x2 + nx, y2 + ny);
      });
      ctx.stroke(); ctx.globalAlpha = 1;
    });
  }

  // intersections
  NET.nodes.forEach(n => {
    const [x, y] = P(n.x, n.y);
    ctx.fillStyle = "#1a2430"; ctx.strokeStyle = "#3a4757"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fill(); ctx.stroke();
  });

  // véhicules
  if (STATE && STATE.x) {
    for (let i = 0; i < STATE.x.length; i++) {
      const [x, y] = P(STATE.x[i], STATE.y[i]);
      ctx.fillStyle = STATE.c[i] ? "#22d3ee" : "rgba(203,213,225,0.75)";
      ctx.fillRect(x - 1.6, y - 1.6, 3.2, 3.2);
    }
  }

  // accidents
  if (STATE && STATE.inc) STATE.inc.forEach(eid => {
    const [x1, y1, x2, y2] = edgeGeom(NET.edges[eid]);
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    ctx.fillStyle = "#f87171"; ctx.beginPath(); ctx.moveTo(mx, my - 11); ctx.lineTo(mx - 8, my + 5); ctx.lineTo(mx + 8, my + 5); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#1b0b0b"; ctx.font = "bold 10px Segoe UI"; ctx.textAlign = "center"; ctx.fillText("!", mx, my + 3);
  });

  // marqueurs A / B
  [[routeA, "A", "#22d3ee"], [routeB, "B", "#f472b6"]].forEach(([nid, l, c]) => {
    if (nid == null) return;
    const n = NET.nodes[nid], [x, y] = P(n.x, n.y);
    ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x, y - 14, 10, 0, 7); ctx.fill();
    ctx.beginPath(); ctx.moveTo(x - 6, y - 9); ctx.lineTo(x, y); ctx.lineTo(x + 6, y - 9); ctx.fill();
    ctx.fillStyle = "#0b1016"; ctx.font = "bold 12px Segoe UI"; ctx.textAlign = "center"; ctx.fillText(l, x, y - 10);
  });
  ctx.textAlign = "left";
}

cv.addEventListener("click", ev => {
  if (!NET) return;
  const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  if (clickMode === "route") {
    let best = null, bd = 18;
    NET.nodes.forEach(n => { const [x, y] = P(n.x, n.y), d = Math.hypot(x - mx, y - my); if (d < bd) { bd = d; best = n.id; } });
    if (best == null) return;
    if (routeA == null || routeB != null) { routeA = best; routeB = null; ROUTES = null; showRouteHint(); }
    else if (best !== routeA) { routeB = best; fetchRoutes(); }
    draw();
  } else {
    let best = null, bd = 10;
    NET.edges.forEach(e => {
      const [x1, y1, x2, y2] = edgeGeom(e), dx = x2 - x1, dy = y2 - y1;
      const t = Math.max(0, Math.min(1, ((mx - x1) * dx + (my - y1) * dy) / (dx * dx + dy * dy)));
      const d = Math.hypot(x1 + t * dx - mx, y1 + t * dy - my);
      if (d < bd) { bd = d; best = e.id; }
    });
    if (best == null) return;
    api.post("/api/live/incident", { edge: best, duration: 600 }).then(r => { if (!r.ok) alert(r.error); });
  }
});

function showRouteHint() {
  $("routeBox").innerHTML = `<p class="hint">Départ <b>A</b> sélectionné. Cliquez maintenant l'arrivée <b>B</b>.</p>`;
}

function fetchRoutes() {
  if (routeA == null || routeB == null) return;
  api.post("/api/route", { origin: routeA, dest: routeB }).then(r => { ROUTES = r; renderRoutes(); draw(); });
}

function renderRoutes() {
  if (!ROUTES) return;
  const order = ["static", "reactive", "ann", "rl"].filter(k => ROUTES[k]);
  const pathKey = k => ROUTES[k].path.join(",");
  $("routeBox").innerHTML = order.map(k => {
    const r = ROUTES[k];
    const same = order.filter(o => o !== k && pathKey(o) === pathKey(k)).map(o => SHORT[o]);
    const bridge = r.path.find(e => NET.edges[e].bridge);
    const bname = bridge != null ? ["pont ouest", "pont central", "pont est"][[1, 3, 5].indexOf(NET.nodes[NET.edges[bridge].from].x / 250)] || "pont" : "pas de pont";
    return `<div class="route ${hiddenRoutes.has(k) ? "off" : ""}" style="--c:${COLORS[k]}" data-k="${k}">
      <span class="eta">${Math.round(r.eta_pred / 6) / 10} min</span>
      <div class="t">${r.label}</div>
      <div class="m"><span>${(r.length / 1000).toFixed(2)} km</span><span>${bname}</span>
      <span>actuel : ${Math.round(r.eta_now)} s</span>${same.length ? `<span>= ${same.join(", ")}</span>` : ""}</div></div>`;
  }).join("") + `<p class="hint">Durée estimée avec le trafic <b>prédit</b> par l'ANN (« actuel » = trafic à l'instant). Cliquez une carte pour masquer/afficher l'itinéraire.</p>`;
  document.querySelectorAll(".route").forEach(d => d.onclick = () => {
    const k = d.dataset.k; hiddenRoutes.has(k) ? hiddenRoutes.delete(k) : hiddenRoutes.add(k);
    renderRoutes(); draw();
  });
}

// ---------------------------------------------------------------- contrôles live
$("modeRoute").onclick = () => setMode("route");
$("modeInc").onclick = () => setMode("inc");
function setMode(m) {
  clickMode = m;
  $("modeRoute").classList.toggle("active", m === "route");
  $("modeInc").classList.toggle("active", m === "inc");
  $("modeHint").textContent = m === "route" ? "Cliquez une intersection de départ puis d'arrivée."
    : "Cliquez un tronçon pour y provoquer un accident pendant 10 min (simulation en cours).";
}
[["scale", "scaleVal", v => (+v).toFixed(2)], ["pen", "penVal", v => Math.round(v * 100) + " %"], ["speed", "speedVal", v => "×" + v]]
  .forEach(([i, o, f]) => { const el = $(i); const u = () => $(o).textContent = f(el.value); el.oninput = u; u(); });
$("speed").onchange = () => api.post("/api/live/control", { speed: +$("speed").value });
$("btnStart").onclick = () => api.post("/api/live/start", {
  method: $("method").value, scale: +$("scale").value, penetration: +$("pen").value, seed: +$("seed").value, speed: +$("speed").value,
}).then(r => { if (r.ok === false || r.error) alert(r.error); });
$("btnPause").onclick = () => {
  const paused = STATE && !STATE.running;
  api.post("/api/live/control", { action: paused ? "resume" : "pause" });
};
$("btnStop").onclick = () => api.post("/api/live/control", { action: "stop" });
$("showPred").onchange = draw;

const fmtClock = t => { const h = 7 + Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = Math.floor(t % 60); return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`; };

let lastRouteRefresh = 0;
async function pollLive() {
  try {
    STATE = await api.get("/api/live/state");
    $("clock").textContent = STATE.method ? fmtClock(STATE.t) : "--:--";
    $("methodBadge").innerHTML = STATE.method
      ? `<span style="color:${COLORS[STATE.method]}">●</span> ${STATE.label} ${STATE.done ? "— terminé" : STATE.running ? "" : "— en pause"}`
      : "Aucune simulation — choisissez une méthode puis « Lancer »";
    $("btnPause").textContent = STATE.method && !STATE.running ? "▶ Reprendre" : "❚❚ Pause";
    if (STATE.speed && document.activeElement !== $("speed") && +$("speed").value !== STATE.speed) {
      $("speed").value = STATE.speed; $("speedVal").textContent = "×" + STATE.speed;
    }
    $("kActive").textContent = STATE.active ?? "–";
    $("kArrived").textContent = STATE.method ? `${STATE.arrived}/${STATE.total}` : "–";
    $("kTT").textContent = STATE.mean_tt != null ? Math.round(STATE.mean_tt) : "–";
    $("kTele").textContent = STATE.teleports ?? "–";
    if (STATE.series && STATE.series.t.length > 1) {
      Charts.line($("liveChart"), [
        { name: "véhicules en circulation", color: "#22d3ee", x: STATE.series.t.map(t => t / 60), y: STATE.series.active },
        { name: "tronçons congestionnés ×20", color: "#f87171", x: STATE.series.t.map(t => t / 60), y: STATE.series.congested.map(v => v * 20) },
      ], { xfmt: v => (Math.round(v * 10) / 10) + "'" });
    }
    if (ROUTES && STATE.running && Date.now() - lastRouteRefresh > 3000) { lastRouteRefresh = Date.now(); fetchRoutes(); }
    draw();
  } catch (e) { /* serveur indisponible */ }
  setTimeout(pollLive, STATE && STATE.running ? 120 : 500);
}

// ---------------------------------------------------------------- statut / entraînement
async function pollStatus() {
  try {
    STATUS = await api.get("/api/status");
    const chip = $("modelChip");
    chip.className = "chip " + (STATUS.models_ready ? "ok" : "warn");
    chip.textContent = STATUS.models_ready ? "Modèles ANN + RL prêts" : "Modèles non entraînés";
    const sel = $("method");
    if (!sel.options.length || sel.dataset.ready !== String(STATUS.models_ready)) {
      const cur = sel.value;
      sel.innerHTML = STATUS.methods.map(m => {
        const dis = !STATUS.models_ready && (m.key === "ann" || m.key === "rl");
        return `<option value="${m.key}" ${dis ? "disabled" : ""}>${m.label}${dis ? " — à entraîner" : ""}</option>`;
      }).join("");
      sel.value = cur && !sel.querySelector(`option[value=${cur}]`).disabled ? cur : (STATUS.models_ready ? "rl" : "reactive");
      sel.dataset.ready = String(STATUS.models_ready);
    }
    const tj = STATUS.train_job;
    $("btnTrain").disabled = tj.running;
    if (tj.events.length) {
      const last = tj.events[tj.events.length - 1];
      const stages = { data: 0, ann: 1, rl: 2, done: 3 };
      const pct = last.stage === "done" ? 100 : (stages[last.stage] * 100 + last.pct) / 3;
      $("tProg").style.width = pct + "%";
      $("tMsg").textContent = tj.error ? "Erreur : " + tj.error : last.msg;
    }
    if (tj.running && document.querySelector("#tab-train.active")) renderTraining();
    if (wasTraining && !tj.running) renderTraining();
    wasTraining = tj.running;
    const cj = STATUS.compare_job;
    $("btnCompare").disabled = cj.running;
    $("cProg").style.width = (cj.running ? cj.progress : (cmpCache ? 100 : 0)) + "%";
    $("cMsg").textContent = cj.error ? "Erreur : " + cj.error : cj.running ? cj.msg : "";
    if (wasComparing && !cj.running) { cmpCache = null; renderCompare(); }
    wasComparing = cj.running;
  } catch (e) { }
  setTimeout(pollStatus, 1000);
}
let wasTraining = false, wasComparing = false;

$("btnTrain").onclick = () => api.post("/api/train", { data_runs: +$("tRuns").value, ann_epochs: +$("tEpochs").value, rl_episodes: +$("tEps").value })
  .then(r => { if (!r.ok) alert(r.error); });

function renderTraining() {
  if (!STATUS) return;
  const tj = STATUS.train_job;
  let annH = [], rlH = [];
  if (tj.events.length) {
    annH = tj.events.filter(e => e.ann).map(e => e.ann);
    rlH = tj.events.filter(e => e.rl).map(e => e.rl);
  }
  if (!annH.length && STATUS.training_log) { annH = STATUS.training_log.ann_history || []; rlH = STATUS.training_log.rl_history || []; }
  if (annH.length) Charts.line($("chLoss"), [
    { name: "perte entraînement", color: "#22d3ee", x: annH.map(e => e.epoch), y: annH.map(e => e.train_loss) },
    { name: "perte validation", color: "#f472b6", x: annH.map(e => e.epoch), y: annH.map(e => e.val_loss) },
  ], { ylabel: "MSE (log temps)", xfmt: v => Math.round(v) });
  if (rlH.length) Charts.line($("chRL"), [
    { name: "validation : temps moyen (s)", color: "#34d399", x: rlH.map(e => e.episode), y: rlH.map(e => e.val_mean_tt), points: true },
    { name: "épisode d'entraînement : véhicules guidés (s)", color: "#60a5fa", x: rlH.map(e => e.episode), y: rlH.map(e => e.train_mean_tt), dash: [4, 4] },
  ], { ylabel: "secondes", ymin: 0, xfmt: v => Math.round(v) });
  const rep = STATUS.ann_report;
  if (rep && rep.mae_ann) {
    Charts.grouped($("chMae"), rep.horizons_s.map(h => "+" + h + " s"), [
      { name: "ANN", color: "#60a5fa", values: rep.mae_ann },
      { name: "Persistance (trafic inchangé)", color: "#94a3b8", values: rep.mae_persistence },
    ]);
    const gain = rep.mae_ann.map((v, i) => 100 * (1 - v / rep.mae_persistence[i]));
    $("annStats").innerHTML = `R² ANN : ${rep.r2_ann.map(v => v.toFixed(2)).join(" · ")}` +
      (rep.r2_persistence ? `<br>R² persistance : ${rep.r2_persistence.map(v => v.toFixed(2)).join(" · ")}` : "") +
      `<br>Erreur ANN vs persistance (négatif = ANN meilleur) : ${gain.map(v => (v >= 0 ? "−" : "+") + Math.abs(v).toFixed(0) + " %").join(" · ")}`;
    const s = rep.sample;
    if (s) Charts.line($("chSample"), [
      { name: "réel", color: "#e6edf3", x: s.t.map(t => t / 60), y: s.true },
      { name: "prédit par l'ANN", color: "#60a5fa", x: s.t.map(t => t / 60), y: s.pred },
      { name: "persistance", color: "#94a3b8", x: s.t.map(t => t / 60), y: s.persist, dash: [4, 4], width: 1.5 },
    ], { ylabel: "temps de parcours (s)", xfmt: v => Math.round(v) + "'" });
  }
}

// ---------------------------------------------------------------- comparaison
let cmpCache = null;
$("btnCompare").onclick = () => api.post("/api/compare", {
  scale: +$("cScale").value, penetration: +$("cPen").value, seed: +$("cSeed").value, incidents: $("cInc").checked,
}).then(r => { if (!r.ok) alert(r.error); else { $("cmpResults").hidden = true; $("cmpEmpty").hidden = false; $("cmpEmpty").textContent = "Simulation des 4 méthodes en cours…"; } });

async function renderCompare() {
  if (!cmpCache) cmpCache = await api.get("/api/compare/result");
  const res = cmpCache && cmpCache.results;
  if (!res || !Object.keys(res).length) return;
  $("cmpEmpty").hidden = true; $("cmpResults").hidden = false;
  const keys = ["static", "reactive", "ann", "rl"].filter(k => res[k]);
  Charts.bars($("chTT"), keys.map(k => ({ label: SHORT[k], value: res[k].metrics.all.mean_tt, color: COLORS[k] })), { vfmt: v => Math.round(v) + " s" });
  const ser = (k, f) => ({ name: SHORT[k], color: COLORS[k], x: res[k].series.t.map(t => t / 60), y: res[k].series[f] });
  Charts.line($("chActive"), keys.map(k => ser(k, "active")), { xfmt: v => Math.round(v) + "'", ylabel: "véhicules" });
  Charts.line($("chSpeed"), keys.map(k => ser(k, "speed")), { xfmt: v => Math.round(v) + "'", ymin: 0, ymax: 1, ylabel: "vitesse / vitesse libre" });

  if (res.rl) {
    const rl = res.rl.metrics.all.mean_tt;
    $("gains").innerHTML = keys.filter(k => k !== "rl").map(k => {
      const g = 100 * (1 - rl / res[k].metrics.all.mean_tt);
      return `<div class="gain"><span>vs ${res[k].label}</span><b class="${g < 0 ? "neg" : ""}">${g >= 0 ? "−" : "+"}${Math.abs(g).toFixed(1)} %</b></div>`;
    }).join("") + `<p class="hint">Réduction du temps de trajet moyen de l'ensemble des véhicules (connectés + trafic de fond) — demande ×${cmpCache.params.scale}, ${Math.round(cmpCache.params.penetration * 100)} % de véhicules connectés.</p>`;
  } else $("gains").innerHTML = `<p class="hint">Entraînez les modèles pour inclure l'approche ANN + RL.</p>`;

  const rows = [
    ["Temps moyen (s)", k => res[k].metrics.all.mean_tt, "min"],
    ["Temps médian (s)", k => res[k].metrics.all.median_tt, "min"],
    ["95e percentile (s)", k => res[k].metrics.all.p95_tt, "min"],
    ["Retard moyen vs trajet libre (s)", k => res[k].metrics.all.mean_delay, "min"],
    ["Temps moyen véhicules connectés (s)", k => res[k].metrics.controlled.mean_tt, "min"],
    ["Temps moyen trafic de fond (s)", k => res[k].metrics.background.mean_tt, "min"],
    ["Véhicules·heures totaux", k => res[k].metrics.network.total_veh_hours, "min"],
    ["Blocages (téléportations)", k => res[k].metrics.network.teleports, "min"],
    ["Indice de Gini de la charge (↓ = mieux réparti)", k => res[k].metrics.network.gini_load, "min"],
    ["Vitesse moyenne relative", k => res[k].metrics.network.mean_speed_ratio, "max"],
  ];
  $("cmpTable").innerHTML = `<table><tr><th>Indicateur</th>${keys.map(k => `<th><span class="sw" style="background:${COLORS[k]}"></span>${SHORT[k]}</th>`).join("")}</tr>` +
    rows.map(([n, f, best]) => {
      const vals = keys.map(f), b = best === "min" ? Math.min(...vals) : Math.max(...vals);
      return `<tr><td>${n}</td>${vals.map(v => `<td class="${v === b ? "best" : ""}">${v == null ? "–" : v < 2 ? v.toFixed(3) : v.toFixed(1)}</td>`).join("")}</tr>`;
    }).join("") + `</table>`;
}

// ---------------------------------------------------------------- init
(async function init() {
  NET = await api.get("/api/network");
  resizeMap();
  pollStatus();
  pollLive();
})();
