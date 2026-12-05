// Mini bibliothèque de graphiques sur <canvas> (aucune dépendance externe, fonctionne hors ligne).
const Charts = (() => {
  const C = { grid: "#1f2a36", axis: "#3a4757", text: "#8b9bb0", fg: "#e6edf3" };

  function setup(cv) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = "11px Segoe UI, system-ui, sans-serif";
    ctx.textAlign = "left"; ctx.textBaseline = "alphabetic"; ctx.setLineDash([]);
    return { ctx, w, h };
  }

  function nice(lo, hi, n = 5) {
    if (!isFinite(lo) || !isFinite(hi)) return { lo: 0, hi: 1, step: 0.2 };
    if (hi === lo) { hi = lo + 1; }
    const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * p).find(s => s >= raw) || raw;
    return { lo: Math.floor(lo / step) * step, hi: Math.ceil(hi / step) * step, step };
  }

  const fmt = v => Math.abs(v) >= 1000 ? (v / 1000).toFixed(1) + "k" : (Math.abs(v) < 10 && v % 1 ? v.toFixed(2) : String(Math.round(v * 10) / 10));

  function legend(ctx, items, x, y, maxW) {
    let cx = x;
    items.forEach(it => {
      const tw = ctx.measureText(it.name).width;
      if (cx + tw + 22 > x + maxW) { cx = x; y += 16; }
      ctx.fillStyle = it.color; ctx.fillRect(cx, y - 7, 10, 3);
      ctx.fillStyle = C.text; ctx.fillText(it.name, cx + 14, y - 2);
      cx += tw + 28;
    });
    return y;
  }

  function line(cv, series, o = {}) {
    const { ctx, w, h } = setup(cv);
    const ly = legend(ctx, series, 46, 14, w - 56);
    const pad = { l: 46, r: 12, t: ly + 12, b: 26 };
    let xs = [], ys = [];
    series.forEach(s => { xs = xs.concat(s.x); ys = ys.concat(s.y.filter(v => v != null)); });
    if (!xs.length) return;
    const xr = { lo: Math.min(...xs), hi: Math.max(...xs) };
    const yr = nice(o.ymin != null ? o.ymin : Math.min(...ys), o.ymax != null ? o.ymax : Math.max(...ys));
    const X = v => pad.l + (v - xr.lo) / ((xr.hi - xr.lo) || 1) * (w - pad.l - pad.r);
    const Y = v => h - pad.b - (v - yr.lo) / ((yr.hi - yr.lo) || 1) * (h - pad.t - pad.b);
    ctx.strokeStyle = C.grid; ctx.fillStyle = C.text; ctx.lineWidth = 1;
    for (let v = yr.lo; v <= yr.hi + 1e-9; v += yr.step) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText((o.yfmt || fmt)(v), pad.l - 6, Y(v) + 4);
    }
    ctx.textAlign = "center";
    const nx = 6;
    for (let i = 0; i <= nx; i++) {
      const v = xr.lo + (xr.hi - xr.lo) * i / nx;
      ctx.fillText((o.xfmt || fmt)(v), X(v), h - 8);
    }
    series.forEach(s => {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []);
      ctx.beginPath(); let started = false;
      s.x.forEach((xv, i) => {
        const yv = s.y[i]; if (yv == null) return;
        if (!started) { ctx.moveTo(X(xv), Y(yv)); started = true; } else ctx.lineTo(X(xv), Y(yv));
      });
      ctx.stroke(); ctx.setLineDash([]);
      if (s.points) { ctx.fillStyle = s.color; s.x.forEach((xv, i) => { if (s.y[i] != null) { ctx.beginPath(); ctx.arc(X(xv), Y(s.y[i]), 3, 0, 7); ctx.fill(); } }); }
    });
    if (o.ylabel) { ctx.save(); ctx.fillStyle = C.text; ctx.translate(11, (pad.t + h - pad.b) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText(o.ylabel, 0, 0); ctx.restore(); }
  }

  function bars(cv, items, o = {}) {
    const { ctx, w, h } = setup(cv);
    const pad = { l: 46, r: 12, t: 16, b: 48 };
    const yr = nice(0, Math.max(...items.map(i => i.value || 0)) * 1.12);
    const Y = v => h - pad.b - (v - yr.lo) / (yr.hi - yr.lo) * (h - pad.t - pad.b);
    ctx.strokeStyle = C.grid; ctx.fillStyle = C.text;
    for (let v = yr.lo; v <= yr.hi + 1e-9; v += yr.step) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(fmt(v), pad.l - 6, Y(v) + 4);
    }
    const bw = (w - pad.l - pad.r) / items.length;
    items.forEach((it, i) => {
      const x = pad.l + i * bw + bw * 0.18, ww = bw * 0.64;
      ctx.fillStyle = it.color;
      const y0 = Y(it.value || 0);
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y0, ww, Y(0) - y0, [5, 5, 0, 0]) : ctx.rect(x, y0, ww, Y(0) - y0); ctx.fill();
      ctx.fillStyle = C.fg; ctx.textAlign = "center"; ctx.font = "600 12px Segoe UI, sans-serif";
      ctx.fillText((o.vfmt || fmt)(it.value), x + ww / 2, y0 - 5);
      ctx.font = "11px Segoe UI, sans-serif"; ctx.fillStyle = C.text;
      wrap(ctx, it.label, x + ww / 2, h - pad.b + 14, bw - 6);
    });
  }

  function grouped(cv, cats, groups, o = {}) {
    const { ctx, w, h } = setup(cv);
    const ly = legend(ctx, groups, 46, 14, w - 56);
    const pad = { l: 46, r: 12, t: ly + 12, b: 26 };
    const all = groups.flatMap(g => g.values);
    const yr = nice(0, Math.max(...all) * 1.1);
    const Y = v => h - pad.b - (v - yr.lo) / (yr.hi - yr.lo) * (h - pad.t - pad.b);
    ctx.strokeStyle = C.grid; ctx.fillStyle = C.text;
    for (let v = yr.lo; v <= yr.hi + 1e-9; v += yr.step) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(fmt(v), pad.l - 6, Y(v) + 4);
    }
    const cw = (w - pad.l - pad.r) / cats.length, bw = cw * 0.7 / groups.length;
    cats.forEach((c, i) => {
      groups.forEach((g, j) => {
        const x = pad.l + i * cw + cw * 0.15 + j * bw;
        ctx.fillStyle = g.color; ctx.fillRect(x, Y(g.values[i]), bw - 2, Y(0) - Y(g.values[i]));
      });
      ctx.fillStyle = C.text; ctx.textAlign = "center"; ctx.fillText(c, pad.l + i * cw + cw / 2, h - 8);
    });
  }

  function wrap(ctx, text, x, y, maxW) {
    const words = String(text).split(" "); let lineS = "", yy = y;
    words.forEach(wd => {
      const t = lineS ? lineS + " " + wd : wd;
      if (ctx.measureText(t).width > maxW && lineS) { ctx.fillText(lineS, x, yy); lineS = wd; yy += 13; }
      else lineS = t;
    });
    ctx.fillText(lineS, x, yy);
  }

  return { line, bars, grouped };
})();
