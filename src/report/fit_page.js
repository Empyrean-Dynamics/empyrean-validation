// Section 1.3 of the report: the table's switch and keys, and the plot of residuals over time.
// The data is a small inline object (tools, why a tool has no fit, the sidecar's descriptor); the
// residuals themselves are a sidecar file, fetched when the plot is first needed.
// PURE_BEGIN
// The plot's decisions, as plain functions of their inputs (the tests run them under node).
// The window: with unseen data, from the cut back by 1100 days or 1.5 times the unseen span,
// whichever is longer, never before the first date; without, the whole arc, at most 20 years.
// null where the object has no date at all.
function fitPlotWindow(o) {
  if (o.lo === null || o.lo === undefined || o.hi === null || o.hi === undefined) return null;
  const lo = o.cut !== null && o.cut !== undefined ? Math.max(o.lo, o.cut - Math.max(1100, 1.5 * (o.hi - o.cut))) : Math.max(o.lo, o.hi - 7305);
  // One night alone gets a week of axis around it, not five copies of its date.
  if (o.hi - lo < 7) { const m = (lo + o.hi) / 2; return { lo: m - 3.5, hi: m + 3.5 }; }
  return { lo: lo, hi: o.hi };
}
// The labels of the scale on the first row: every dashed line that is drawn (1 and 10 arcsec,
// where below the top of the scale) and the top itself, moved up where it would sit on a line's.
function fitScaleLabels(top, Y) {
  const lines = [1, 10].filter((v) => v < top), out = lines.map((v) => ({ v: v, dy: 4 }));
  let dy = 4;
  if (lines.length) { const g = Y(top) - Y(lines[lines.length - 1]); if (g < 10) dy -= 10 - g; }
  out.push({ v: top, dy: dy });
  return out;
}
// How a row with nothing to draw reads: `n` hatched (a fit that ran and failed), `u` outlined
// (not scored, or not run), with its one reason.
function fitBand(why, tool, empty) {
  const w = why && why[tool];
  return w ? { kind: w[0], reason: w[1] } : { kind: 'u', reason: empty };
}
// PURE_END
(function () {
  const holder = document.getElementById('fit-page-data');
  if (!holder) return;
  const D = JSON.parse(holder.textContent);
  const $ = (i) => document.getElementById(i);
  const css = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const day = (d) => new Date(Date.UTC(2000, 0, 1) + d * 864e5).toISOString().slice(0, 10);
  const label = (t) => D.tools.find((x) => x.id === t)?.label || t;
  const sv = $('fit-strips'), sel = $('fit-obj'), tip = $('fit-tip');
  let series = null, loading = null, hit = [];

  // The switch between the fit data and the unseen data.
  document.querySelectorAll('#fit-table .seg button').forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll('#fit-table .seg button').forEach((q) => q.setAttribute('aria-pressed', q === b));
      for (const k of ['fit', 'unseen']) $('fit-mx-' + k).hidden = k !== b.dataset.k;
    };
  });

  // The table is one tab stop: arrows move between its rows; Enter or a click opens the object.
  D.objects.forEach((o) => sel.add(new Option(o, o)));
  sel.value = D.objects.includes('67P') ? '67P' : D.objects[0];
  sel.onchange = () => ensure().then(draw);
  const open = (name) => {
    sel.value = name;
    ensure().then(draw);
    $('fit-plot').scrollIntoView({ behavior: 'smooth', block: 'start' });
  };
  document.querySelectorAll('#fit-table .mx').forEach((t) => {
    t.querySelectorAll('tr[data-o]').forEach((r) => {
      r.onclick = () => open(r.dataset.o);
      r.onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); open(r.dataset.o); } };
    });
    t.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
      const R = [...t.querySelectorAll('tr[data-o]')], i = R.indexOf(document.activeElement);
      e.preventDefault();
      R[Math.max(0, Math.min(R.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))].focus();
    });
  });

  // The sidecar: verified against its descriptor, fetched once, when the plot is first needed.
  const fail = (why) => {
    series = null;
    sv.style.height = '0';
    sv.innerHTML = '';
    let n = $('fit-plot-note');
    if (!n) { n = document.createElement('div'); n.id = 'fit-plot-note'; n.className = 'fp-note'; n.setAttribute('role', 'alert'); sv.parentNode.insertBefore(n, sv); }
    n.textContent = 'Residuals over time not loaded: ' + D.sidecar.file + ', ' + why;
  };
  function ensure() {
    if (series) return Promise.resolve();
    if (loading) return loading;
    const d = D.sidecar;
    loading = fetch(d.file).then(async (resp) => {
      if (!resp.ok) throw new Error('HTTP ' + resp.status + (resp.statusText ? ' ' + resp.statusText : ''));
      const bytes = new Uint8Array(await resp.arrayBuffer());
      if (bytes.length !== d.bytes) throw new Error('byte length ' + bytes.length + ', expected ' + d.bytes + ', so it belongs to a different run');
      if (typeof fnv1a32 === 'function' && fnv1a32(bytes) !== d.hash) throw new Error('hash mismatch, so it belongs to a different run');
      const parsed = JSON.parse(new TextDecoder('utf-8').decode(bytes));
      series = parsed.objects;
      if (parsed.schema !== 2 || parsed.unit !== 'mas') throw new Error('an unknown layout');
      const n = $('fit-plot-note'); if (n) n.remove();
    }).catch((e) => {
      loading = null;
      fail(location.protocol === 'file:' ? 'a browser will not fetch it from disk, serve the folder over HTTP' : String(e && e.message || e));
    });
    return loading;
  }

  // The plot: two columns (RA cos Dec, Dec), one row per tool, an asinh scale with lines at 1 and
  // 10 arcsec, triangles beyond the scale, lines broken at gaps over 30 days, empyrean's line
  // behind every tool's, the unseen part shaded.
  const asinh = (v) => Math.asinh(v / 0.3);
  // The points of an object by tool, [day, ra, dec, set, station index] in arcsec, from the columns.
  function points(o) {
    if (o.pts) return o.pts;
    o.pts = {};
    for (const t in o.t) {
      const r = o.t[t].ra, d = o.t[t].dec, P = [];
      for (let i = 0; i < o.d.length; i++) if (r[i] !== null) P.push([o.d[i], r[i] / 1000, d[i] / 1000, o.z[i], o.s[i]]);
      o.pts[t] = P;
    }
    return o.pts;
  }
  function draw() {
    const o = series && series[sel.value];
    if (!o) return;
    const win = fitPlotWindow(o), lo = win ? win.lo : 0;
    const all = points(o), T = {};
    for (const t in all) T[t] = all[t].filter((p) => p[0] >= lo);
    const s = Object.assign({}, o, { t: T, lo: lo, hi: win ? win.hi : 1 });
    const W = Math.max(640, sv.clientWidth), L = 92, G = 52, RH = 50, TOP = 34, PW = (W - L - G) / 2;
    const H = TOP + D.tools.length * RH + 24;
    let n = 0, c = 0;
    const top = [1, 3, 10, 30].find((m) => {
      n = 0; c = 0;
      for (const t in s.t) for (const p of s.t[t]) { n++; if (Math.max(Math.abs(p[1]), Math.abs(p[2])) > m) c++; }
      return c / n < 0.01;
    }) || 30;
    const h2 = RH / 2 - 5, why = D.why[sel.value] || {};
    const X = (v, k) => L + k * (PW + G) + (v - s.lo) / Math.max(1, s.hi - s.lo) * PW;
    const Y = (v) => Math.max(-1, Math.min(1, asinh(v) / asinh(top))) * h2;
    let h = ''; hit = [];
    const line = (P, k, y0, col, w, o) => {
      let d = '';
      [0, 1].forEach((z) => {
        const Q = P.filter((p) => p[3] === z), kk = Math.max(3, Math.min(15, Math.floor(Q.length / 12) | 1));
        Q.forEach((q, j) => {
          const a = Q.slice(Math.max(0, j - (kk >> 1)), j + (kk >> 1) + 1).filter((p) => Math.abs(p[0] - q[0]) < 30).map((p) => p[1 + k]).sort((m, nn) => m - nn);
          d += (j && q[0] - Q[j - 1][0] < 30 ? 'L' : 'M') + X(q[0], k).toFixed(1) + ' ' + (y0 - Y(a[a.length >> 1])).toFixed(1);
        });
      });
      return '<path d="' + d + '" fill="none" stroke="' + col + '" stroke-width="' + w + '" opacity="' + o + '" stroke-linejoin="round" stroke-linecap="round"/>';
    };
    ['RA cos Dec', 'Dec'].forEach((name, k) => {
      h += '<text x="' + (L + k * (PW + G)) + '" y="12" class="h">' + name + '</text>';
      if (s.cut != null) h += '<text x="' + (X(s.cut, k) - 6) + '" y="' + (TOP - 10) + '" text-anchor="end" class="s">fit</text><text x="' + (X(s.cut, k) + 4) + '" y="' + (TOP - 10) + '" class="s">unseen</text>';
    });
    D.tools.forEach((tool, i) => {
      const t = tool.id, y0 = TOP + i * RH + RH / 2 - 3, me = t === 'empyrean', P = s.t[t];
      h += '<text x="0" y="' + (y0 + 4) + '" class="' + (me ? 'm' : 't') + '">' + tool.label + '</text>';
      [0, 1].forEach((k) => {
        const x0 = L + k * (PW + G);
        if (!P || !P.length) {
          const b = fitBand(why, t, D.empty);
          h += b.kind === 'n'
            ? '<g><rect x="' + x0 + '" y="' + (y0 - 7) + '" width="' + PW + '" height="14" fill="url(#fit-ht)"/><title>' + tool.label + ': ' + b.reason + '</title></g>'
            : '<g><rect x="' + (x0 + 0.5) + '" y="' + (y0 - 6.5) + '" width="' + (PW - 1) + '" height="13" fill="none" stroke="' + css('--ed-border') + '"/><title>' + tool.label + ': ' + b.reason + '</title></g>';
          return;
        }
        h += '<rect x="' + x0 + '" y="' + (y0 - h2 - 1) + '" width="' + PW + '" height="' + (2 * h2 + 2) + '" fill="' + css('--ed-surface') + '"/>';
        if (s.cut != null) h += '<rect x="' + X(s.cut, k) + '" y="' + (y0 - h2 - 1) + '" width="' + (x0 + PW - X(s.cut, k)) + '" height="' + (2 * h2 + 2) + '" fill="' + css('--ed-accent') + '" opacity=".13"/>';
        h += '<line x1="' + x0 + '" x2="' + (x0 + PW) + '" y1="' + y0 + '" y2="' + y0 + '" stroke="' + css('--ed-chart-axis') + '"/>';
        [1, 10].filter((v) => v < top).forEach((v) => [v, -v].forEach((q) => { h += '<line x1="' + x0 + '" x2="' + (x0 + PW) + '" y1="' + (y0 - Y(q)) + '" y2="' + (y0 - Y(q)) + '" stroke="' + css('--ed-chart-axis') + '" stroke-width=".6" stroke-dasharray="2 4"/>'; }));
        if (i === 0) fitScaleLabels(top, Y).forEach((q) => { h += '<text x="' + (x0 - 5) + '" y="' + (y0 - Y(q.v) + q.dy) + '" text-anchor="end" class="s">' + q.v + '\u2033</text>'; });
        P.forEach((p) => {
          const v = p[1 + k], px = X(p[0], k), py = y0 - Y(v), o = Math.abs(v) > top;
          h += o
            ? '<path d="M' + (px - 3) + ' ' + (py + (v > 0 ? 3 : -3)) + 'h6l-3 ' + (v > 0 ? -6 : 6) + 'z" fill="' + (me ? css('--ed-accent') : css('--ed-text-primary')) + '"/>'
            : '<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="1.5" fill="' + (me ? css('--ed-accent') : css('--ed-text-secondary')) + '" opacity=".25"/>';
          hit.push([px, py, t, p, k]);
        });
        if (!me && s.t.empyrean) h += line(s.t.empyrean, k, y0, css('--ed-accent'), 1.5, 0.75);
        h += line(P, k, y0, me ? css('--ed-accent') : css('--ed-text-primary'), 2, 1);
      });
    });
    if (win) [0, 1].forEach((k) => {
      const nt = Math.max(2, Math.floor(PW / 90)), yr = (s.hi - s.lo) > 800;
      for (let j = 0; j < nt; j++) {
        let d = s.lo + (j + 0.5) * (s.hi - s.lo) / nt;
        if (yr) d = (Date.UTC(+day(d).slice(0, 4), 0, 1) - Date.UTC(2000, 0, 1)) / 864e5;
        if (d < s.lo) continue;
        h += '<text x="' + X(d, k) + '" y="' + (H - 6) + '" text-anchor="middle" class="s">' + (yr ? day(d).slice(0, 4) : day(d).slice(0, s.hi - s.lo > 60 ? 7 : 10)) + '</text>';
      }
    });
    sv.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    sv.style.height = H + 'px';
    sv.innerHTML = '<defs><pattern id="fit-ht" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="1.2" height="6" fill="' + css('--ed-text-secondary') + '" opacity=".5"/></pattern></defs><style>text{font:12px \'DM Sans\',sans-serif;fill:' + css('--ed-text-secondary') + '}.h{font-weight:600;fill:' + css('--ed-text-primary') + '}.t{fill:' + css('--ed-text-primary') + '}.m{fill:' + css('--ed-accent') + ';font-weight:600}.s{font:11px \'JetBrains Mono\',monospace}</style>' + h;
  }
  sv.onmousemove = (e) => {
    const r = sv.getBoundingClientRect(), x = (e.clientX - r.left) * (sv.viewBox.baseVal.width / r.width), y = e.clientY - r.top;
    let b = null, m = 120;
    for (const q of hit) { const d = (q[0] - x) ** 2 + (q[1] - y) ** 2; if (d < m) { m = d; b = q; } }
    if (!b) { tip.style.display = 'none'; return; }
    tip.style.display = 'block';
    tip.style.left = Math.min(innerWidth - 330, e.clientX + 12) + 'px';
    tip.style.top = e.clientY + 12 + 'px';
    tip.textContent = label(b[2]) + ' \u00b7 ' + day(b[3][0]) + ' \u00b7 ' + series[sel.value].st[b[3][4]] + ' \u00b7 ' + (b[4] ? 'Dec' : 'RA cos Dec') + ' ' + b[3][1 + b[4]].toFixed(3) + '\u2033';
  };
  sv.onmouseleave = () => { tip.style.display = 'none'; };

  // Load the sidecar when the plot is first near the screen; redraw on resize and on a theme change.
  const redraw = () => { if (series) draw(); };
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); ensure().then(draw); } }, { rootMargin: '600px 0px' });
    io.observe($('fit-plot'));
  } else {
    ensure().then(draw);
  }
  let raf = 0;
  addEventListener('resize', () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(redraw); });
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(redraw);
})();
