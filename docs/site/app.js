/* camlog project page: draws every chart from window.CAMLOG_DATA (data.js = data.json, built by
   scripts/build_site.py). Vanilla JS and inline SVG, no library, no network request, so it works from file://.
   Colours come from CSS custom properties (style.css), so the light/dark switch needs no redraw.
   Accessibility: every chart has a table view, marks that carry a value are keyboard-focusable with the same
   tooltip as on hover, and identity never rests on colour alone (labels, legends). */
(() => {
  "use strict";
  const D = window.CAMLOG_DATA;
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";

  // ------------------------------------------------------------ small helpers
  function s(tag, attrs, parent, text) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v !== undefined && v !== null) el.setAttribute(k, v);
    if (text !== undefined) el.textContent = text;
    if (parent) parent.appendChild(el);
    return el;
  }
  function h(tag, attrs, children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "text") el.textContent = v;
      else if (k === "html") el.innerHTML = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of [].concat(children || [])) if (c != null) el.append(c);
    return el;
  }
  const f3 = (v) => (v == null ? "n/a" : v.toFixed(3));
  const sf3 = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3);
  const ci = (v) => `${f3(v[0])} [${f3(v[1])}, ${f3(v[2])}]`;
  const sci = (d, lo, hi) => `${sf3(d)} [${sf3(lo)}, ${sf3(hi)}]`;
  const pct = (v) => `${Math.round(v * 100)} %`;
  const pval = (p) => (p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(3)}`);
  const name = (id) => (D.names[id] || id);
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  const width = (el) => Math.max(240, Math.floor(el.clientWidth));

  function niceTicks(lo, hi, target) {
    const span = hi - lo;
    const raw = span / Math.max(1, target);
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => st >= raw) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function niceMax(v) {
    const t = niceTicks(0, v, 4);
    const step = t[1] - t[0];
    return Math.ceil(v / step - 1e-9) * step;
  }

  // shared tooltip: hover and keyboard focus show the same text
  const tip = $("tip");
  function placeTip(x, y) {
    const r = tip.getBoundingClientRect();
    const left = Math.min(window.innerWidth - r.width - 8, Math.max(8, x + 12));
    const top = y - r.height - 12 < 8 ? y + 16 : y - r.height - 12;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  }
  function showTip(text, x, y) {
    tip.textContent = "";
    text.split("\n").forEach((line, i) => tip.append(i ? h("br") : "", line));
    tip.hidden = false;
    placeTip(x, y);
  }
  const hideTip = () => { tip.hidden = true; };
  function bindTip(node, text, onActivate) {
    node.addEventListener("pointerenter", (e) => showTip(text, e.clientX, e.clientY));
    node.addEventListener("pointermove", (e) => placeTip(e.clientX, e.clientY));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", () => {
      const r = node.getBoundingClientRect();
      showTip(text, r.left + r.width / 2, r.top);
    });
    node.addEventListener("blur", hideTip);
    if (onActivate) {
      node.addEventListener("click", onActivate);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onActivate(); }
      });
    }
  }
  window.addEventListener("scroll", hideTip, { passive: true });

  function table(head, rows, caption) {
    return h("table", {}, [
      caption ? h("caption", { class: "sr-only", text: caption }) : null,
      h("thead", {}, h("tr", {}, head.map((c, i) => h("th", { scope: "col", text: c, style: i ? null : "text-align:left" })))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => (i ? h("td", { text: c }) : h("th", { scope: "row", text: c })))))),
    ]);
  }
  function fill(id, node) { const el = $(id); el.textContent = ""; el.append(node); }

  // a rounded data end, square at the baseline (bars grow from x0)
  function barPath(x0, x1, y, hgt, r) {
    const rr = Math.min(r, Math.abs(x1 - x0) / 2, hgt / 2);
    if (x1 - x0 < 0.5) return `M${x0},${y}h0.5v${hgt}h-0.5z`;
    return `M${x0},${y}H${x1 - rr}Q${x1},${y} ${x1},${y + rr}V${y + hgt - rr}Q${x1},${y + hgt} ${x1 - rr},${y + hgt}H${x0}Z`;
  }

  // ------------------------------------------------------------ generic row chart (bars or dots with CI whiskers)
  // rows: {label, value (text), est, lo, hi, cls, mark: "bar"|"dot", hollow, selected, tip, onActivate, group}
  function rowChart(container, rows, opt) {
    container.textContent = "";
    const W = width(container);
    const narrow = W < 520;
    const rowH = narrow ? 50 : 36;
    const top = opt.refs && opt.refs.length ? 22 : 6;
    let y = top;
    const layout = rows.map((r) => {
      if (r.group) { const g = { r, y }; y += 24; return g; }
      const g = { r, y }; y += rowH; return g;
    });
    const H = y + 26;
    const svgEl = s("svg", { width: W, height: H, role: "img", "aria-label": opt.aria }, container);
    const [d0, d1] = opt.domain;
    const x = lin(d0, d1, 4, W - 8);
    for (const t of niceTicks(d0, d1, narrow ? 4 : 6)) {
      s("line", { class: "grid", x1: x(t), x2: x(t), y1: top - 4, y2: H - 22 }, svgEl);
      s("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, svgEl, opt.tickFmt ? opt.tickFmt(t) : String(t));
    }
    if (d0 < 0 && d1 > 0) s("line", { class: "zero", x1: x(0), x2: x(0), y1: top - 4, y2: H - 22 }, svgEl);
    (opt.refs || []).forEach((ref, i) => {
      s("line", { class: "axis", x1: x(ref.x), x2: x(ref.x), y1: 14 + 14 * i, y2: H - 22 }, svgEl);
      const anchor = x(ref.x) > W * 0.6 ? "end" : "start";
      s("text", { x: x(ref.x) + (anchor === "end" ? -4 : 4), y: 11 + 14 * i, "text-anchor": anchor }, svgEl, ref.label);
    });
    for (const { r, y: ry } of layout) {
      if (r.group) { s("text", { x: 4, y: ry + 16, class: "strong" }, svgEl, r.group); continue; }
      if (r.selected) s("rect", { class: "sel-row", x: 0, y: ry, width: W, height: rowH - 4, rx: 6 }, svgEl);
      s("text", { x: 6, y: ry + 14, class: r.selected ? "strong" : "ink" }, svgEl, r.label);
      if (narrow) s("text", { x: 6, y: ry + 28 }, svgEl, r.value);
      else s("text", { x: W - 8, y: ry + 14, "text-anchor": "end" }, svgEl, r.value);
      const my = ry + (narrow ? 38 : 25);
      const g = s("g", { class: r.cls }, svgEl);
      if (r.mark === "bar") s("path", { d: barPath(x(Math.max(d0, 0)), x(r.est), my - 6, 12, 4) }, g);
      if (r.lo != null) {
        const w = s("g", { class: "whisker" }, svgEl);
        s("line", { x1: x(r.lo), x2: x(r.hi), y1: my, y2: my }, w);
        s("line", { x1: x(r.lo), x2: x(r.lo), y1: my - 4, y2: my + 4 }, w);
        s("line", { x1: x(r.hi), x2: x(r.hi), y1: my - 4, y2: my + 4 }, w);
      }
      if (r.mark === "dot") {
        s("circle", { cx: x(r.est), cy: my, r: 5, class: "dot", style: r.hollow ? "fill: var(--surface); stroke: currentColor" : null }, g);
        if (r.hollow) g.setAttribute("style", `color: var(--fg)`);
      }
      const hit = s("rect", { class: "hit", x: 0, y: ry, width: W, height: rowH - 4, tabindex: 0, "data-key": r.key,
        role: r.onActivate ? "button" : "img", "aria-label": `${r.label}: ${r.value}`,
        "aria-pressed": r.onActivate ? String(!!r.selected) : null }, svgEl);
      bindTip(hit, r.tip || `${r.label}\n${r.value}`, r.onActivate);
    }
    return svgEl;
  }

  // ------------------------------------------------------------ theme toggle
  function initTheme() {
    const btn = $("theme-toggle");
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const effective = () => document.documentElement.dataset.theme || (mq.matches ? "dark" : "light");
    const sun = '<circle cx="12" cy="12" r="4.5" fill="currentColor"/><g stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/></g>';
    const moon = '<path d="M12 3a9 9 0 1 0 9 9A7 7 0 0 1 12 3z" fill="currentColor"/>';
    const sync = () => {
      const dark = effective() === "dark";
      btn.querySelector("svg").innerHTML = dark ? sun : moon;
      btn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
      btn.title = btn.getAttribute("aria-label");
    };
    btn.hidden = false;
    btn.addEventListener("click", () => {
      const next = effective() === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("camlog-theme", next); } catch (e) { /* storage unavailable (private mode) */ }
      sync();
    });
    mq.addEventListener("change", sync);
    sync();
  }

  // ------------------------------------------------------------ 1. transfer curves
  const curveState = { on: null, others: false };
  function drawCurves() {
    const C = D.curves;
    if (!curveState.on) curveState.on = new Set(C.shown);
    const legend = $("curves-legend");
    legend.textContent = "";
    C.shown.forEach((cid, i) => {
      const chip = h("button", { type: "button", class: "chip", "aria-pressed": String(curveState.on.has(cid)),
        onclick: () => { curveState.on.has(cid) ? curveState.on.delete(cid) : curveState.on.add(cid); drawCurves(); } },
      [h("span", { class: "key", style: `background: var(--s${i + 1})` }), C.curves[cid].name]);
      legend.append(chip);
    });
    const nOther = Object.keys(C.curves).length - C.shown.length;
    legend.append(h("button", { type: "button", class: "chip", "aria-pressed": String(curveState.others),
      onclick: () => { curveState.others = !curveState.others; drawCurves(); } },
    [h("span", { class: "key", style: "background: var(--axis)" }), `${nOther} other curves`]));

    const box = $("curves-chart");
    box.textContent = "";
    const W = width(box);
    const H = Math.round(Math.min(360, Math.max(240, W * 0.62)));
    const m = { l: 44, r: 10, t: 10, b: 40 };
    const x = lin(C.stops[0], C.stops[C.stops.length - 1], m.l, W - m.r);
    const y = lin(0, 1023, H - m.b, m.t);
    const svgEl = s("svg", { width: W, height: H, role: "img",
      "aria-label": "Line chart: 10-bit code value against scene exposure in stops from 18 % grey for the selected Log curves. The table view lists each curve's black, grey and clip code values." }, box);
    for (const t of [0, 256, 512, 768, 1023]) {
      s("line", { class: "grid", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, svgEl);
      s("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, svgEl, String(t));
    }
    for (const t of niceTicks(C.stops[0], C.stops[C.stops.length - 1], W < 420 ? 4 : 8)) {
      s("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle" }, svgEl, t > 0 ? `+${t}` : String(t));
    }
    s("line", { class: "axis", x1: x(0), x2: x(0), y1: m.t, y2: H - m.b }, svgEl);
    s("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svgEl, "exposure, stops from 18 % grey");
    s("text", { x: x(0) + 4, y: m.t + 10 }, svgEl, "grey");
    const path = (code) => code.map((v, i) => `${i ? "L" : "M"}${x(C.stops[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");
    if (curveState.others) {
      for (const [cid, cv] of Object.entries(C.curves)) {
        if (!C.shown.includes(cid)) s("path", { class: "line", d: path(cv.code), style: "stroke: var(--axis); stroke-width: 1.2" }, svgEl);
      }
    }
    C.shown.forEach((cid, i) => {
      if (curveState.on.has(cid)) s("path", { class: `line c${i + 1}`, d: path(C.curves[cid].code), style: "fill:none" }, svgEl);
    });
    // crosshair (pointer + arrow keys)
    const cross = s("g", { visibility: "hidden" }, svgEl);
    const vline = s("line", { class: "axis", y1: m.t, y2: H - m.b }, cross);
    const dots = C.shown.map((cid, i) => s("circle", { r: 4, class: `dot c${i + 1}` }, cross));
    const hit = s("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, tabindex: 0,
      role: "img", "aria-label": "Curve readout: use the left and right arrow keys to move along exposure" }, svgEl);
    let idx = C.stops.indexOf(0);
    const show = (i, cx, cy) => {
      idx = Math.max(0, Math.min(C.stops.length - 1, i));
      const st = C.stops[idx];
      vline.setAttribute("x1", x(st)); vline.setAttribute("x2", x(st));
      const lines = [`${st > 0 ? "+" : ""}${st} stops`];
      C.shown.forEach((cid, k) => {
        const on = curveState.on.has(cid);
        dots[k].setAttribute("visibility", on ? "visible" : "hidden");
        if (!on) return;
        const v = C.curves[cid].code[idx];
        dots[k].setAttribute("cx", x(st)); dots[k].setAttribute("cy", y(v));
        lines.push(`${C.curves[cid].name}: ${Math.round(v)}`);
      });
      cross.setAttribute("visibility", "visible");
      showTip(lines.join("\n"), cx, cy);
    };
    const nearest = (px) => {
      let best = 0;
      C.stops.forEach((st, i) => { if (Math.abs(x(st) - px) < Math.abs(x(C.stops[best]) - px)) best = i; });
      return best;
    };
    hit.addEventListener("pointermove", (e) => {
      const r = svgEl.getBoundingClientRect();
      show(nearest(e.clientX - r.left), e.clientX, e.clientY);
    });
    const off = () => { cross.setAttribute("visibility", "hidden"); hideTip(); };
    hit.addEventListener("pointerleave", off);
    hit.addEventListener("blur", off);
    const keyShow = () => { const r = svgEl.getBoundingClientRect(); show(idx, r.left + x(C.stops[idx]), r.top + m.t + 20); };
    hit.addEventListener("focus", keyShow);
    hit.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        idx += e.key === "ArrowRight" ? 1 : -1;
        keyShow();
      }
    });
    // note and table view, numbers from the data
    const all = Object.values(C.curves);
    const near95 = all.filter((c) => Math.abs(c.black - 95) <= 1).length;
    const greys = all.map((c) => c.grey18);
    $("curves-note").textContent = `Sampled from the official formulas (cameralogbench.curves.encode), held flat above each curve's sensor clip. ${near95} of ${all.length} curves put zero light at code value 94–96; mid-grey lands between ${Math.min(...greys)} and ${Math.max(...greys)}. Hover or focus the chart and use the arrow keys for a readout.`;
    let tv = $("curves-table");
    if (!tv) {
      tv = h("details", { class: "table-view" }, [h("summary", { text: "Table view" }), h("div", { id: "curves-table" })]);
      $("curves-fig").insertBefore(tv, $("curves-note"));
      tv = $("curves-table");
    }
    fill("curves-table", table(["curve", "black (zero light)", "18 % grey", "clip"],
      Object.values(C.curves).map((c) => [c.label, String(c.black), String(c.grey18), String(c.clip)])));
  }

  // ------------------------------------------------------------ 2. results explorer
  const sysOf = {};  // model -> arm -> system id
  for (const [sid, v] of Object.entries(D.systems)) (sysOf[v.model] = sysOf[v.model] || {})[v.arm] = sid;
  const R = { split: "test", metric: "log_acc", model: "opus", arm: "expert" };
  const shortModel = { formula: "Formula", specialist: "Specialist", opus: "Opus 5.5", sol: "GPT-6.2 Sol" };
  const sysLabel = (sid) => `${shortModel[D.systems[sid].model]} · ${D.arms[D.systems[sid].arm]}`;
  const selSid = () => sysOf[R.model][R.arm];
  // compact label for dense charts (heatmap rows, pairs): arm codes as in the approach diagram
  const sysShort = (sid) => {
    const { model, arm } = D.systems[sid];
    if (model === "formula") return "Formula fit";
    if (model === "specialist") return arm === "seeds" ? "Specialist, 3 seeds" : `Specialist, ${D.arms[arm]}`;
    return `${model === "opus" ? "Opus" : "Sol"} ${arm}`;
  };

  function initFilters() {
    const seg = $("f-split");
    for (const sp of ["dev", "test"]) {
      seg.append(h("button", { type: "button", "data-split": sp, "aria-pressed": String(sp === R.split),
        onclick: () => { R.split = sp; syncFilters(); drawResults(); } },
      `${sp} (${D.splits[sp].n_clips} clips)`));
    }
    const met = $("f-metric");
    for (const [k, lab] of Object.entries(D.metrics)) met.append(h("option", { value: k, text: lab }));
    met.addEventListener("change", () => { R.metric = met.value; drawResults(); });
    $("f-model").addEventListener("change", (e) => { R.model = e.target.value; R.arm = null; syncFilters(); drawResults(); });
    $("f-arm").addEventListener("change", (e) => { R.arm = e.target.value; drawResults(); });
    $("filters").addEventListener("submit", (e) => e.preventDefault());
    syncFilters();
  }
  function syncFilters() {
    const sp = D.splits[R.split].systems;
    let note = "";
    $("f-split").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.split === R.split)));
    const ms = $("f-model");
    ms.textContent = "";
    for (const [m, info] of Object.entries(D.models)) {
      const has = Object.values(sysOf[m]).some((sid) => sp[sid]);
      ms.append(h("option", { value: m, disabled: !has, text: info.label + (has ? "" : " (dev only)") }));
    }
    if (!Object.values(sysOf[R.model]).some((sid) => sp[sid])) {
      note = `${D.models[R.model].label} has no analysed ${R.split} run; showing Claude Opus 5.5 instead.`;
      R.model = "opus"; R.arm = null;
    }
    ms.value = R.model;
    const as = $("f-arm");
    as.textContent = "";
    for (const a of D.models[R.model].arms) if (sp[sysOf[R.model][a]]) as.append(h("option", { value: a, text: D.arms[a] }));
    if (!R.arm || !sp[sysOf[R.model][R.arm]]) R.arm = as.options[as.options.length - 1].value;
    as.value = R.arm;
    $("f-metric").value = R.metric;
    $("f-status").textContent = note;
  }
  function selectSystem(sid) {
    const from = document.activeElement && document.activeElement.closest ? document.activeElement.closest(".chart") : null;
    R.model = D.systems[sid].model; R.arm = D.systems[sid].arm;
    syncFilters(); drawResults();
    if (from) {  // the chart was redrawn: put keyboard focus back on the same system
      const again = from.querySelector(`[data-key="${sid}"]`);
      if (again) again.focus();
    }
    $("f-status").textContent = `Selected: ${sysLabel(sid)}.`;
  }

  function drawResults() {
    const S = D.splits[R.split];
    const sids = Object.keys(S.systems);
    const sel = selSid();
    const met = R.metric;
    const metLab = D.metrics[met];
    // bars
    const hiMax = Math.max(...sids.map((sid) => S.systems[sid][met][2]));
    const refs = [];
    if (met === "log_acc") {
      refs.push({ x: D.reference[R.split].log_acc, label: `always ${name(D.reference[R.split].curve)}: ${f3(D.reference[R.split].log_acc)}` });
    }
    $("bars-title").textContent = `${metLab} per system, ${R.split} slice`;
    const rows = sids.map((sid) => {
      const v = S.systems[sid][met];
      return { label: sysLabel(sid), value: ci(v), est: v[0], lo: v[1], hi: v[2], mark: "bar", cls: `m-${D.systems[sid].model}`,
        selected: sid === sel, onActivate: () => selectSystem(sid), key: sid,
        tip: `${sysLabel(sid)}\n${metLab}: ${ci(v)}\n${S.systems[sid].n_calls} answered calls\nselect to inspect below` };
    });
    rowChart($("bars-chart"), rows, { domain: [0, niceMax(Math.max(hiMax, ...refs.map((r) => r.x)) * 1.05)], refs,
      aria: `${metLab} per system on the ${R.split} slice with 95 % confidence intervals; the selected system is highlighted` });
    const n = met === "notlog_recall" ? S.n_notlog : S.n_log;
    $("bars-note").textContent = `${n} ${met === "notlog_recall" ? "not-Log" : "Log"} clips of the ${R.split} slice; whiskers: 95 % clip-bootstrap CI (${S.bootstrap} resamples). Colour: formula baseline grey, specialist blue, Opus orange, Sol green. Select a row to inspect it. Source: ${S.source}.`;
    fill("bars-table", table(["system", metLab, "low", "high", "calls"],
      sids.map((sid) => { const v = S.systems[sid][met]; return [sysLabel(sid), f3(v[0]), f3(v[1]), f3(v[2]), String(S.systems[sid].n_calls)]; })));

    // paired differences
    const pairs = S.pairs.slice().sort((a, b) => ((b.a === sel || b.b === sel) - (a.a === sel || a.b === sel)));
    const ext = Math.max(...pairs.map((p) => Math.max(Math.abs(p.lo), Math.abs(p.hi))));
    const lim = niceMax(ext * 1.05);
    rowChart($("pairs-chart"), pairs.map((p) => ({
      label: `${sysShort(p.a)} − ${sysShort(p.b)}`, est: p.diff, lo: p.lo, hi: p.hi, mark: "dot",
      value: `${sci(p.diff, p.lo, p.hi)} · Holm ${pval(p.p_holm)}`, hollow: p.p_holm >= 0.05,
      cls: "pairdot", selected: p.a === sel || p.b === sel,
      tip: `${sysLabel(p.a)} minus ${sysLabel(p.b)}\nLog accuracy difference ${sci(p.diff, p.lo, p.hi)}\n${pval(p.p)} (Holm ${pval(p.p_holm)})\nonly A right: ${p.a_only} clips, only B right: ${p.b_only}`,
    })), { domain: [-lim, lim], tickFmt: (t) => (t > 0 ? `+${t}` : String(t).replace("-", "−")),
      aria: `Paired Log-accuracy differences on the ${R.split} slice with 95 % confidence intervals` });
    $("pairs-note").textContent = `Log accuracy, A minus B on the same ${S.n_log} Log clips. Filled dot: Holm-adjusted p < 0.05 over the ${S.pairs.length} tests of this slice; hollow: not significant. Pairs with the selected system are highlighted and listed first.`;
    fill("pairs-table", table(["A − B", "difference", "low", "high", "p", "Holm p", "only A right", "only B right"],
      S.pairs.map((p) => [`${sysLabel(p.a)} − ${sysLabel(p.b)}`, sf3(p.diff), sf3(p.lo), sf3(p.hi), pval(p.p), pval(p.p_holm), String(p.a_only), String(p.b_only)])));

    drawHeat(S, sids, sel);
    drawConfusion(S, sel);
  }

  // curve order: the taxonomy order of the formulas, then the non-formula options
  const curveOrder = Object.keys(D.curves.curves).concat(["not_log", "undetermined"]);
  const seqFill = (v) => `color-mix(in srgb, var(--seq-hi) ${Math.round(v * 100)}%, var(--seq-lo))`;

  function confusionCounts(sys) {
    const rows = {};
    for (const [k, n] of Object.entries(sys.confusion)) {
      const [g, p] = k.split("|");
      (rows[g] = rows[g] || {})[p] = n;
    }
    return rows;
  }

  function matrix(container, opt) {
    // opt: rows [{id,label,selected}], cols [{id,label}], cell(r,c) -> {v (0..1), text, tip} | null
    container.textContent = "";
    const W = width(container);
    const labW = opt.labW;
    const cell = Math.max(26, Math.min(44, Math.floor((W - labW - 8) / opt.cols.length)));
    const headH = 92;
    const Wsvg = labW + cell * opt.cols.length + 8;
    const Hsvg = headH + cell * opt.rows.length + 4;
    const svgEl = s("svg", { width: Wsvg, height: Hsvg, role: "img", "aria-label": opt.aria }, container);
    opt.cols.forEach((c, j) => {
      const cx = labW + j * cell + cell / 2;
      s("text", { x: cx, y: headH - 6, transform: `rotate(-50 ${cx} ${headH - 6})`, class: c.strong ? "strong" : "ink" }, svgEl, c.label);
    });
    opt.rows.forEach((r, i) => {
      const ry = headH + i * cell;
      s("text", { x: labW - 6, y: ry + cell / 2 + 4, "text-anchor": "end", class: r.selected ? "strong" : "ink" }, svgEl, r.label);
      opt.cols.forEach((c, j) => {
        const d = opt.cell(r, c);
        const x0 = labW + j * cell;
        if (!d) {
          s("rect", { x: x0 + 1, y: ry + 1, width: cell - 2, height: cell - 2, rx: 3, style: "fill: var(--soft); opacity: 0.5" }, svgEl);
          return;
        }
        s("rect", { x: x0 + 1, y: ry + 1, width: cell - 2, height: cell - 2, rx: 3, style: `fill: ${seqFill(d.v)}` }, svgEl);
        if (d.diag) s("rect", { x: x0 + 1.5, y: ry + 1.5, width: cell - 3, height: cell - 3, rx: 3, style: "fill: none; stroke: var(--fg); stroke-width: 1" }, svgEl);
        if (d.text) s("text", { x: x0 + cell / 2, y: ry + cell / 2 + 4, "text-anchor": "middle",
          style: `fill: var(${d.v > 0.5 ? "--seq-ink-hi" : "--seq-ink-lo"}); font-size: 11px` }, svgEl, d.text);
        const hit = s("rect", { class: "hit", x: x0, y: ry, width: cell, height: cell }, svgEl);
        bindTip(hit, d.tip);
      });
      if (r.selected) s("rect", { x: 1, y: ry + 0.5, width: Wsvg - 4, height: cell - 1, rx: 4, style: "fill: none; stroke: var(--accent); stroke-width: 2" }, svgEl);
      if (r.onActivate) {
        const rh = s("rect", { class: "hit", x: 0, y: ry, width: labW, height: cell, tabindex: 0, role: "button", "data-key": r.id,
          "aria-label": `Select ${r.label}`, "aria-pressed": String(!!r.selected) }, svgEl);
        bindTip(rh, `${r.label}\nselect to show its confusion matrix`, r.onActivate);
      }
    });
    return svgEl;
  }

  function scaleLegend(text) {
    return h("div", { class: "legend" }, [
      h("span", {}, [h("span", { class: "key sq", style: `background: ${seqFill(0)}; outline: 1px solid var(--line)` }), "0"]),
      h("span", {}, [h("span", { class: "key", style: `width: 80px; height: 10px; background: linear-gradient(90deg, ${seqFill(0)}, ${seqFill(1)})` })]),
      h("span", {}, [h("span", { class: "key sq", style: `background: ${seqFill(1)}` }), text]),
    ]);
  }

  function drawHeat(S, sids, sel) {
    const present = new Set();
    sids.forEach((sid) => Object.keys(S.systems[sid].per_curve).forEach((c) => present.add(c)));
    const cols = curveOrder.filter((c) => present.has(c)).map((c) => ({ id: c, label: name(c), strong: c === "not_log" }));
    const counts = Object.fromEntries(sids.map((sid) => [sid, confusionCounts(S.systems[sid])]));
    const W = width($("heat-chart"));
    matrix($("heat-chart"), {
      labW: 132, cols,
      rows: sids.map((sid) => ({ id: sid, label: sysShort(sid), selected: sid === sel, onActivate: () => selectSystem(sid) })),
      cell: (r, c) => {
        const v = S.systems[r.id].per_curve[c.id];
        if (v == null) return null;
        const row = counts[r.id][c.id] || {};
        const tot = Object.values(row).reduce((a, b) => a + b, 0);
        return { v, text: W < 520 ? null : String(Math.round(v * 100)),
          tip: `${sysLabel(r.id)}\ntrue ${name(c.id)}: recall ${pct(v)}\n${row[c.id] || 0} of ${tot} calls right` };
      },
      aria: `Heatmap of recall per true curve (columns) for every system (rows) on the ${R.split} slice; the table view lists the values`,
    });
    $("heat-chart").append(scaleLegend("100 % of the calls on that curve right"));
    $("heat-note").textContent = `Share of calls answered correctly, per true curve (${R.split} slice); cell labels are percent. Rows: view = frames only, full = + measurement tools, expert = + tools + specialist. The specialist cannot answer D-Log M, which has no published formula. Select a row label to inspect that system.`;
    fill("heat-table", table(["system"].concat(cols.map((c) => c.label)),
      sids.map((sid) => [sysLabel(sid)].concat(cols.map((c) => { const v = S.systems[sid].per_curve[c.id]; return v == null ? "" : pct(v); })))));
  }

  function drawConfusion(S, sid) {
    const sys = S.systems[sid];
    const rows = confusionCounts(sys);
    const golds = curveOrder.filter((c) => rows[c]);
    const predSet = new Set();
    Object.values(rows).forEach((r) => Object.keys(r).forEach((p) => predSet.add(p)));
    const preds = curveOrder.filter((c) => predSet.has(c)).concat([...predSet].filter((p) => !curveOrder.includes(p)));
    const tot = Object.fromEntries(golds.map((g) => [g, Object.values(rows[g]).reduce((a, b) => a + b, 0)]));
    $("conf-title").textContent = `Confusion matrix: ${sysLabel(sid)}, ${R.split} slice`;
    const W = width($("conf-chart"));
    matrix($("conf-chart"), {
      labW: W < 520 ? 92 : 120,
      rows: golds.map((g) => ({ id: g, label: name(g) })),
      cols: preds.map((p) => ({ id: p, label: name(p), strong: p === "undetermined" || p === "not_log" })),
      cell: (r, c) => {
        const n = (rows[r.id] || {})[c.id] || 0;
        const v = n / tot[r.id];
        return { v, diag: r.id === c.id, text: n ? String(n) : "",
          tip: `true ${name(r.id)}, answered ${name(c.id)}\n${n} of ${tot[r.id]} calls (${pct(v)})` };
      },
      aria: `Confusion matrix of ${sysLabel(sid)} on the ${R.split} slice: true curve in rows, answer in columns, counts in cells`,
    });
    $("conf-chart").append(scaleLegend("whole row (share of that true curve's calls)"));
    const calls = Object.values(tot).reduce((a, b) => a + b, 0);
    const top = sys.top.map(([c, k]) => `${name(c)} (${k})`).join(", ");
    $("conf-note").textContent = `${calls} calls; cells are counts, shade is the share of the row; outlined: correct. Most frequent answers on Log clips: ${top}. ${sys.rotation_consistency != null ? `Same answer under both option orders: ${pct(sys.rotation_consistency)}.` : ""}`;
    fill("conf-table", table(["true ↓ / answer →"].concat(preds.map(name)),
      golds.map((g) => [name(g)].concat(preds.map((p) => String((rows[g] || {})[p] || 0))))));
  }

  // ------------------------------------------------------------ 3. selective prediction
  const MIN_COVERAGE = 0.05;
  function drawSelective() {
    const Sel = D.selective;
    const scoreSel = $("rc-score");
    if (!scoreSel.options.length) {
      for (const [k, v] of Object.entries(Sel.risk_coverage)) scoreSel.append(h("option", { value: k, text: v.label }));
      scoreSel.addEventListener("change", drawSelective);
    }
    const rc = Sel.risk_coverage[scoreSel.value];
    // below 5 % coverage a handful of clips decide the accuracy; the table view still lists every point
    const first = rc.curve.coverage.findIndex((v) => v >= MIN_COVERAGE);
    const c = Object.fromEntries(Object.entries(rc.curve).map(([k, v]) => [k, v.slice(first)]));
    const box = $("rc-chart");
    box.textContent = "";
    const W = width(box);
    const H = Math.round(Math.min(320, Math.max(230, W * 0.6)));
    const m = { l: 40, r: 12, t: 10, b: 38 };
    const hasCI = Array.isArray(c.lo);  // only the max-softmax curve has a bootstrap band
    const ymax = niceMax(Math.max(...(hasCI ? c.hi : c.accuracy)));
    const x = lin(0, 1, m.l, W - m.r);
    const y = lin(0, ymax, H - m.b, m.t);
    const svgEl = s("svg", { width: W, height: H, role: "img",
      "aria-label": `Accuracy of the answered Log clips against coverage for the ${rc.label} score, with a 95 % confidence band` }, box);
    for (const t of niceTicks(0, ymax, 4)) {
      s("line", { class: "grid", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, svgEl);
      s("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, svgEl, String(t));
    }
    for (const t of [0, 0.25, 0.5, 0.75, 1]) s("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle" }, svgEl, pct(t));
    s("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svgEl, "coverage: share of Log clips answered");
    const band = hasCI ? c.coverage.map((cv, i) => `${i ? "L" : "M"}${x(cv)},${y(c.hi[i])}`).join("") +
      c.coverage.slice().reverse().map((cv, i) => `L${x(cv)},${y(c.lo[c.lo.length - 1 - i])}`).join("") + "Z" : "";
    if (hasCI) s("path", { class: "band c1", d: band }, svgEl);
    const full = Sel.full_coverage[0];
    s("line", { class: "axis", x1: m.l, x2: W - m.r, y1: y(full), y2: y(full) }, svgEl);
    s("text", { x: m.l + 4, y: y(full) + 14 }, svgEl, `answer all: ${f3(full)}`);  // below the line, left: clear of the curve
    s("path", { class: "line c1", d: c.coverage.map((cv, i) => `${i ? "L" : "M"}${x(cv)},${y(c.accuracy[i])}`).join("") }, svgEl);
    const dot = s("circle", { r: 4, class: "dot c1", visibility: "hidden" }, svgEl);
    const hit = s("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, tabindex: 0, role: "img",
      "aria-label": "Readout: use the arrow keys to move along coverage" }, svgEl);
    let idx = c.coverage.length - 1;
    const show = (i, cx, cy) => {
      idx = Math.max(0, Math.min(c.coverage.length - 1, i));
      dot.setAttribute("cx", x(c.coverage[idx])); dot.setAttribute("cy", y(c.accuracy[idx])); dot.setAttribute("visibility", "visible");
      showTip(`coverage ${pct(c.coverage[idx])}\naccuracy ${f3(c.accuracy[idx])}${hasCI ? ` [${f3(c.lo[idx])}, ${f3(c.hi[idx])}]` : ""}`, cx, cy);
    };
    hit.addEventListener("pointermove", (e) => {
      const r = svgEl.getBoundingClientRect();
      const cv = (e.clientX - r.left - m.l) / (W - m.l - m.r);
      let best = 0;
      c.coverage.forEach((v, i) => { if (Math.abs(v - cv) < Math.abs(c.coverage[best] - cv)) best = i; });
      show(best, e.clientX, e.clientY);
    });
    const off = () => { dot.setAttribute("visibility", "hidden"); hideTip(); };
    hit.addEventListener("pointerleave", off);
    hit.addEventListener("blur", off);
    const keyShow = () => { const r = svgEl.getBoundingClientRect(); show(idx, r.left + x(c.coverage[idx]), r.top + y(c.accuracy[idx])); };
    hit.addEventListener("focus", keyShow);
    hit.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); idx += e.key === "ArrowRight" ? 1 : -1; keyShow(); }
    });
    $("rc-note").textContent = `3-seed specialist ensemble on the ${Sel.n_test_log} Log clips of the test slice, most confident first, drawn from ${pct(MIN_COVERAGE)} coverage${hasCI ? `; band: 95 % bootstrap CI (${Sel.bootstrap} resamples)` : " (the bootstrap band is recorded for max softmax only)"}. Area under the risk-coverage curve ${ci(rc.aurc)} against ${f3(rc.aurc_random[0])} for random rejection and ${f3(rc.aurc_oracle[0])} for an oracle (lower is better).`;
    const all = rc.curve;
    const step = Math.max(1, Math.floor(all.coverage.length / 12));
    fill("rc-table", table(hasCI ? ["coverage", "accuracy", "low", "high"] : ["coverage", "accuracy"],
      all.coverage.map((cv, i) => [i, cv]).filter(([i]) => i % step === 0 || i === all.coverage.length - 1)
        .map(([i, cv]) => [pct(cv), f3(all.accuracy[i])].concat(hasCI ? [f3(all.lo[i]), f3(all.hi[i])] : []))));

    // dev-calibrated targets
    fill("targets-table", table(["confidence score", "target coverage", "dev coverage", "test coverage (all)", "test coverage (Log)", "test coverage (not Log)", "accuracy on answered Log clips"],
      Sel.targets.map((t) => [t.label, pct(+t.target), pct(t.dev_coverage[0]), ci(t.test_coverage_all), ci(t.test_coverage_log), ci(t.test_coverage_notlog), ci(t.test_sel_acc_log)])));

    drawAbstain();
  }

  function drawAbstain() {
    const rows = [];
    for (const sp of ["test", "dev"]) {
      const S = D.splits[sp];
      const sids = Object.keys(S.systems).filter((sid) => S.systems[sid].absent);
      if (!sids.length) continue;
      rows.push({ group: `${sp} slice` });
      for (const sid of sids) {
        const a = S.systems[sid].absent;
        rows.push({ sid, sp, a });
      }
    }
    const box = $("abstain-chart");
    box.textContent = "";
    const W = width(box);
    const narrow = W < 520;
    const rowH = narrow ? 46 : 34;
    let yy = 4;
    const lay = rows.map((r) => { const o = { r, y: yy }; yy += r.group ? 24 : rowH; return o; });
    const H = yy + 4;
    const svgEl = s("svg", { width: W, height: H, role: "img", "aria-label": "Share of probe questions (true curve removed) answered undetermined, not Log, or with another Log curve, per agent" }, box);
    const x = lin(0, 1, 4, W - 8);
    // not the model colours of the explorer: here the colour is the kind of answer
    const seg = [["other", "another Log curve", "var(--ref)"], ["notlog", "not Log", "var(--s4)"], ["abstain", "undetermined (right)", "var(--s6)"]];
    for (const { r, y: ry } of lay) {
      if (r.group) { s("text", { x: 4, y: ry + 16, class: "strong" }, svgEl, r.group); continue; }
      const a = r.a;
      const parts = { abstain: a.abstain, notlog: a.chose_notlog, other: Math.max(0, 1 - a.abstain - a.chose_notlog) };
      const label = sysLabel(r.sid);
      const value = `undetermined ${Math.round(a.abstain * a.n)} of ${a.n}`;
      s("text", { x: 6, y: ry + 14, class: "ink" }, svgEl, label);
      if (narrow) s("text", { x: 6, y: ry + 28 }, svgEl, value);
      else s("text", { x: W - 8, y: ry + 14, "text-anchor": "end" }, svgEl, value);
      let x0 = 0;
      const by = ry + (narrow ? 34 : 20);
      for (const [k, , col] of seg) {
        const w = parts[k];
        if (w <= 0) continue;
        s("rect", { x: x(x0) + (x0 ? 1 : 0), y: by, width: Math.max(1, x(x0 + w) - x(x0) - (x0 ? 1 : 0)), height: 8, rx: 2, style: `fill: ${col}` }, svgEl);
        x0 += w;
      }
      const hit = s("rect", { class: "hit", x: 0, y: ry, width: W, height: rowH - 4, tabindex: 0, role: "img",
        "aria-label": `${label}: ${value}` }, svgEl);
      bindTip(hit, `${label} (${r.sp})\nundetermined: ${pct(a.abstain)}\nnot Log: ${pct(a.chose_notlog)}\nanother Log curve: ${pct(parts.other)}\n${a.n} probe calls`);
    }
    box.append(h("div", { class: "legend" }, seg.map(([, lab, col]) => h("span", {}, [h("span", { class: "key sq", style: `background: ${col}` }), lab]))));
    $("abstain-note").textContent = `Probe: the clip's true curve is removed from the options, so undetermined is the only correct answer. Each Log clip is asked under both option orders. Source: docs/stats/test.json and dev.json (absent).`;
    fill("abstain-table", table(["agent", "slice", "probe calls", "undetermined", "not Log"],
      rows.filter((r) => !r.group).map((r) => [sysLabel(r.sid), r.sp, String(r.a.n), pct(r.a.abstain), pct(r.a.chose_notlog)])));
  }

  // ------------------------------------------------------------ 4. robustness and ablations
  const KIND = { jpeg: "JPEG quality", h264: "H.264 CRF", downscale: "downscale", noise: "added noise (code values)",
    exposure: "exposure shift", contrast: "contrast change (strength)" };
  function drawRobustness() {
    const Rb = D.robustness;
    const setSel = $("rob-set");
    if (!setSel.options.length) {
      const lab = { real_dev: "real dev clips", synth_scene: "synthetic scenes", reencode: "re-encoded real clips" };
      for (const k of Object.keys(Rb.sets)) setSel.append(h("option", { value: k, text: lab[k] || k }));
      setSel.addEventListener("change", drawRobustness);
    }
    const st = Rb.sets[setSel.value];
    const box = $("rob-chart");
    box.textContent = "";
    const ymax = niceMax(Math.max(...Object.values(st.kinds).flat().map((l) => l.max)));
    for (const [kind, levels0] of Object.entries(st.kinds)) {
      let levels = levels0;
      if (kind === "exposure") levels = levels0.slice().sort((a, b) => (a.level === "clean" ? 0 : +a.level) - (b.level === "clean" ? 0 : +b.level));
      const card = h("figure", { class: "chart-card" }, [h("figcaption", { class: "chart-title", text: KIND[kind] || kind })]);
      const cb = h("div", { class: "chart" });
      card.append(cb); box.append(card);
      const W = width(cb);
      const H = 170;
      const m = { l: 34, r: 10, t: 8, b: 26 };
      const x = lin(0, levels.length - 1, m.l + 8, W - m.r - 8);
      const y = lin(0, ymax, H - m.b, m.t);
      const svgEl = s("svg", { width: W, height: H, role: "img",
        "aria-label": `${KIND[kind]}: specialist Log accuracy per level, mean of ${Rb.seeds} seeds with their range` }, cb);
      for (const t of niceTicks(0, ymax, 4)) {
        s("line", { class: "grid", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }, svgEl);
        s("text", { x: m.l - 5, y: y(t) + 4, "text-anchor": "end" }, svgEl, String(t));
      }
      const clean = levels.find((l) => l.level === "clean");
      levels.forEach((l, i) => s("text", { x: x(i), y: H - 8, "text-anchor": "middle", class: l.level === "clean" ? "strong" : null }, svgEl, l.label));
      const band = levels.map((l, i) => `${i ? "L" : "M"}${x(i)},${y(l.max)}`).join("") +
        levels.slice().reverse().map((l, i) => `L${x(levels.length - 1 - i)},${y(l.min)}`).join("") + "Z";
      s("path", { class: "band c1", d: band }, svgEl);
      s("line", { class: "axis", x1: m.l, x2: W - m.r, y1: y(clean.mean), y2: y(clean.mean) }, svgEl);
      s("path", { class: "line c1", d: levels.map((l, i) => `${i ? "L" : "M"}${x(i)},${y(l.mean)}`).join("") }, svgEl);
      levels.forEach((l, i) => {
        s("circle", { cx: x(i), cy: y(l.mean), r: 4, class: "dot c1" }, svgEl);
        const hit = s("rect", { class: "hit", x: x(i) - 14, y: m.t, width: 28, height: H - m.t - m.b, tabindex: 0, role: "img",
          "aria-label": `${KIND[kind]} ${l.label}: accuracy ${f3(l.mean)}` }, svgEl);
        bindTip(hit, `${KIND[kind]}: ${l.label}\nLog accuracy ${f3(l.mean)} (seeds ${f3(l.min)}–${f3(l.max)})\nanswered not Log: ${pct(l.said_not_log)} of Log clips`);
      });
    }
    $("rob-note").textContent = `${st.n_log} Log clips, ${Rb.seeds} specialist seeds; grey line: the clean accuracy. All panels share one y scale. Source: ${Rb.source}.`;
    fill("rob-table", table(["degradation", "level", "mean accuracy", "min", "max", "answered not Log"],
      Object.entries(st.kinds).flatMap(([k, ls]) => ls.map((l) => [KIND[k] || k, l.label, f3(l.mean), f3(l.min), f3(l.max), pct(l.said_not_log)]))));
  }

  function drawAblations() {
    const A = D.ablations;
    const isDefault = (r) => r.arm === "camera" && r.branches === "both" && r.steps === 20000;
    const runLabel = (r) => (isDefault(r) ? "default: camera model, image + histogram" :
      r.arm !== "camera" ? `renderer: ${r.arm} only` : r.branches !== "both" ? `${r.branches} branch only` : `${r.steps / 1000}k training steps`);
    const rows = [{ group: "Design (all 20k steps unless noted)" }].concat(A.runs.map((r) => ({
      label: runLabel(r), value: ci(r.acc), est: r.acc[0], lo: r.acc[1], hi: r.acc[2], mark: "dot", cls: "c1", selected: isDefault(r),
      tip: `${runLabel(r)}\nreal dev Log accuracy ${ci(r.acc)}\nsynthetic scenes: ${f3(r.synth)}`,
    }))).concat([{ group: "Training panoramas (default design)" }]).concat(A.scaling.map((r) => ({
      label: `${pct(r.fraction)} of panoramas (${r.panoramas})`, value: ci(r.acc), est: r.acc[0], lo: r.acc[1], hi: r.acc[2],
      mark: "dot", cls: "c1", tip: `${r.panoramas} panoramas\nreal dev Log accuracy ${ci(r.acc)}\nsynthetic scenes: ${ci(r.synth)}`,
    })));
    const hi = Math.max(...A.runs.map((r) => r.acc[2]), ...A.scaling.map((r) => r.acc[2]));
    rowChart($("abl-chart"), rows, { domain: [0, niceMax(hi * 1.05)], aria: "Dev Log accuracy of specialist design variants with 95 % confidence intervals" });
    $("abl-note").textContent = `${A.n_log_dev} Log clips of the dev slice, seed 0; whiskers: 95 % CI. The highlighted row is the configuration the test slice used. The dev slice is small, so most intervals overlap.`;
    fill("abl-table", table(["variant", "dev Log accuracy", "low", "high", "synthetic scenes"],
      A.runs.map((r) => [runLabel(r), f3(r.acc[0]), f3(r.acc[1]), f3(r.acc[2]), f3(r.synth)]).concat(
        A.scaling.map((r) => [`${pct(r.fraction)} of panoramas`, f3(r.acc[0]), f3(r.acc[1]), f3(r.acc[2]), f3(r.synth[0])]))));

    const E = A.effort;
    const effortRows = [];
    const effCls = { low: "c3", medium: "c1", high: "c2" };
    for (const eff of E.levels) {
      effortRows.push({ group: `${eff} effort` });
      for (const [k, v] of Object.entries(E.systems)) {
        const [e, arm] = k.split(":");
        if (e !== eff) continue;
        const armLab = D.arms[arm] || "+ measurement tools only (no formula tools)";
        const ans = E.answered[k] < 1 ? `\nvalid answer to ${pct(E.answered[k])} of questions (the rest count as wrong)` : "";
        effortRows.push({ label: armLab, value: ci(v), est: v[0], lo: v[1], hi: v[2], mark: "dot", cls: effCls[eff] || "c4",
          tip: `Opus, ${eff} effort, ${armLab}\n${E.split} Log accuracy ${ci(v)}\nmean cost per answered call ${E.cost[k].toFixed(3)} USD${ans}` });
      }
    }
    const ehi = Math.max(...Object.values(E.systems).map((v) => v[2]));
    rowChart($("eff-chart"), effortRows, { domain: [0, niceMax(ehi * 1.05)], aria: `${E.split} Log accuracy of Claude Opus 5.5 at ${E.levels.join(", ")} reasoning effort per arm` });
    $("eff-note").textContent = `${E.n_log} ${E.split} Log clips, paired on the same clips and option orders. ` + E.pairs.map((p) => `${p.name.replace(/:/g, " ").replace(" - ", " minus ")}: ${sci(p.diff, p.lo, p.hi)}, Holm ${pval(p.p_holm)}`).join("; ") + ". The other efforts ran after the main evaluation; high effort changes no arm and costs more per call (table view)." +
      Object.entries(E.answered).filter(([, a]) => a < 1).map(([k, a]) => { const [e, arm] = k.split(":"); return ` At ${e} effort (${arm} arm) only ${pct(a)} of the questions got a valid answer: an answer given without viewing a frame is rejected and counts as wrong.`; }).join("");
    fill("eff-table", table(["effort", "arm", `${E.split} Log accuracy`, "low", "high", "valid answers", "mean cost per answered call (USD)"],
      Object.entries(E.systems).map(([k, v]) => { const [e, arm] = k.split(":"); return [e, arm, f3(v[0]), f3(v[1]), f3(v[2]), f3(E.answered[k]), f3(E.cost[k])]; })));

    const facts = $("abl-facts");
    facts.textContent = "";
    const cal = A.calibration.real_dev;
    const seeds = A.seed_spread.real_test;
    const v2 = Object.values(A.v2.variants).map((v) => v.composite);
    facts.append(
      h("li", { text: `Calibration: temperature scaling fitted on dev lowers the expected calibration error on dev from ${f3(cal.before)} to ${f3(cal.after)} (mean over seeds, ${cal.n} clips).` }),
      h("li", { text: `Seed spread: ${seeds.length} seeds of the frozen configuration reach ${f3(Math.min(...seeds))}–${f3(Math.max(...seeds))} Log accuracy on the test slice.` }),
      h("li", { text: `Specialist v2: ${v2.length} preregistered training-data variants scored ${f3(Math.min(...v2))}–${f3(Math.max(...v2))} on the dev composite, against ${f3(A.v2.v1_band.min)}–${f3(A.v2.v1_band.max)} for the v1 seeds; selected: ${A.v2.selected}, so the test slice was not run again.` }),
    );
  }

  // ------------------------------------------------------------ 5. trace viewer
  const RESULT_FOLD = 110;
  function drawTraces() {
    const T = D.traces;
    const tabs = $("trace-tabs");
    const panel = $("trace-panel");
    tabs.textContent = "";
    const btns = T.cases.map((c, i) => h("button", { type: "button", role: "tab", id: `trace-tab-${i}`, "aria-controls": "trace-panel",
      "aria-selected": "false", tabindex: "-1", text: c.title }));
    const select = (i, focus) => {
      btns.forEach((b, j) => { b.setAttribute("aria-selected", String(i === j)); b.tabIndex = i === j ? 0 : -1; });
      if (focus) btns[i].focus();
      panel.setAttribute("aria-labelledby", btns[i].id);
      renderCase(T.cases[i]);
    };
    btns.forEach((b, i) => {
      b.addEventListener("click", () => select(i, false));
      b.addEventListener("keydown", (e) => {
        const k = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (k) { e.preventDefault(); select((i + k + btns.length) % btns.length, true); }
        if (e.key === "Home") { e.preventDefault(); select(0, true); }
        if (e.key === "End") { e.preventDefault(); select(btns.length - 1, true); }
      });
      tabs.append(b);
    });
    // long tool outputs start folded: the first line, expandable to the (already trimmed) excerpt
    function resultNode(text) {
      if (!text) return null;
      if (text.startsWith("[frame")) return h("div", { class: "result frame", text: `→ ${text}` });
      if (text.length <= RESULT_FOLD) return h("div", { class: "result", text: `→ ${text}` });
      const preview = `→ ${text.slice(0, RESULT_FOLD)} … (show all)`;
      const sum = h("summary", { text: preview });
      const det = h("details", { class: "result" }, [sum, h("div", { text })]);
      det.addEventListener("toggle", () => { sum.textContent = det.open ? "→ (fold)" : preview; });
      return det;
    }
    function renderCase(c) {
      panel.textContent = "";
      const ok = c.correct;
      panel.append(h("div", { class: "trace-meta" }, [
        h("span", {}, ["clip ", h("b", { text: c.clip })]),
        h("span", {}, ["arm ", h("b", { text: `${c.arm} (${D.arms[c.arm]})` })]),
        h("span", {}, ["true curve ", h("b", { text: name(c.gold) })]),
        h("span", {}, ["answer ", h("b", { text: name(c.pred) })]),
        h("span", { class: `badge ${ok ? "ok" : "bad"}` }, [ok ? "✓ correct" : "✗ wrong"]),
        c.arm === "expert" && c.specialist ? h("span", {}, ["specialist (seed 0) said ", h("b", { text: c.specialist })]) : null,
      ]));
      panel.append(h("ol", { class: "steps", "aria-label": "Tool calls in order" }, c.steps.map((st) => h("li", {}, [
        h("div", { class: "call" }, [h("span", { class: "tool", text: st.tool }), `(${st.args})`]),
        resultNode(st.result),
      ]))));
      const ev = c.evidence.map((e) => h("li", { text: e }));
      panel.append(h("div", { class: "answer" }, [
        h("p", {}, [h("b", { text: "Written answer: " }), c.answer]),
        h("ul", { "aria-label": "Evidence the agent listed" }, ev),
        c.n_evidence > c.evidence.length ? h("p", { class: "note", text: `${c.evidence.length} of ${c.n_evidence} evidence lines shown.` }) : null,
      ]));
    }
    select(0, false);
  }

  // ------------------------------------------------------------ boot
  function drawAll() {
    drawCurves();
    drawResults();
    drawSelective();
    drawRobustness();
    drawAblations();
  }
  function boot() {
    initTheme();
    if (!D) return;  // without data.js the static page stays readable
    initFilters();
    drawAll();
    drawTraces();
    let lastW = window.innerWidth;
    let timer = 0;
    window.addEventListener("resize", () => {
      if (window.innerWidth === lastW) return;
      lastW = window.innerWidth;
      clearTimeout(timer);
      timer = setTimeout(drawAll, 120);
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
