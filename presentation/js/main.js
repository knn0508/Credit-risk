/*
 * Orchestration: loader, scroll → camera mapping, GSAP/ScrollTrigger timelines, DOM charts.
 * Camera progress comes from one place (sectionState) so DOM and 3D never drift apart.
 */
(function () {
  'use strict';
  const D = window.CR_DATA;
  gsap.registerPlugin(ScrollTrigger);

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const easeIO = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const sections = $$('.scene');
  const N = sections.length;

  document.body.classList.add('is-loading');

  /* ---------- 3D ---------- */
  let gl = false;
  if (window.THREE && window.CRScene && CRScene.supported()) {
    try { gl = CRScene.init($('#gl'), $('#labels'), { reduced }); } catch (e) { console.warn('[CR] WebGL init failed', e); gl = false; }
  }
  if (!gl) document.documentElement.classList.add('no-webgl'), document.body.classList.add('no-webgl');

  /* ---------- split headings into words ---------- */
  function splitWords(el) {
    const walk = node => {
      Array.from(node.childNodes).forEach(ch => {
        if (ch.nodeType === 3) {
          const frag = document.createDocumentFragment();
          ch.textContent.split(/(\s+)/).forEach(part => {
            if (!part) return;
            if (/^\s+$/.test(part)) { frag.appendChild(document.createTextNode(' ')); return; }
            const w = document.createElement('span'); w.className = 'w';
            const i = document.createElement('span'); i.textContent = part; w.appendChild(i); frag.appendChild(w);
          });
          ch.replaceWith(frag);
        } else if (ch.nodeType === 1) walk(ch);
      });
    };
    walk(el);
  }
  $$('.split').forEach(splitWords);

  // scrubbed depth tweens act on a wrapper layer; reveal tweens act on the content inside it,
  // so the two never fight over the same transform/opacity values
  $$('.stage > .copy, .stage > .viz, .stage > .matrix, .stage > .hero, .stage > .end').forEach(el => {
    const w = document.createElement('div'); w.className = 'layer ' + (el.classList.contains('viz') || el.classList.contains('matrix') ? 'layer--viz' : 'layer--copy');
    el.replaceWith(w); w.appendChild(el);
  });

  /* ---------- number formatting ---------- */
  function fmt(v, f) {
    if (f === 'int') return Math.round(v).toLocaleString('en-US');
    return v.toFixed(+f);
  }
  function countTo(el, dur = 1.6) {
    const to = parseFloat(el.dataset.to), f = el.dataset.fmt, o = { v: 0 };
    if (reduced) { el.textContent = fmt(to, f); return null; }
    return gsap.to(o, { v: to, duration: dur, ease: 'power3.out', onUpdate: () => { el.textContent = fmt(o.v, f); } });
  }

  /* ---------- build charts ---------- */
  // 02 table bars (log scale, so the 307k application table stays visible next to 27M bureau_balance)
  (function () {
    const host = $('#tableBars'), lmin = 5, lmax = Math.log10(3e7);
    D.tables.forEach(t => {
      const r = document.createElement('div'); r.className = 'tb' + (t.main ? ' tb--main' : '');
      const w = clamp((Math.log10(t.rows) - lmin) / (lmax - lmin));
      r.innerHTML = `<span title="${t.grain}">${t.label}</span><div class="tb__track"><i data-s="${w.toFixed(3)}"></i></div><b>${t.rows.toLocaleString('en-US')}</b>`;
      host.appendChild(r);
    });
    const f = document.createElement('p'); f.className = 'viz__foot mono'; f.style.marginTop = '6px'; f.textContent = 'loqarifmik şkala'; host.appendChild(f);
  })();

  // 03 PSI rows
  (function () {
    const host = $('#psiChart');
    D.psi.top.forEach(d => {
      const r = document.createElement('div'); r.className = 'psi__r' + (d.drop ? ' is-bb' : '');
      r.title = d.drop === 'ann' ? 'çıxarılıb · qərar 0007' : d.drop === 'bb' ? 'çıxarılıb · qərar 0003' : 'saxlanılıb';
      r.innerHTML = `<span>${d.col}</span><div class="psi__t"><i data-s="${(d.v / 1.8).toFixed(3)}"></i></div><b>${d.v.toFixed(2)}</b>`;
      host.appendChild(r);
    });
    // adversarial validation AUC (axis 0.5 → 1.0)
    const adv = $('#advBars');
    D.adversarial.forEach(d => {
      const r = document.createElement('div'); r.className = 'hb hb--adv';
      r.innerHTML = `<span>${d.set}</span><div class="hb__t"><i data-s="${((d.auc - 0.5) / 0.5).toFixed(3)}"></i></div><b>${d.auc.toFixed(4)}</b>`;
      adv.appendChild(r);
    });
  })();

  // 04 age bars
  (function () {
    const host = $('#ageBars'), max = 12;
    D.ageDefault.forEach(d => {
      const b = document.createElement('div'); b.className = 'vb';
      b.innerHTML = `<b>${d.v.toFixed(1)}%</b><div class="vb__t"><i data-s="${(d.v / max).toFixed(3)}" style="height:100%"></i></div><span>${d.g}</span>`;
      host.appendChild(b);
    });
    const w = $('#waffle'), bad = Math.round(D.defaultRate * 100);
    for (let k = 0; k < 100; k++) { const d = document.createElement('i'); if (k >= 100 - bad) d.className = 'is-bad'; w.appendChild(d); }
  })();

  // 05 univariate signal
  (function () {
    const host = $('#uniBars');
    D.univariate.forEach(d => {
      const s = Math.abs(d.auc - 0.5);
      const r = document.createElement('div'); r.className = 'hb' + (d.ft ? ' is-ft' : '');
      r.innerHTML = `<span title="${d.f}">${D.featureNames[d.f] || d.f}</span><div class="hb__t"><i data-s="${(s / 0.25).toFixed(3)}"></i></div><b>${s.toFixed(3)}</b>`;
      host.appendChild(r);
    });
  })();

  // 06 benchmark (axis starts at 0.70 to make 0.001-scale differences readable; stated in the label)
  (function () {
    const host = $('#benchBars'), lo = 0.70, hi = 0.80;
    D.benchmark.forEach(d => {
      const r = document.createElement('div'); r.className = 'hb' + (d.chosen ? ' is-chosen' : '');
      const w = clamp((d.auc - lo) / (hi - lo));
      r.innerHTML = `<span>${d.m}</span><div class="hb__t"><i data-s="${w.toFixed(3)}"></i></div><b>${d.approx ? '~' : ''}${d.auc === 0.5 ? '0.500' : d.auc.toFixed(4)}</b>`;
      host.appendChild(r);
    });
    const f = document.createElement('p'); f.className = 'viz__foot mono'; f.textContent = 'Ox 0.70 → 0.80 · Dummy 0.50-dədir (oxdan kənar)';
    host.after(f);
    // improvement-run comparison (354 features, 5 seeds)
    const ir = $('#improveRows');
    D.improveBench.forEach(d => {
      const r = document.createElement('div'); r.className = 'ib__r mono' + (d.chosen ? ' is-chosen' : '') + (d.ens ? ' is-ens' : '');
      r.innerHTML = `<span>${d.m}${d.chosen ? ' <em>seçildi</em>' : d.ens ? ' <em>rədd</em>' : ''}</span><b>${d.auc.toFixed(4)}</b><b>${d.pr.toFixed(4)}</b>`;
      ir.appendChild(r);
    });
  })();

  // 07 hyperparameters + improvement waterfall (exact values from docs/improvement-summary.md / improvement-log.md)
  (function () {
    const host = $('#hyperGrid');
    D.hyper.forEach(([k, v]) => { const d = document.createElement('div'); d.innerHTML = `<dt>${k}</dt><dd>${v}</dd>`; host.appendChild(d); });
    const wf = $('#wfallBars'), lo = 0.785, hi = 0.796, X = v => clamp((v - lo) / (hi - lo)) * 100;
    let prev = null;
    D.waterfall.forEach((d, k) => {
      let a, b, cls;
      if (d.holdout) { a = 0; b = X(d.v); cls = 'is-hold'; }
      else if (prev === null) { a = 0; b = X(d.v); cls = 'is-base'; }
      else { a = X(Math.min(prev, d.v)); b = X(Math.max(prev, d.v)); cls = d.v >= prev ? 'is-up' : 'is-down'; }
      const delta = d.d ? `<small>${d.d}</small>` : '';
      const r = document.createElement('div'); r.className = 'wfb ' + cls;
      r.innerHTML = `<span>${d.l}</span><div class="wfb__t"><i data-s="1" style="left:${a.toFixed(2)}%;width:${Math.max(0.8, b - a).toFixed(2)}%"></i></div><b>${d.txt || d.v.toFixed(4)}${delta}</b>`;
      wf.appendChild(r);
      if (!d.holdout) prev = d.v;
    });
  })();

  // 08 reliability diagram + bands
  (function () {
    const svg = $('#relChart'), S = 300, P = 34, max = 0.32;
    const X = v => P + (v / max) * (S - P - 8), Y = v => S - P - (v / max) * (S - P - 8);
    let h = '';
    [0, 0.1, 0.2, 0.3].forEach(t => {
      h += `<line class="grid" x1="${X(0)}" x2="${X(max)}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${P - 6}" y="${Y(t) + 3}" text-anchor="end">${t.toFixed(1)}</text>`;
      h += `<text x="${X(t)}" y="${S - P + 14}" text-anchor="middle">${t.toFixed(1)}</text>`;
    });
    h += `<line class="ax" x1="${X(0)}" x2="${X(max)}" y1="${Y(0)}" y2="${Y(0)}"/><line class="ax" x1="${X(0)}" x2="${X(0)}" y1="${Y(0)}" y2="${Y(max)}"/>`;
    h += `<line class="diag" x1="${X(0)}" y1="${Y(0)}" x2="${X(max)}" y2="${Y(max)}"/>`;
    const pts = D.holdout.reliability.map(([p, o]) => `${X(p).toFixed(1)},${Y(o).toFixed(1)}`).join(' ');
    h += `<text x="${X(0.27)}" y="${Y(0.235)}" text-anchor="start">ideal</text>`;
    h += `<polyline class="curve" id="relCurve" points="${pts}"/>`;
    D.holdout.reliability.forEach(([p, o]) => { h += `<circle class="pt" cx="${X(p).toFixed(1)}" cy="${Y(o).toFixed(1)}" r="3.2"><title>proqnoz ${(p * 100).toFixed(1)}% · faktiki ${(o * 100).toFixed(1)}%</title></circle>`; });
    h += `<text x="${X(max / 2)}" y="${S - 4}" text-anchor="middle">orta proqnoz ehtimalı</text>`;
    h += `<text transform="translate(9 ${Y(max / 2)}) rotate(-90)" text-anchor="middle">faktiki defolt dərəcəsi</text>`;
    svg.innerHTML = h;
    const host = $('#bandRows');
    D.holdout.bands.forEach(b => {
      const r = document.createElement('div'); r.className = 'band band--' + b.b.toLowerCase();
      r.innerHTML = `<div class="band__name">${b.b}<small>${b.rule}</small></div>
        <div class="band__bars">
          <div class="band__l"><span>həcm</span><div class="t"><i data-s="${(b.share / 65).toFixed(3)}"></i></div><b>${b.share.toFixed(1)}%</b></div>
          <div class="band__l"><span>defolt</span><div class="t"><i data-s="${(b.dr / 33).toFixed(3)}"></i></div><b>${b.dr.toFixed(b.dr < 10 ? 2 : 1)}%</b></div>
        </div>`;
      host.appendChild(r);
    });
  })();

  // 09 SHAP, fairness, schematic waterfall
  (function () {
    const host = $('#shapBars'), max = D.shap[0][1];
    D.shap.forEach(([f, v]) => {
      const r = document.createElement('div'); r.className = 'hb' + (f.startsWith('ft_') ? ' is-ft' : '');
      r.innerHTML = `<span title="${f}">${D.featureNames[f] || f}</span><div class="hb__t"><i data-s="${(v / max).toFixed(3)}"></i></div><b>${v.toFixed(3)}</b>`;
      host.appendChild(r);
    });
    const fh = $('#fairRows');
    D.fairness.forEach(d => {
      const r = document.createElement('div'); r.className = 'fr';
      r.innerHTML = `<span>${d.pair}</span><div class="fr__pair">
        <div class="fr__l"><span>${d.a}</span><div class="t"><i data-s="${(d.aHigh / 20).toFixed(3)}"></i></div><span><b>${d.aHigh}%</b> High · defolt ${d.aDr.toFixed(1)}%</span></div>
        <div class="fr__l b"><span>${d.b}</span><div class="t"><i data-s="${(d.bHigh / 20).toFixed(3)}"></i></div><span><b>${d.bHigh}%</b> High · defolt ${d.bDr.toFixed(1)}%</span></div></div>`;
      fh.appendChild(r);
    });
    // purely illustrative: shows the shape of a waterfall, not values from any applicant
    const wf = $('#wfRow'), segs = [['up', 18], ['up', 12], ['down', 9], ['up', 8], ['down', 6], ['up', 5], ['down', 4]];
    segs.forEach(([dir, w]) => { const s = document.createElement('i'); s.className = 'wf__seg ' + dir; s.style.width = w + '%'; s.style.marginTop = dir === 'up' ? '-14px' : '14px'; wf.appendChild(s); });
    const lg = document.createElement('div'); lg.className = 'wf__legend'; lg.innerHTML = '<span>baza dəyəri</span><span><span class="c-coral">■</span> riski artırır · <span class="c-cyan">■</span> riski azaldır</span><span>müraciətçi skoru</span>';
    wf.after(lg);
  })();

  // 10 segments: observed default (bar) vs mean calibrated PD (tick), plus band mix
  (function () {
    const max = 20, pc = v => (v / max * 100).toFixed(2) + '%';
    D.segments.forEach(d => {
      const r = document.createElement('div'); r.className = 'seg' + (d.dr > 10 ? ' is-hot' : '');
      r.innerHTML = `<div class="seg__name"><b>${d.id}</b> ${d.name}<em>${d.share}%</em><small>${d.why}</small></div>
        <div class="seg__plot" title="faktiki ${d.dr}% · model ${d.pd}% · ${d.n.toLocaleString('en-US')} nəfər"><i data-s="${(d.dr / max).toFixed(3)}"></i><span class="seg__base" style="left:${pc(8.07)}"></span><span class="seg__pd" style="left:${pc(d.pd)}"></span></div>
        <b class="seg__v">${d.dr.toFixed(1)}%</b>
        <div class="seg__mix" title="unrisky ${d.low}% · needs review ${d.med}% · risky ${d.high}%"><span style="width:${d.low}%"></span><span style="width:${d.med}%"></span><span style="width:${d.high}%"></span></div>`;
      $('#segRows').appendChild(r);
    });
    D.clusterVsModel.filter(d => d.chosen || d.m.endsWith('k=6')).forEach(d => {
      const r = document.createElement('div'); r.className = 'hb' + (d.chosen ? ' is-chosen' : '');
      r.innerHTML = `<span>${d.m}</span><div class="hb__t"><i data-s="${((d.auc - 0.5) / 0.3).toFixed(3)}"></i></div><b>${d.auc.toFixed(3)}</b>`;
      $('#cvmBars').appendChild(r);
    });
  })();

  /* ---------- navigation rail ---------- */
  const rail = $('#rail');
  sections.forEach((sec, i) => {
    if (i === 0 || i === N - 1) return;
    const a = document.createElement('a'); a.href = '#'; a.dataset.i = i;
    a.innerHTML = `<span>${String(i).padStart(2, '0')} · ${sec.dataset.title}</span><i></i>`;
    a.setAttribute('aria-label', `${i}-ci bölməyə keç: ${sec.dataset.title}`);
    a.addEventListener('click', e => { e.preventDefault(); goTo(i); });
    rail.appendChild(a);
  });
  function goTo(i) {
    const top = geo[i] ? geo[i].top + 2 : sections[i].offsetTop;
    window.scrollTo({ top, behavior: reduced ? 'auto' : 'smooth' });
  }
  $('.brand').addEventListener('click', e => { e.preventDefault(); goTo(0); });

  /* ---------- scroll geometry ---------- */
  let geo = [];
  function measure() {
    geo = sections.map(s => ({ top: s.offsetTop, h: s.offsetHeight }));
  }
  const stS = new Array(N).fill(0);
  function sectionState() {
    const y = window.scrollY, vh = window.innerHeight;
    let u = 0, dolly = 0;
    for (let i = 0; i < N; i++) {
      const g = geo[i]; if (!g) continue;
      const hold = Math.max(g.h - vh, vh * 0.3), d = y - g.top;
      stS[i] = clamp(d / hold);
      if (d < 0) continue;
      if (d < hold) { u = i; dolly = d / hold; }
      else if (i < N - 1) { const f = easeIO(clamp((d - hold) / Math.max(g.h - hold, 1))); u = i + f; dolly = 1 - f; }
      else { u = i; dolly = 1; }
    }
    return { u, dolly };
  }

  /* ---------- reveal timelines ---------- */
  function revealTimeline(sec) {
    const tl = gsap.timeline({ paused: true, defaults: { ease: 'power4.out' } });
    const words = $$('.split .w > span', sec);
    if (words.length) tl.from(words, { yPercent: 115, rotate: 5, duration: 1.1, stagger: 0.045 }, 0);
    const meta = $$('.meta, .kicker', sec);
    if (meta.length) tl.from(meta, { y: 16, opacity: 0, duration: 0.8 }, 0);
    const lines = $$('.lede, .points li, .note, .cost__side, .stats3 .stat, .coverage, .dummy > div, .split-proto > div, .metrics > div, .tests, .reveal-up, .fair .fr, .flow li, .why li, .proof, .seg, .take, .hero__lede, .hero__stats > div', sec);
    if (lines.length) tl.from(lines, { y: 28, opacity: 0, duration: 0.9, stagger: 0.06 }, 0.25);
    const viz = $$('.viz, .matrix__col', sec);
    if (viz.length) tl.from(viz, { y: 60, opacity: 0, rotationX: -12, transformPerspective: 1100, transformOrigin: '50% 100%', duration: 1.3, stagger: 0.12 }, 0.15);
    // chart internals
    const bars = $$('[data-s]', sec).filter(el => el.tagName === 'I');
    bars.forEach((el, n) => {
      const v = clamp(parseFloat(el.dataset.s));
      const vert = el.parentElement.classList.contains('vb__t') || el.parentElement.classList.contains('boost__row');
      gsap.set(el, vert ? { scaleY: 0 } : { scaleX: 0 });
      tl.to(el, vert ? { scaleY: v, duration: 1.2, ease: 'expo.out' } : { scaleX: v, duration: 1.2, ease: 'expo.out' }, 0.5 + Math.min(n * 0.045, 0.7));
    });
    $$('.coverage__track i', sec).forEach((el, k) => tl.fromTo(el, { width: '0%' }, { width: el.dataset.w + '%', duration: 1.4, ease: 'expo.out' }, 0.7 + k * 0.15));
    $$('.wf__seg', sec).forEach((el, k) => tl.to(el, { scaleX: 1, duration: 0.5, ease: 'power2.out' }, 0.9 + k * 0.12));
    const pipe = $('.pipe', sec); if (pipe) tl.fromTo(pipe, { '--pipe': 0 }, { '--pipe': 1, duration: 1.6, ease: 'power2.inOut' }, 0.4);
    const pipeLis = $$('.pipe li, .seq li, .screen', sec); if (pipeLis.length) tl.from(pipeLis, { x: 24, opacity: 0, duration: 0.8, stagger: 0.1 }, 0.5);
    const curve = $('#relCurve', sec);
    if (curve) { const L = curve.getTotalLength(); gsap.set(curve, { strokeDasharray: L, strokeDashoffset: L }); tl.to(curve, { strokeDashoffset: 0, duration: 1.6, ease: 'power2.inOut' }, 0.6); tl.from($$('.pt', sec), { scale: 0, transformOrigin: 'center', duration: 0.4, stagger: 0.06 }, 0.8); }
    const dots = $$('.waffle__grid i', sec);
    if (dots.length) {
      tl.from(dots, { scale: 0, opacity: 0, duration: 0.35, ease: 'back.out(2)', stagger: 0.006 }, 0.35);
      tl.from($$('.waffle__grid i.is-bad', sec), { backgroundColor: '#3d7bff', duration: 0.5, stagger: 0.05 }, 1.3);
    }
    const marks = $$('.seg__pd', sec); if (marks.length) tl.from(marks, { opacity: 0, y: -8, duration: 0.4, stagger: 0.08 }, 1.2);
    $$('.num', sec).forEach(el => { el.textContent = fmt(0, el.dataset.fmt); tl.add(() => { countTo(el); }, 0.5); });
    return tl;
  }

  const timelines = sections.map(revealTimeline);
  if (reduced) timelines.forEach(tl => tl.progress(1));

  function setupTriggers() {
    sections.forEach((sec, i) => {
      if (i === 0) return; // hero plays after loader
      ScrollTrigger.create({
        trigger: sec, start: 'top 62%',
        onEnter: () => timelines[i].play(),
        onLeaveBack: () => { if (!reduced) timelines[i].reverse(); }
      });
    });

    if (!reduced) {
      // scrubbed depth parallax: copy, viz and source leave at different speeds and angles
      gsap.matchMedia().add('(min-width: 1101px) and (min-height: 601px)', () => {
          sections.forEach((sec, i) => {
            const copy = $$('.layer--copy', sec), viz = $$('.layer--viz', sec), src = $$('.src', sec);
            const out = gsap.timeline({ scrollTrigger: { trigger: sec, start: 'bottom bottom', end: 'bottom 15%', scrub: 0.6 } });
            out.to(copy, { y: -140, opacity: 0, filter: 'blur(6px)', ease: 'power1.in' }, 0)
               .to(viz, { y: -260, z: -120, rotationX: 14, opacity: 0, transformPerspective: 1100, ease: 'power1.in' }, 0)
               .to(src, { opacity: 0, ease: 'none' }, 0);
            if (i > 0) {
              const inn = gsap.timeline({ scrollTrigger: { trigger: sec, start: 'top bottom', end: 'top top', scrub: 0.6 } });
              inn.fromTo(viz, { xPercent: 12, rotationY: -14, transformPerspective: 1100 }, { xPercent: 0, rotationY: 0, ease: 'power2.out' }, 0)
                 .fromTo(copy, { xPercent: -4 }, { xPercent: 0, ease: 'power2.out' }, 0);
            }
            // slow drift while held: copy and viz separate slightly → layered depth
            const hold = gsap.timeline({ scrollTrigger: { trigger: sec, start: 'top top', end: 'bottom bottom', scrub: 0.8 } });
            hold.fromTo(copy, { yPercent: 0 }, { yPercent: -4, ease: 'none' }, 0).fromTo(viz, { scale: 1 }, { scale: 1.025, ease: 'none' }, 0);
          });
      });
    }
    ScrollTrigger.create({ start: 0, end: 'max', onUpdate: self => gsap.set('#progressBar', { scaleX: self.progress }) });
    ScrollTrigger.addEventListener('refresh', measure);
    measure();
    ScrollTrigger.refresh();
  }

  /* ---------- main loop (GSAP ticker drives the renderer) ---------- */
  const railLinks = $$('a', rail), secNum = $('#secNum'), psiEl = $('#psiChart'), seqLis = $$('#seq li');
  let lastActive = -1, lastSeq = -1, uSm = 0, dSm = 0, stSm = new Array(N).fill(0), lastT = performance.now() / 1000;
  function tick() {
    const now = performance.now() / 1000, dt = Math.min(0.05, now - lastT); lastT = now;
    const { u, dolly } = sectionState();
    const k = reduced ? 1 : 1 - Math.exp(-dt * 5.5);
    uSm += (u - uSm) * k; dSm += (dolly - dSm) * k;
    for (let i = 0; i < N; i++) stSm[i] += (stS[i] - stSm[i]) * k;

    const active = Math.round(uSm);
    if (active !== lastActive) {
      lastActive = active;
      railLinks.forEach(a => a.classList.toggle('is-active', +a.dataset.i === active));
      secNum.textContent = String(Math.min(active, 14)).padStart(2, '0');
    }
    if (psiEl) psiEl.classList.toggle('is-pruned', stSm[3] > 0.45);
    if (Math.abs(uSm - 12) < 0.7) {
      const s = reduced ? 4 : Math.floor(now * 0.9) % 5;
      if (s !== lastSeq) { lastSeq = s; seqLis.forEach((li, j) => li.classList.toggle('is-hot', j === s)); }
    }
    if (gl) { CRScene.set(uSm, dSm, stSm); CRScene.render(now, dt); }
  }

  /* ---------- pointer parallax ---------- */
  if (!reduced && gl) {
    window.addEventListener('pointermove', e => {
      CRScene.pointer((e.clientX / window.innerWidth) * 2 - 1, (e.clientY / window.innerHeight) * 2 - 1);
    }, { passive: true });
  }

  /* ---------- resize ---------- */
  let rz;
  window.addEventListener('resize', () => {
    if (gl) CRScene.resize();
    clearTimeout(rz); rz = setTimeout(() => { ScrollTrigger.refresh(); }, 150);
  });
  document.addEventListener('visibilitychange', () => { lastT = performance.now() / 1000; });

  /* ---------- loader → intro ---------- */
  function start() {
    setupTriggers();
    gsap.ticker.add(tick);
    const lc = { v: 0 }, bar = $('#loaderBar'), cnt = $('#loaderCount');
    const intro = { v: 1 };
    if (gl) CRScene.setIntro(reduced ? 0 : 1);
    const tl = gsap.timeline();
    tl.to(lc, { v: 100, duration: reduced ? 0.01 : 1.1, ease: 'power2.inOut', onUpdate: () => { cnt.textContent = Math.round(lc.v); bar.style.width = lc.v + '%'; } })
      .to('#loader', { clipPath: 'inset(0 0 100% 0)', duration: reduced ? 0.01 : 1.0, ease: 'expo.inOut' }, '+=0.1')
      .add(() => { document.body.classList.remove('is-loading'); $('#loader').style.display = 'none'; })
      .add(() => timelines[0].play(), '-=0.5');
    if (gl && !reduced) tl.to(intro, { v: 0, duration: 2.6, ease: 'power3.inOut', onUpdate: () => CRScene.setIntro(intro.v) }, '-=1.1');
    // if the page loads mid-scroll (refresh), show the current section immediately
    const y = window.scrollY;
    sections.forEach((s, i) => { if (i > 0 && s.offsetTop - window.innerHeight * 0.62 < y) timelines[i].progress(1); });
  }

  if (document.fonts && document.fonts.ready) {
    Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 1500))]).then(start);
  } else window.addEventListener('load', start);
})();
