/*
 * Persistent Three.js environment.
 * One scene, one camera. Each presentation section owns a "station" placed along a winding path;
 * the camera travels a Catmull-Rom spline through framed viewpoints. main.js feeds the scroll state.
 */
(function () {
  'use strict';
  const D = window.CR_DATA;
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const C = { bg: 0x04060d, blue: 0x3d7bff, cyan: 0x45e1ff, amber: 0xffb547, coral: 0xff6b5e, white: 0xeef2fb, steel: 0x2a3a5e };

  function webglAvailable() {
    try {
      const c = document.createElement('canvas');
      return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl')));
    } catch (e) { return false; }
  }

  // deterministic PRNG so layouts are stable between loads
  function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

  function radialTexture(stops) {
    const c = document.createElement('canvas'); c.width = c.height = 128;
    const g = c.getContext('2d'); const gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    stops.forEach(([o, col]) => gr.addColorStop(o, col));
    g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
    const t = new THREE.CanvasTexture(c); t.encoding = THREE.sRGBEncoding; return t;
  }

  let renderer, scene, camera, dotTex, poolTex;
  let stations = [], camCurve, lookCurve, keyLight, rimLight, envGroups = {};
  let labelsEl, labelNodes = [], labelsOn = true;
  const S = { u: 0, dolly: 0, stS: [], px: 0, py: 0, pxS: 0, pyS: 0, intro: 1, reduced: false, mobile: false, time: 0, highlight: -1 };
  const N = 14;

  /* ---------- helpers ---------- */
  const stdMat = (color, o = {}) => new THREE.MeshStandardMaterial(Object.assign({ color: new THREE.Color(color).multiplyScalar(0.55), metalness: 0.6, roughness: 0.34, emissive: color, emissiveIntensity: 0.18 }, o));
  const lineMat = (color, opacity = 0.6) => new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
  const pointsMat = (size, color, opacity = 1, vertexColors = false) => new THREE.PointsMaterial({
    size, map: dotTex, color: vertexColors ? 0xffffff : color, vertexColors, transparent: true, opacity,
    depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true
  });
  function lightPool(radius, color, opacity = 0.22) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: poolTex, color, transparent: true, opacity, depthWrite: false, blending: THREE.AdditiveBlending }));
    m.rotation.x = -Math.PI / 2; m.scale.set(radius * 2, radius * 2, 1); return m;
  }
  function fmtRows(n) { return n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : (n / 1e3).toFixed(0) + 'K'; }

  /* ---------- station layout & camera framing ---------- */
  function stationPos(i) { return new THREE.Vector3(Math.sin(i * 1.15) * 9, Math.cos(i * 0.8) * 2.2, -i * 46); }

  function frame(i) {
    // side < 0 moves the camera left so the object sits to the right of the copy
    const F = { side: -6.4, h: 1.6, dist: 24, yaw: (i % 2 ? 0.16 : -0.14), look: 0 };
    if (i === 0) Object.assign(F, { side: -8.5, h: 0.5, dist: 20, yaw: -0.08 });
    if (i === 8 || i === 9) Object.assign(F, { side: -1.2, h: 2.2, dist: 27 });
    if (i === 12) Object.assign(F, { side: 0, h: 7, dist: 25, yaw: 0, look: 1.5 });
    if (i === 13) Object.assign(F, { side: 0, h: 0.5, dist: 26, yaw: 0 });
    if (S.mobile) { F.side = 0; F.dist += 9; F.h += 1.5; }
    return F;
  }

  function buildCurves() {
    const cams = [], looks = [];
    for (let i = 0; i < N; i++) {
      const p = stationPos(i), F = frame(i);
      const rot = new THREE.Euler(0, F.yaw, 0);
      cams.push(p.clone().add(new THREE.Vector3(F.side, F.h, F.dist).applyEuler(rot)));
      looks.push(p.clone().add(new THREE.Vector3(F.side * 0.94, F.look, 0).applyEuler(rot)));
    }
    camCurve = new THREE.CatmullRomCurve3(cams, false, 'centripetal');
    lookCurve = new THREE.CatmullRomCurve3(looks, false, 'centripetal');
  }

  /* ---------- environment layers (background / mid / near) ---------- */
  function buildEnvironment() {
    const r = rng(7);
    // far stars
    {
      const n = 2600, a = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { a[i * 3] = (r() - 0.5) * 520; a[i * 3 + 1] = -30 + r() * 170; a[i * 3 + 2] = 120 - r() * 900; }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(a, 3));
      const p = new THREE.Points(g, pointsMat(1.1, 0x8fa8ff, 0.5)); p.material.fog = false;
      scene.add(p); envGroups.stars = p;
    }
    // mid dust along the path
    {
      const n = 1700, a = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { const z = 40 - r() * 700; a[i * 3] = Math.sin(-z / 46 * 1.15) * 9 + (r() - 0.5) * 70; a[i * 3 + 1] = (r() - 0.5) * 34; a[i * 3 + 2] = z; }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(a, 3));
      const p = new THREE.Points(g, pointsMat(0.22, C.cyan, 0.55)); scene.add(p); envGroups.dust = p;
    }
    // near flakes (strongest parallax)
    {
      const n = 260, a = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { const z = 50 - r() * 700; a[i * 3] = Math.sin(-z / 46 * 1.15) * 9 - 7 + (r() - 0.5) * 22; a[i * 3 + 1] = (r() - 0.5) * 12; a[i * 3 + 2] = z + 14; }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(a, 3));
      const p = new THREE.Points(g, pointsMat(0.5, C.white, 0.16)); scene.add(p); envGroups.near = p;
    }
    // vertical "data columns" in the far field
    {
      const n = 240, a = new Float32Array(n * 6);
      for (let i = 0; i < n; i++) {
        let x = (r() - 0.5) * 300; if (Math.abs(x) < 26) x += Math.sign(x || 1) * 26;
        const z = 60 - r() * 760, h = 4 + r() * r() * 46;
        a.set([x, -11, z, x, -11 + h, z], i * 6);
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(a, 3));
      const l = new THREE.LineSegments(g, lineMat(C.blue, 0.22)); scene.add(l);
    }
    // floor grid fading into fog
    {
      const grid = new THREE.GridHelper(1400, 280, C.blue, C.steel);
      grid.material.transparent = true; grid.material.opacity = 0.09; grid.material.depthWrite = false;
      grid.position.set(0, -11, -320); scene.add(grid);
    }
  }

  /* ---------- labels projected from 3D ---------- */
  function label(st, local, html) {
    const el = document.createElement('div'); el.className = 'lbl'; el.innerHTML = html; labelsEl.appendChild(el);
    const L = { st, local, el, on: false, world: new THREE.Vector3() }; labelNodes.push(L); return L;
  }

  /* ---------- station builders ---------- */
  function mkStation(i, build) {
    const g = new THREE.Group(); g.position.copy(stationPos(i)); scene.add(g);
    const st = { i, g, presence: 0, labels: false, update: null };
    build(st, g); stations[i] = st; return st;
  }

  function buildStations() {
    // 0 — core
    mkStation(0, (st, g) => {
      const core = new THREE.Mesh(new THREE.IcosahedronGeometry(2.1, 4), stdMat(0x0a1430, { emissive: 0x1a3d99, emissiveIntensity: 0.22, metalness: 0.92, roughness: 0.32 }));
      const shell = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(3.3, 1)), lineMat(C.cyan, 0.55));
      const rings = new THREE.Group();
      [5.2, 6.6, 8.1].forEach((r, k) => {
        const t = new THREE.Mesh(new THREE.TorusGeometry(r, 0.018, 6, 160), new THREE.MeshBasicMaterial({ color: k === 1 ? C.amber : C.cyan, transparent: true, opacity: 0.55 }));
        t.rotation.set(Math.PI / 2 + (k - 1) * 0.35, k * 0.6, 0); rings.add(t);
      });
      const n = 900, a = new Float32Array(n * 3), rr = rng(11);
      for (let k = 0; k < n; k++) { const th = rr() * Math.PI * 2, rad = 4.6 + rr() * 4.5, y = (rr() - 0.5) * 1.2; a.set([Math.cos(th) * rad, y, Math.sin(th) * rad], k * 3); }
      const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(a, 3));
      const orbit = new THREE.Points(pg, pointsMat(0.12, C.cyan, 0.8)); orbit.rotation.x = 0.35;
      const pool = lightPool(9, C.blue, 0.25); pool.position.y = -4.5;
      g.add(core, shell, rings, orbit, pool);
      st.update = (t, p) => {
        const sp = S.reduced ? 0 : 1;
        shell.rotation.y = t * 0.12 * sp; shell.rotation.x = t * 0.05 * sp; core.rotation.y = -t * 0.08 * sp;
        rings.rotation.y = t * 0.06 * sp; rings.children[1].rotation.z = t * 0.1 * sp; orbit.rotation.y = -t * 0.04 * sp;
        g.scale.setScalar(0.85 + 0.15 * p);
      };
    });

    // 1 — pipeline arc
    mkStation(1, (st, g) => {
      const pts = [], names = ['Ingestion', 'Features', 'Calibrated ML', 'Risk scoring', 'API · UI'];
      for (let k = 0; k < 5; k++) { const a = (k / 4 - 0.5) * 2.1; pts.push(new THREE.Vector3(Math.sin(a) * 8, (k - 2) * 0.6, -Math.cos(a) * 8 + 6)); }
      const curve = new THREE.CatmullRomCurve3(pts);
      const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 160, 0.035, 8), new THREE.MeshBasicMaterial({ color: C.blue, transparent: true, opacity: 0.7 }));
      const nodes = pts.map((p, k) => {
        const m = new THREE.Mesh(new THREE.OctahedronGeometry(0.75, 0), stdMat(k === 4 ? C.amber : C.cyan, { emissiveIntensity: 0.25, flatShading: true }));
        const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.OctahedronGeometry(1.15, 0)), lineMat(C.white, 0.25));
        m.position.copy(p); e.position.copy(p); g.add(m, e);
        label(st, p.clone().add(new THREE.Vector3(0.9, 1.1, 0)), `${String(k + 1).padStart(2, '0')}<b>${names[k]}</b>`);
        return { m, e };
      });
      const pulses = [];
      for (let k = 0; k < 7; k++) { const s = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 12), new THREE.MeshBasicMaterial({ color: C.white })); g.add(s); pulses.push(s); }
      const pool = lightPool(10, C.blue, 0.16); pool.position.set(0, -3.5, 2);
      g.add(tube, pool);
      st.update = (t, p, s) => {
        pulses.forEach((m, k) => { m.position.copy(curve.getPointAt(((S.reduced ? k / 7 : t * 0.09 + k / 7)) % 1)); });
        const active = Math.min(4, Math.floor(s * 5.2));
        nodes.forEach((n, k) => {
          const on = k <= active ? 1 : 0.55;
          n.m.scale.setScalar(lerp(n.m.scale.x, on, 0.08));
          n.m.rotation.y = t * 0.4 + k; n.e.rotation.y = -t * 0.25 + k;
          n.m.material.emissiveIntensity = k === active ? 0.9 : 0.2;
        });
      };
    });

    // 2 — relational constellation
    mkStation(2, (st, g) => {
      const center = new THREE.Vector3(0, 0, 0);
      const hub = new THREE.Mesh(new THREE.SphereGeometry(1.5, 48, 48), stdMat(C.amber, { emissiveIntensity: 0.35, metalness: 0.5 }));
      const hubRing = new THREE.Mesh(new THREE.TorusGeometry(2.1, 0.02, 6, 120), new THREE.MeshBasicMaterial({ color: C.amber, transparent: true, opacity: 0.6 }));
      hubRing.rotation.x = Math.PI / 2;
      g.add(hub, hubRing);
      label(st, new THREE.Vector3(0, 2.3, 0), `application<b>307,511 · SK_ID_CURR</b>`);
      const sats = D.tables.filter(t => !t.main);
      const satPos = [], weights = [];
      const linePos = [];
      sats.forEach((t, k) => {
        const a = (k / sats.length) * Math.PI * 2 + 0.4;
        const p = new THREE.Vector3(Math.cos(a) * 7.2, Math.sin(a * 2) * 1.6, Math.sin(a) * 4.5);
        const r = 0.45 + (Math.log10(t.rows) - 6) * 0.55;
        const m = new THREE.Mesh(new THREE.SphereGeometry(r, 32, 32), stdMat(0x0c1c40, { emissive: C.blue, emissiveIntensity: 0.3, metalness: 0.85, roughness: 0.28 }));
        m.position.copy(p); g.add(m);
        const halo = new THREE.Mesh(new THREE.TorusGeometry(r + 0.35, 0.012, 6, 80), new THREE.MeshBasicMaterial({ color: C.cyan, transparent: true, opacity: 0.5 }));
        halo.position.copy(p); halo.lookAt(center); g.add(halo);
        linePos.push(p.x, p.y, p.z, 0, 0, 0);
        satPos.push(p); weights.push(t.rows);
        label(st, p.clone().add(new THREE.Vector3(0, r + 0.5, 0)), `${t.label}<b>${fmtRows(t.rows)}</b>`);
      });
      const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.Float32BufferAttribute(linePos, 3));
      g.add(new THREE.LineSegments(lg, lineMat(C.cyan, 0.25)));
      // flow particles, count per table proportional to sqrt(rows)
      const total = weights.reduce((a, b) => a + Math.sqrt(b), 0), n = 720, owner = [], ph = [], rr = rng(3);
      weights.forEach((w, k) => { const c = Math.round(n * Math.sqrt(w) / total); for (let j = 0; j < c; j++) { owner.push(k); ph.push(rr()); } });
      const fa = new Float32Array(owner.length * 3), fg = new THREE.BufferGeometry(); fg.setAttribute('position', new THREE.BufferAttribute(fa, 3));
      const flow = new THREE.Points(fg, pointsMat(0.13, C.cyan, 0.9)); g.add(flow);
      const jit = owner.map(() => [(rr() - 0.5) * 0.5, (rr() - 0.5) * 0.5, (rr() - 0.5) * 0.5]);
      const pool = lightPool(10, C.blue, 0.16); pool.position.y = -4; g.add(pool);
      st.update = (t, p) => {
        const sp = S.reduced ? 0 : 1;
        for (let k = 0; k < owner.length; k++) {
          const f = (ph[k] + t * 0.12 * sp) % 1, sPos = satPos[owner[k]], e = 1 - f;
          fa[k * 3] = sPos.x * e + jit[k][0] * e; fa[k * 3 + 1] = sPos.y * e + Math.sin(f * Math.PI) * 0.6 + jit[k][1] * e; fa[k * 3 + 2] = sPos.z * e + jit[k][2] * e;
        }
        fg.attributes.position.needsUpdate = true;
        hubRing.rotation.z = t * 0.3 * sp; hub.scale.setScalar(1 + Math.sin(t * 2) * 0.02 * sp);
        g.rotation.y = Math.sin(t * 0.1) * 0.15 * sp;
      };
    });

    // 3 — PSI bars with pruning
    mkStation(3, (st, g) => {
      const bars = [], H = 3.6, n = D.psi.top.length;
      const base = new THREE.Mesh(new THREE.BoxGeometry(n * 0.95 + 1.2, 0.06, 1.6), stdMat(0x0a1226, { emissiveIntensity: 0.05 }));
      base.position.y = -0.03; g.add(base);
      D.psi.top.forEach((d, k) => {
        const geo = new THREE.BoxGeometry(0.62, 1, 0.62); geo.translate(0, 0.5, 0);
        const m = new THREE.Mesh(geo, stdMat(d.bb ? C.coral : C.cyan, { transparent: true, opacity: 0.92, emissiveIntensity: 0.3 }));
        m.position.set((k - (n - 1) / 2) * 0.95, 0, 0); m.userData = { h: d.v * H, bb: d.bb };
        m.scale.y = 0.001; g.add(m); bars.push(m);
      });
      const thr = new THREE.Mesh(new THREE.PlaneGeometry(n * 0.95 + 1.6, 1.9), new THREE.MeshBasicMaterial({ color: C.amber, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
      thr.rotation.x = -Math.PI / 2; thr.position.y = 0.25 * H; g.add(thr);
      const thrEdge = new THREE.LineSegments(new THREE.EdgesGeometry(thr.geometry), lineMat(C.amber, 0.6)); thrEdge.rotation.copy(thr.rotation); thrEdge.position.copy(thr.position); g.add(thrEdge);
      label(st, new THREE.Vector3((n * 0.95) / 2 + 0.6, 0.25 * H, 0), `PSI<b>0.25</b>`);
      label(st, new THREE.Vector3(-(n - 1) / 2 * 0.95, 1.72458 * H + 0.5, 0), `max PSI<b>1.72</b>`);
      g.rotation.y = -0.35; g.position.y -= 2.2;
      const pool = lightPool(9, C.coral, 0.12); pool.position.y = -0.1; g.add(pool);
      st.update = (t, p, s) => {
        const prune = clamp((s - 0.35) / 0.3);
        bars.forEach((b, k) => {
          const grow = clamp(p * 1.6 - k * 0.04);
          const target = b.userData.h * grow * (b.userData.bb ? lerp(1, 0.04, prune) : 1);
          b.scale.y = Math.max(0.001, target);
          b.material.opacity = b.userData.bb ? lerp(0.92, 0.25, prune) : 0.92;
        });
        g.rotation.y = -0.35 + (S.reduced ? 0 : Math.sin(t * 0.2) * 0.08);
      };
    });

    // 4 — imbalance particle sphere
    mkStation(4, (st, g) => {
      const n = 2400, bad = Math.round(n * D.defaultRate), rr = rng(21);
      const idx = [...Array(n).keys()]; for (let i = n - 1; i > 0; i--) { const j = Math.floor(rr() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      const isBad = new Uint8Array(n); for (let k = 0; k < bad; k++) isBad[idx[k]] = 1;
      const home = new Float32Array(n * 3), pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
      const ga = Math.PI * (3 - Math.sqrt(5)), cBad = new THREE.Color(C.coral), cOk = new THREE.Color(C.blue);
      for (let k = 0; k < n; k++) {
        const y = 1 - (k / (n - 1)) * 2, r = Math.sqrt(1 - y * y), th = ga * k, R = 5 + (rr() - 0.5) * 0.7;
        home.set([Math.cos(th) * r * R, y * R, Math.sin(th) * r * R], k * 3);
        const c = isBad[k] ? cBad : cOk; col.set([c.r, c.g, c.b], k * 3);
      }
      pos.set(home);
      const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      const pts = new THREE.Points(geo, pointsMat(0.17, 0xffffff, 0.95, true)); g.add(pts);
      const inner = new THREE.Mesh(new THREE.SphereGeometry(3.2, 32, 32), stdMat(0x081430, { emissive: C.blue, emissiveIntensity: 0.15, transparent: true, opacity: 0.5 }));
      g.add(inner);
      label(st, new THREE.Vector3(0, 6.4, 0), `repaid<b>91.93%</b>`);
      label(st, new THREE.Vector3(7.2, -2.2, 0), `default<b>8.07%</b>`);
      st.update = (t, p, s) => {
        const sep = S.reduced ? clamp(s * 2) : clamp((s - 0.1) / 0.5);
        for (let k = 0; k < n; k++) {
          const hx = home[k * 3], hy = home[k * 3 + 1], hz = home[k * 3 + 2];
          if (isBad[k]) { const f = 1 + sep * 0.75; pos[k * 3] = hx * f + sep * 1.6; pos[k * 3 + 1] = hy * f; pos[k * 3 + 2] = hz * f; }
          else { const f = 1 - sep * 0.06; pos[k * 3] = hx * f; pos[k * 3 + 1] = hy * f; pos[k * 3 + 2] = hz * f; }
        }
        geo.attributes.position.needsUpdate = true;
        g.rotation.y = S.reduced ? 0.4 : t * 0.05;
      };
    });

    // 5 — 242-feature wall, 23 engineered lift out
    mkStation(5, (st, g) => {
      const cols = 22, rows = 11, sp = 0.56, n = cols * rows; // 242
      const geo = new THREE.BoxGeometry(0.42, 0.42, 0.42);
      const mesh = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ metalness: 0.4, roughness: 0.35, emissive: 0x0a1a3a, emissiveIntensity: 0.6 }), n);
      const rr = rng(42), pick = new Set(); while (pick.size < D.model.engineered) pick.add(Math.floor(rr() * n));
      const cDim = new THREE.Color(0x22314f), cOn = new THREE.Color(C.cyan), m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3(), v = new THREE.Vector3();
      const base = [];
      for (let k = 0; k < n; k++) {
        const c = k % cols, r = Math.floor(k / cols);
        base.push([(c - (cols - 1) / 2) * sp, (r - (rows - 1) / 2) * sp]);
        mesh.setColorAt(k, pick.has(k) ? cOn : cDim);
      }
      mesh.instanceColor.needsUpdate = true;
      g.add(mesh); g.rotation.set(-0.12, -0.42, 0);
      label(st, new THREE.Vector3(-(cols / 2) * sp, (rows / 2) * sp + 0.5, 0), `model input<b>242 features</b>`);
      label(st, new THREE.Vector3((cols / 2) * sp - 1, -(rows / 2) * sp - 0.6, 2.2), `engineered ft_<b>23</b>`);
      const pool = lightPool(10, C.cyan, 0.1); pool.position.y = -4; g.add(pool);
      const up = new THREE.Vector3(0, 1, 0);
      st.update = (t, p, s) => {
        const lift = S.reduced ? s : clamp(s * 1.4);
        for (let k = 0; k < n; k++) {
          const on = pick.has(k), wave = S.reduced ? 0 : Math.sin(t * 1.2 + base[k][0] * 0.6 + base[k][1] * 0.4) * 0.06;
          v.set(base[k][0], base[k][1], on ? lift * 2.4 + wave * 2 : wave);
          const s1 = on ? 1 + lift * 0.35 : 1 - lift * 0.15; sc.set(s1, s1, s1);
          q.setFromAxisAngle(up, on ? lift * Math.PI * 0.25 : 0);
          m4.compose(v, q, sc); mesh.setMatrixAt(k, m4);
        }
        mesh.instanceMatrix.needsUpdate = true;
      };
    });

    // 6 — benchmark columns
    mkStation(6, (st, g) => {
      const n = D.benchmark.length, cols = [];
      D.benchmark.forEach((d, k) => {
        const geo = new THREE.CylinderGeometry(0.55, 0.55, 1, 40); geo.translate(0, 0.5, 0);
        const chosen = !!d.chosen;
        const m = new THREE.Mesh(geo, stdMat(chosen ? C.cyan : 0x3a5488, { transparent: true, opacity: chosen ? 0.95 : 0.78, emissiveIntensity: chosen ? 0.45 : 0.12 }));
        const x = (k - (n - 1) / 2) * 1.85, z = -Math.pow(Math.abs(k - (n - 1) / 2), 1.4) * 0.45;
        m.position.set(x, 0, z); m.userData.h = Math.max(0.04, (d.auc - 0.5) * 17); m.scale.y = 0.001;
        const cap = new THREE.Mesh(new THREE.TorusGeometry(0.75, 0.015, 6, 60), new THREE.MeshBasicMaterial({ color: chosen ? C.cyan : C.white, transparent: true, opacity: chosen ? 0.9 : 0.25 }));
        cap.rotation.x = Math.PI / 2; cap.position.set(x, 0, z);
        g.add(m, cap); cols.push({ m, cap, d });
        const lb = label(st, new THREE.Vector3(x, m.userData.h + 0.7, z), `${d.m}<b>${d.approx ? '~' : ''}${d.auc.toFixed(d.auc === 0.5 ? 1 : 4)}</b>`);
        cols[k].lb = lb;
      });
      const pool = lightPool(11, C.cyan, 0.12); pool.position.y = 0.02; g.add(pool);
      g.rotation.y = -0.25; g.position.y -= 3;
      st.update = (t, p) => {
        cols.forEach((c, k) => {
          const grow = clamp(p * 1.7 - k * 0.07), e = 1 - Math.pow(1 - grow, 3);
          c.m.scale.y = Math.max(0.001, c.m.userData.h * e); c.cap.position.y = c.m.userData.h * e;
          const hi = S.highlight === k;
          c.m.material.emissiveIntensity = lerp(c.m.material.emissiveIntensity, hi ? 0.9 : (c.d.chosen ? 0.45 : 0.12), 0.12);
        });
      };
    });

    // 7 — sequential boosted trees (schematic)
    mkStation(7, (st, g) => {
      const trees = [];
      function treeGeo(depth) {
        const a = [], nodes = [];
        (function rec(x, y, w, d) { nodes.push(x, y, 0); if (d === 0) return; const cy = y - 0.9;
          a.push(x, y, 0, x - w, cy, 0, x, y, 0, x + w, cy, 0); rec(x - w, cy, w / 2, d - 1); rec(x + w, cy, w / 2, d - 1); })(0, 0, 1.3, depth);
        const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.Float32BufferAttribute(a, 3));
        const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.Float32BufferAttribute(nodes, 3));
        return [lg, pg];
      }
      const [lg, pg] = treeGeo(3);
      for (let k = 0; k < 9; k++) {
        const tg = new THREE.Group();
        const lines = new THREE.LineSegments(lg, lineMat(C.blue, 0.75));
        const nodes = new THREE.Points(pg, pointsMat(0.34, C.cyan, 0.9));
        const resid = new THREE.Mesh(new THREE.BoxGeometry(0.5, 1, 0.5).translate(0, 0.5, 0), stdMat(C.coral, { transparent: true, opacity: 0.75 }));
        const rh = 2.6 * Math.pow(0.78, k); resid.scale.y = rh; resid.position.set(0, -5.2, 0);
        tg.add(lines, nodes, resid);
        tg.position.set(k * 2.5 - 10, 2 - k * 0.12, -k * 1.4); tg.scale.setScalar(1 - k * 0.04);
        g.add(tg); trees.push({ tg, lines, nodes });
      }
      label(st, new THREE.Vector3(-10, 2.8, 0), `tree 1<b>fits the target</b>`);
      label(st, new THREE.Vector3(-10 + 8 * 2.5, 2.6 - 8 * 0.12, -8 * 1.4), `tree n<b>fits the residual</b>`);
      label(st, new THREE.Vector3(-10.6, -5.6, 0), `residual error<b>schematic</b>`);
      g.rotation.y = 0.22; g.position.x += 5;
      st.update = (t) => {
        const hot = S.reduced ? -1 : Math.floor(t * 1.6) % 9;
        trees.forEach((tr, k) => {
          const on = k === hot;
          tr.lines.material.color.setHex(on ? C.cyan : C.blue);
          tr.lines.material.opacity = on ? 1 : 0.55;
          tr.tg.position.y = 2 - k * 0.12 + (S.reduced ? 0 : Math.sin(t * 0.8 + k * 0.6) * 0.12);
        });
      };
    });

    // 8 — risk band volumes
    mkStation(8, (st, g) => {
      st.labels = false;
      const colors = [C.cyan, C.amber, C.coral], vols = [];
      D.holdout.bands.forEach((b, k) => {
        const r = Math.sqrt(b.share) * 0.3, h = b.dr * 0.19;
        const geo = new THREE.CylinderGeometry(r, r, 1, 64, 1, true); geo.translate(0, 0.5, 0);
        const m = new THREE.Mesh(geo, stdMat(colors[k], { transparent: true, opacity: 0.32, side: THREE.DoubleSide, emissiveIntensity: 0.5, depthWrite: false }));
        const top = new THREE.Mesh(new THREE.CircleGeometry(r, 64), new THREE.MeshBasicMaterial({ color: colors[k], transparent: true, opacity: 0.55, side: THREE.DoubleSide }));
        top.rotation.x = -Math.PI / 2;
        const ring = new THREE.Mesh(new THREE.TorusGeometry(r, 0.02, 6, 90), new THREE.MeshBasicMaterial({ color: colors[k] }));
        ring.rotation.x = Math.PI / 2;
        const x = (k - 1) * 5.6;
        m.position.x = top.position.x = ring.position.x = x; m.userData.h = h; m.scale.y = 0.001;
        const pool = lightPool(r * 1.8, colors[k], 0.25); pool.position.set(x, 0.01, 0);
        g.add(m, top, ring, pool); vols.push({ m, top, h });
        label(st, new THREE.Vector3(x, h + 0.8, 0), `${b.b}<b>${b.dr}% default · ${b.share}%</b>`);
      });
      g.position.y -= 2.5; g.rotation.x = 0.06;
      st.update = (t, p) => {
        vols.forEach((v, k) => {
          const grow = clamp(p * 1.6 - k * 0.12), e = 1 - Math.pow(1 - grow, 3);
          v.m.scale.y = Math.max(0.001, v.h * e); v.top.position.y = v.h * e;
        });
        g.rotation.y = S.reduced ? 0 : Math.sin(t * 0.15) * 0.12;
      };
    });

    // 9 — SHAP slabs
    mkStation(9, (st, g) => {
      st.labels = false;
      const slabs = [];
      D.shap.forEach(([f, v], k) => {
        const ft = f.startsWith('ft_');
        const geo = new THREE.BoxGeometry(1, 0.46, 0.46); geo.translate(0.5, 0, 0);
        const m = new THREE.Mesh(geo, stdMat(ft ? C.cyan : C.blue, { emissiveIntensity: ft ? 0.4 : 0.22 }));
        m.position.set(-4, 3.8 - k * 0.82, -k * 0.25); m.userData.w = v * 42; m.scale.x = 0.001;
        g.add(m); slabs.push(m);
      });
      const axis = new THREE.Mesh(new THREE.BoxGeometry(0.03, 9, 0.03), new THREE.MeshBasicMaterial({ color: C.white, transparent: true, opacity: 0.4 }));
      axis.position.set(-4, -0.1, 0); g.add(axis);
      g.rotation.y = -0.38;
      st.update = (t, p) => {
        slabs.forEach((m, k) => { const grow = clamp(p * 1.7 - k * 0.06), e = 1 - Math.pow(1 - grow, 3); m.scale.x = Math.max(0.001, m.userData.w * e); });
        g.rotation.y = -0.38 + (S.reduced ? 0 : Math.sin(t * 0.18) * 0.06);
      };
    });

    // 10 — API request path
    mkStation(10, (st, g) => {
      const gates = [-7.5, -2.5, 2.5, 7.5], gn = ['validate', 'features', 'bundle', 'response'];
      gates.forEach((x, k) => {
        const t = new THREE.Mesh(new THREE.TorusGeometry(2.1, 0.05, 12, 100), stdMat(k === 3 ? C.amber : C.cyan, { emissiveIntensity: 0.7 }));
        t.rotation.y = Math.PI / 2; t.position.x = x; g.add(t);
        const inner = new THREE.Mesh(new THREE.CircleGeometry(2.05, 64), new THREE.MeshBasicMaterial({ color: k === 3 ? C.amber : C.cyan, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false }));
        inner.rotation.y = Math.PI / 2; inner.position.x = x; g.add(inner);
        label(st, new THREE.Vector3(x, 2.7, 0), `${String(k + 2).padStart(2, '0')}<b>${gn[k]}</b>`);
      });
      label(st, new THREE.Vector3(-6.5, -3.4, 0), `422<b>invalid payload</b>`);
      const rail = new THREE.Mesh(new THREE.BoxGeometry(26, 0.02, 0.02), new THREE.MeshBasicMaterial({ color: C.blue, transparent: true, opacity: 0.5 }));
      g.add(rail);
      const packets = [], cW = new THREE.Color(C.white), cC = new THREE.Color(C.cyan), cA = new THREE.Color(C.amber), cR = new THREE.Color(C.coral);
      for (let k = 0; k < 22; k++) {
        const m = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.32, 0.32), new THREE.MeshBasicMaterial({ color: C.white, transparent: true }));
        g.add(m); packets.push({ m, ph: k / 22, bad: k % 7 === 3 });
      }
      g.rotation.y = -0.5;
      st.update = (t) => {
        packets.forEach(pk => {
          const f = (pk.ph + (S.reduced ? 0 : t * 0.06)) % 1, x = -13 + f * 26;
          let y = 0, op = 1, c = cW;
          if (pk.bad && x > -7.5) { y = -(x + 7.5) * 0.7; c = cR; op = clamp(1 - (x + 7.5) / 5); }
          else if (x > 7.5) c = cA; else if (x > -7.5) c = cC;
          pk.m.position.set(x, y, 0); pk.m.material.color.copy(c); pk.m.material.opacity = op;
          pk.m.rotation.set(t + pk.ph * 6, t * 1.3, 0);
        });
      };
    });

    // 11 — floating UI panels (schematic textures)
    mkStation(11, (st, g) => {
      const pages = ['Overview', 'Single Applicant', 'Risk Explanation', 'Batch / Portfolio'], panels = [];
      pages.forEach((name, k) => {
        const c = document.createElement('canvas'); c.width = 640; c.height = 420; const x = c.getContext('2d');
        x.fillStyle = '#0a1226'; x.fillRect(0, 0, 640, 420);
        x.strokeStyle = 'rgba(160,185,255,0.25)'; x.lineWidth = 2; x.strokeRect(1, 1, 638, 418);
        x.fillStyle = '#121d3a'; x.fillRect(0, 0, 640, 46);
        x.fillStyle = '#45e1ff'; x.font = '500 20px monospace'; x.fillText(String(k + 1).padStart(2, '0'), 20, 30);
        x.fillStyle = '#eef2fb'; x.font = '600 22px sans-serif'; x.fillText(name, 62, 31);
        x.fillStyle = 'rgba(255,181,71,0.85)'; x.font = '14px monospace'; x.fillText('decision support · schematic', 20, 400);
        const r = rng(k + 5);
        if (k === 0) { for (let j = 0; j < 3; j++) { x.fillStyle = '#16244a'; x.fillRect(20 + j * 205, 70, 190, 90); x.fillStyle = '#45e1ff'; x.fillRect(36 + j * 205, 120, 70 + r() * 80, 8); } for (let j = 0; j < 6; j++) { x.fillStyle = j % 2 ? '#101a35' : '#0d162e'; x.fillRect(20, 180 + j * 30, 600, 30); } }
        if (k === 1) { for (let j = 0; j < 6; j++) { x.fillStyle = '#16244a'; x.fillRect(20, 70 + j * 46, 280, 32); } x.fillStyle = '#ffb547'; x.beginPath(); x.arc(470, 190, 90, 0, Math.PI * 2); x.lineWidth = 16; x.strokeStyle = '#ffb547'; x.stroke(); x.fillStyle = '#eef2fb'; x.font = '600 30px sans-serif'; x.fillText('Medium', 418, 200); }
        if (k === 2) { for (let j = 0; j < 8; j++) { const w = 60 + r() * 200, up = j % 3 !== 1; x.fillStyle = up ? '#ff6b5e' : '#45e1ff'; x.fillRect(up ? 320 : 320 - w, 70 + j * 38, w, 22); } x.fillStyle = 'rgba(238,242,251,0.5)'; x.fillRect(319, 60, 2, 310); }
        if (k === 3) { const h = [30, 60, 10]; ['#45e1ff', '#ffb547', '#ff6b5e'].forEach((col, j) => { x.fillStyle = col; x.fillRect(70 + j * 180, 360 - h[j] * 4.5, 120, h[j] * 4.5); }); }
        const tex = new THREE.CanvasTexture(c); tex.encoding = THREE.sRGBEncoding; tex.anisotropy = 4;
        const m = new THREE.Mesh(new THREE.PlaneGeometry(4.8, 3.15), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.95, side: THREE.DoubleSide }));
        const a = (k - 1.5) * 0.42;
        m.position.set(Math.sin(a) * 9, (k % 2 ? 1 : -1) * 1.4, -Math.cos(a) * 9 + 9); m.lookAt(0, 0, 18);
        const edge = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), lineMat(C.cyan, 0.5)); m.add(edge);
        g.add(m); panels.push(m);
      });
      const pool = lightPool(10, C.blue, 0.14); pool.position.y = -4; g.add(pool);
      st.update = (t) => {
        panels.forEach((m, k) => { m.position.y = (k % 2 ? 1 : -1) * 1.4 + (S.reduced ? 0 : Math.sin(t * 0.7 + k) * 0.25); });
      };
    });

    // 12 — three governance pillars
    mkStation(12, (st, g) => {
      st.labels = false;
      const colors = [C.cyan, C.coral, C.amber], parts = [];
      colors.forEach((c, k) => {
        const x = (k - 1) * 7;
        const box = new THREE.Mesh(new THREE.BoxGeometry(2.2, 9, 2.2), stdMat(c, { transparent: true, opacity: 0.08, emissiveIntensity: 0.4, depthWrite: false }));
        box.position.set(x, 0.5, 0);
        const edge = new THREE.LineSegments(new THREE.EdgesGeometry(box.geometry), lineMat(c, 0.7)); edge.position.copy(box.position);
        const n = 160, a = new Float32Array(n * 3), rr = rng(k + 9), sp = [];
        for (let j = 0; j < n; j++) { a.set([x + (rr() - 0.5) * 1.8, -4 + rr() * 9, (rr() - 0.5) * 1.8], j * 3); sp.push(0.4 + rr()); }
        const pgeo = new THREE.BufferGeometry(); pgeo.setAttribute('position', new THREE.BufferAttribute(a, 3));
        const pts = new THREE.Points(pgeo, pointsMat(0.16, c, 0.9));
        const pool = lightPool(3.2, c, 0.3); pool.position.set(x, -4, 0);
        g.add(box, edge, pts, pool); parts.push({ a, sp, pgeo, n });
      });
      st.update = (t, p, s, dt) => {
        if (S.reduced) return;
        parts.forEach(P => { for (let j = 0; j < P.n; j++) { let y = P.a[j * 3 + 1] + P.sp[j] * dt * 1.2; if (y > 5) y = -4; P.a[j * 3 + 1] = y; } P.pgeo.attributes.position.needsUpdate = true; });
      };
    });

    // 13 — closing halo
    mkStation(13, (st, g) => {
      st.labels = false;
      const r1 = new THREE.Mesh(new THREE.TorusGeometry(10, 0.03, 8, 220), new THREE.MeshBasicMaterial({ color: C.cyan, transparent: true, opacity: 0.7 }));
      const r2 = new THREE.Mesh(new THREE.TorusGeometry(11.4, 0.015, 8, 220), new THREE.MeshBasicMaterial({ color: C.blue, transparent: true, opacity: 0.5 }));
      const r3 = new THREE.Mesh(new THREE.TorusGeometry(8.4, 0.012, 8, 220), new THREE.MeshBasicMaterial({ color: C.amber, transparent: true, opacity: 0.35 }));
      const core = new THREE.Mesh(new THREE.SphereGeometry(0.6, 32, 32), new THREE.MeshBasicMaterial({ color: C.white }));
      const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: dotTex, color: C.cyan, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false }));
      glow.scale.set(7, 7, 1);
      const n = 1000, a = new Float32Array(n * 3), rr = rng(99);
      for (let k = 0; k < n; k++) { const th = rr() * Math.PI * 2, rad = 9 + rr() * 3.5; a.set([Math.cos(th) * rad, Math.sin(th) * rad, (rr() - 0.5) * 1.5], k * 3); }
      const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(a, 3));
      const pts = new THREE.Points(pg, pointsMat(0.12, C.cyan, 0.7));
      r3.rotation.x = 0.5; g.add(r1, r2, r3, pts); glow.position.z = -4; g.add(glow);
      g.position.z -= 6;
      st.update = (t, p) => {
        const sp = S.reduced ? 0 : 1;
        r1.rotation.z = t * 0.05 * sp; r2.rotation.z = -t * 0.03 * sp; r2.rotation.x = Math.sin(t * 0.2) * 0.2 * sp;
        r3.rotation.z = t * 0.08 * sp; pts.rotation.z = t * 0.02 * sp;
        g.scale.setScalar(0.7 + 0.3 * p);
      };
    });
  }

  /* ---------- public API ---------- */
  const API = {
    supported: webglAvailable,
    init(canvas, labelsContainer, opts) {
      S.reduced = !!opts.reduced;
      S.mobile = window.innerWidth < 1100 || window.innerHeight < 560;
      labelsEl = labelsContainer;
      labelsOn = window.innerWidth >= 1100;
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
      renderer.setSize(window.innerWidth, window.innerHeight, false);
      renderer.setClearColor(C.bg, 1);
      renderer.outputEncoding = THREE.sRGBEncoding;
      renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;

      scene = new THREE.Scene();
      scene.fog = new THREE.FogExp2(C.bg, 0.0165);
      camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 900);

      dotTex = radialTexture([[0, 'rgba(255,255,255,1)'], [0.22, 'rgba(255,255,255,0.75)'], [0.5, 'rgba(255,255,255,0.12)'], [1, 'rgba(255,255,255,0)']]);
      poolTex = radialTexture([[0, 'rgba(255,255,255,0.9)'], [0.4, 'rgba(255,255,255,0.25)'], [1, 'rgba(255,255,255,0)']]);

      scene.add(new THREE.HemisphereLight(0x6f8fff, 0x04060d, 0.32));
      const dir = new THREE.DirectionalLight(0xffffff, 0.7); dir.position.set(10, 20, 12); scene.add(dir);
      keyLight = new THREE.PointLight(C.cyan, 1.6, 46, 1.6); scene.add(keyLight);
      rimLight = new THREE.PointLight(C.amber, 0.9, 40, 1.8); scene.add(rimLight);

      buildEnvironment();
      buildStations();
      buildCurves();
      for (let i = 0; i < N; i++) S.stS[i] = 0;
      return true;
    },
    resize() {
      if (!renderer) return;
      const w = window.innerWidth, h = window.innerHeight;
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
      const mobile = w < 1100 || h < 560;
      labelsOn = w >= 1100;
      if (mobile !== S.mobile) { S.mobile = mobile; buildCurves(); }
    },
    set(u, dolly, stS) { S.u = u; S.dolly = dolly; for (let i = 0; i < N; i++) S.stS[i] = stS[i] || 0; },
    pointer(x, y) { S.px = x; S.py = y; },
    setIntro(v) { S.intro = v; },
    highlight(k) { S.highlight = k; },
    render(time, dt) {
      if (!renderer) return;
      S.time = time;
      const u = clamp(S.u, 0, N - 1), t = u / (N - 1);
      const pos = camCurve.getPoint(t), look = lookCurve.getPoint(t);
      const frac = u - Math.floor(u), travel = Math.sin(Math.PI * frac);
      const fwd = look.clone().sub(pos).normalize();
      pos.addScaledVector(fwd, S.dolly * 3.4);                  // dolly-in while a section holds
      pos.y += travel * 3.2;                                    // crane up between environments
      const k = S.reduced ? 1 : 1 - Math.exp(-dt * 3);
      S.pxS += (S.px - S.pxS) * k; S.pyS += (S.py - S.pyS) * k;
      if (!S.reduced) { pos.x += S.pxS * 0.9; pos.y -= S.pyS * 0.55; }
      pos.z += S.intro * 46; pos.y += S.intro * 9;
      camera.position.copy(pos);
      camera.lookAt(look);
      camera.rotateZ(travel * 0.045 * (Math.floor(u) % 2 ? 1 : -1) + (S.reduced ? 0 : S.pxS * -0.01));

      keyLight.position.copy(look).add(new THREE.Vector3(4, 6, 7));
      rimLight.position.copy(look).add(new THREE.Vector3(-8, -2, -6));
      if (envGroups.dust && !S.reduced) envGroups.dust.position.y = Math.sin(time * 0.15) * 0.6;

      for (let i = 0; i < N; i++) {
        const st = stations[i], d = Math.abs(u - i);
        const vis = d < 2.2; st.g.visible = vis;
        const target = clamp(1 - d / 1.15);
        st.presence += (target - st.presence) * (S.reduced ? 1 : 1 - Math.exp(-dt * 4));
        if (vis && st.update) st.update(time, st.presence, S.stS[i], dt);
      }
      renderer.render(scene, camera);
      this.updateLabels();
    },
    updateLabels() {
      const w = window.innerWidth, h = window.innerHeight, v = new THREE.Vector3();
      for (const L of labelNodes) {
        const st = stations[L.st.i];
        const show = labelsOn && st.labels === true && st.g.visible && st.presence > 0.72 && S.intro < 0.05;
        if (show) {
          v.copy(L.local); st.g.localToWorld(v); v.project(camera);
          const inView = v.z < 1 && v.x > -1.05 && v.x < 1.05 && v.y > -1.05 && v.y < 1.05;
          if (inView) {
            const x = (v.x * 0.5 + 0.5) * w, y = (-v.y * 0.5 + 0.5) * h;
            L.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
          }
          if (inView !== L.on) { L.on = inView; L.el.classList.toggle('is-on', inView); }
        } else if (L.on) { L.on = false; L.el.classList.remove('is-on'); }
      }
    }
  };
  window.CRScene = API;
})();
