# Presentation — Intelligent Credit Risk Assessment Platform

Standalone scroll-driven 3D presentation. It does not touch the ML pipeline, API or app.

Open `index.html` directly in a browser (works from `file://`), or serve the folder:

    python -m http.server 8765   # then http://127.0.0.1:8765

- `js/data.js` — every number shown, with the repo file it comes from.
- `js/scene.js` — the single persistent Three.js scene (14 stations on one camera spline).
- `js/main.js` — scroll → camera mapping, GSAP / ScrollTrigger timelines, DOM charts.
- `vendor/` — pinned three.js r149 (UMD), GSAP 3.12.5 + ScrollTrigger. Fonts load from Google Fonts with system fallbacks.

Reduced-motion is respected; without WebGL the page falls back to a static background and all content stays readable.
Visuals marked "schematic" or "illustrative" are not experimental results.
