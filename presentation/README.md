# Təqdimat — Intelligent Credit Risk Assessment Platform

Scroll ilə idarə olunan müstəqil 3D təqdimat. ML pipeline-a, API-yə və tətbiqə toxunmur.

`index.html`-i birbaşa brauzerdə açın (`file://` ilə işləyir) və ya qovluğu serve edin:

    python -m http.server 8765   # sonra http://127.0.0.1:8765

- `js/data.js` — göstərilən bütün rəqəmlər, hər birinin repodakı mənbə faylı ilə.
- `js/scene.js` — tək daimi Three.js səhnəsi (bir kamera trayektoriyasında 14 stansiya).
- `js/main.js` — scroll → kamera xəritələnməsi, GSAP / ScrollTrigger timeline-ları, DOM qrafikləri.
- `vendor/` — pinlənmiş three.js r149 (UMD), GSAP 3.12.5 + ScrollTrigger. Şriftlər Google Fonts-dan yüklənir, sistem şriftləri ehtiyatdır.

Reduced-motion nəzərə alınır; WebGL olmadıqda statik fon göstərilir və bütün məzmun oxunaqlı qalır.
"Sxematik" və ya "illüstrativ" işarəli vizuallar eksperimental nəticə deyil.
