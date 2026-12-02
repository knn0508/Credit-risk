# 06 -> 01: Phase A (A11, A12, A14)
Branch `agent/06-product`. Python 3.13.9, CPU only (GPU istifadə olunmayıb), Docker daemon işləmir.

## Dəyişikliklər
**A11 ensemble (decisions/0006)**
- `api/ensemble.py` (yeni): `load_ensemble`, `EnsembleModel` (`predict_proba(X)->(n,2)`, ona görə `service.score` dəyişməyib), average / weighted (weights cəmi 1, yoxlanır) / stack (meta_model.predict_proba). Komponent faylı yoxdur / yol bundle-dan kənardadır / naməlum type / bilinməyən `shap_component` -> `BundleError` (API 503, çökmür).
- `api/bundle.py`: `metadata.ensemble` açarı yoxdursa köhnə yol (model.joblib) dəyişməz. Bütün xgboost estimatorlarına inference üçün `device="cpu"` təyin olunur (köhnə bundle daxil; nəticə fərqi yoxdur, testlə sübut).
- Komponent giriş qaydası (0006 qeyri-müəyyən idi, mənim şərhim): komponent Pipeline-dırsa xam feature_names alır; əks halda bundle-ın `preprocessor.joblib` çıxışı; `feature_names_path` varsa preprocessor ÇIXIŞ adlarından alt çoxluq (preprocessor yoxdursa xam adlar).
- SHAP: `metadata.shap_component` (yoxdursa: ən çox çəkili tree komponent; average -> siyahıda birinci tree; stack -> |meta əmsal|). Tree komponent yoxdursa `/explain` 503. Cavabda `explained_component` və `explanation.note`-a "Ansambl: izah yalnız 'xgb' komponentinə aiddir (xam log-odds), bütün ansambla yox." əlavə olunur.
- `/model-info`: `ensemble: {type, shap_component, components:[{name, algorithm, weight}]}` (köhnə bundle: `null`). `weight`: average 1/n; weighted weight; stack meta-LogReg əmsalı (log-odds, çəki deyil).

**A12 yeni feature-lar**
- `api/service.py`: `_derived_names()` və `_derive()` artıq `src.features.__all__`-dan (Winsorizer xaric) transformerləri kəşf edir; əl ilə xam sütun siyahısı (`need`) silindi: transformerin oxuduğu çatışan xam sütun KeyError-dan öyrənilib NaN ilə doldurulur. Beləliklə 03 yeni `ft_*` sinfi `__all__`-a əlavə etsə və ya bundle-a yeni xam aqreqat sütunu girsə API kodu dəyişmir (yalnız bundle `feature_names.json` qərar verir). Rəqəm olmayan xam dəyər -> ValueError -> 422 (əvvəlki kimi).
- `deployment/check_bundle_inputs.py` (yeni): bundle feature_names ↔ `docs/data/sample-schema.json` ↔ src/features əhatə hesabatı. Baseline: 219 xam, 23 törəmə, 0 çatışan, 11 sxemdə olub bundle-da istifadə olunmayan.
- Sxem/sample generasiyası: `src/data/sample.py` (Agent 02-nin) artıq data-driven (processed train + schema.json) və modeldən asılı deyil; bundle yeni xam sütun əlavə edərsə 02 `python -m src.data.sample` işlətməlidir. Mən `docs/data/sample-*.json`-a toxunmadım (yeni sütun yoxdur).

**A14 CPU parity**
- `deployment/check_cpu_parity.py`: `make-reference` (training mühitində; `--keep-device` GPU referansı üçün) və `check` (image-də). Referans yalnız p_raw/p_final + versiyaları saxlayır; giriş sətirləri JSON-a yazılmır (background.parquet-in ilk N sətri indeksə görə götürülür). Yükləmə xətası -> `BLOCKER` çıxışı, rc=2, workaround yoxdur. Pin ↔ quraşdırılmış ↔ bundle.library_versions ↔ referans env müqayisəsi çap olunur.
- Docker testi: `tests/integration/test_cpu_parity.py::test_docker_image_loads_bundle_with_pinned_versions` (`CHECK_DOCKER_PARITY=1`, `BUNDLE_DIR`, `PARITY_REF` env; default SKIP). Əl ilə əmr skriptin docstring-indədir.

## Test nəticələri
- Yeni: `tests/integration/test_ensemble.py` (15: average, weighted, stack, alt çoxluq, çatışan komponent faylı, pis weights, naməlum shap_component, /model-info, default shap_component, predict+explain 3 tip, kalibrator blenddən sonra, köhnə mock bundle dəyişməz, REAL baseline xgb-20261125-e5bb45f dəyişməz + CPU), `test_cpu_parity.py` (4 + 1 skip), `tests/unit/test_derive.py` (+2). Sintetik bundle: `tests/mock/make_ensemble.py` (xgboost CPU + sklearn, tmp_path).
- Tam `python -m pytest -q`: 162 passed, 1 skipped (Docker testi) in 196 s; əvvəlki 141 yaşıldır.
- Lokal CPU parity (baseline `xgb-20261125-e5bb45f`, Docker-siz): referans da CPU-dan olduğu üçün max|Δ|=0 (tautoloji). GPU↔CPU müqayisəsi YOXDUR: mən GPU istifadə edə bilmərəm. TODO Agent 04/01: trening mühitində `python deployment/check_cpu_parity.py make-reference --bundle <b> --out ref.json --keep-device` (GPU referans), sonra `check`.
- Docker: NOT RUN (daemon işləmir: `dockerDesktopLinuxEngine` pipe yoxdur).

## Versiya pin uyğunsuzluqları (deployment/requirements.txt vs training)
| lib | training | pin | status |
|---|---|---|---|
| xgboost | 3.4.1 | `xgboost-cpu==3.4.1` | uyğun (CPU wheel, eyni versiya; import adı `xgboost`) |
| scikit-learn | 1.9.1 | 1.9.1 | uyğun |
| numpy | 2.5.5 | 2.5.5 | uyğun |
| pandas | 3.1.1 | 3.1.1 | uyğun |
| lightgbm / catboost | 4.7.0 / 1.2.10 | eyni | uyğun |
| joblib, scipy, shap, pyarrow | 1.6.0, 1.18.1, 0.54.1, 26.0.1 | eyni | uyğun |
| **python** | **3.13.9** | `deployment/Dockerfile` və `hf-space/Dockerfile`: `python:3.12-slim`; README "3.12" | **UYĞUNSUZ** |
| psycopg | - | 3.2.9 | training venv-də 3.3.9 (runtime-only, bundle-a təsir etmir) |
| boto3 | - | 1.40.0 | training venv-də yoxdur (runtime-only) |
Python 3.12 image-də 3.13-də pickle-lənmiş bundle yüklənməsi Docker-də YOXLANMAYIB. Tövsiyə: Dockerfile-ı `python:3.13-slim`-ə keçir (mən dəyişmədim: build yoxlaya bilmirəm və hf-space ayrıca deploydur), sonra Docker parity testini işlət; yüklənməzsə BLOCKER.

## Kontrakt dəyişikliyi sorğuları (docs/contracts/prediction-api.md, Agent 01)
1. `GET /model-info`: yeni optional `ensemble` (`{type: average|weighted|stack, shap_component: str|null, components:[{name, algorithm, weight: float|null}]}`), köhnə bundle-da `null`.
2. `POST /explain` cavabı: yeni optional `explained_component: str|null` (ensemble-də SHAP-ın aid olduğu komponent). `explanation_space` = həmin komponentin xam log-odds-u, ansamblın deyil, kalibrasiyadan əvvəl.
3. docs/contracts/model-bundle.md-yə (decisions/0006 əlavəsi): komponent giriş qaydası (yuxarıdakı şərhim), `metadata.shap_component`, `weighted` weights cəmi 1 (yükləmədə tələb olunur), ensemble bundle-da `model.joblib` tələb olunmur.
4. `src/` tərəfi (Agent 05/04): `ShapExplainer` yalnız `Pipeline(pre, clf)` qəbul edir; ensemble üçün API `Pipeline([("pre", preprocessor), ("clf", component)])` qurur (fit olunmur). Komponent `feature_names_path` alt çoxluğu istifadə edirsə SHAP dəstəklənmir (503).

## Risklər
- xgboost GPU->CPU `predict_proba` fərqi 1e-6 həddindən böyük ola bilər; yalnız GPU referansı ilə ölçülə bilər (yuxarıda TODO).
- CatBoost/LightGBM komponentləri sintetik testdə yoxdur (yalnız xgboost + sklearn); catboost GPU-da öyrədilmiş modelin CPU inference-i real bundle ilə yoxlanmalıdır.
