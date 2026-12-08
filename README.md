# Intelligent Credit Risk Assessment Platform

Home Credit Default Risk datasetı üzərində kredit müraciətinin **defolt ehtimalını** qiymətləndirən, nəticəni
**Low / Medium / High** risk bandına çevirən, **SHAP** ilə izah verən və kredit mütəxəssisinə **qərar dəstəyi**
göstərən ML prototipi.

> **Status: yalnız demo/prototip.** Sistem avtomatik kredit təsdiqi/rədd qərarı VERMİR və real kredit qərarları üçün
> nəzərdə tutulmayıb. Risk hədləri biznes təsdiqi olmayan **fərziyyədir**. Real istifadədən əvvəl hüquqi və biznes baxışı
> məcburidir (bax [`docs/decisions/0004-business-legal-review.md`](docs/decisions/0004-business-legal-review.md)).

## Nəticələr (seçilmiş model `xgb-20261124-a9b6c81`)

| Göstərici | Dəyər |
|---|---|
| Model | XGBoost, 242 feature, Platt kalibrasiya, seed 42 |
| Holdout ROC-AUC / PR-AUC | 0.790 (CI 0.783–0.797) / 0.290 (baza 0.081) |
| Brier / ECE (holdout) | 0.0655 / 0.0021 |

| Band (hədlər fərziyyədir) | Holdout payı | Defolt dərəcəsi |
|---|---|---|
| Low (p ≤ 0.0274) | 30.0% | 1.5% |
| Medium | 60.1% | 7.6% |
| High (p > 0.1915) | 9.9% | 30.8% |

Tam hesabat: [`reports/validation_report_xgb-20261124-a9b6c81.md`](reports/validation_report_xgb-20261124-a9b6c81.md),
model card: [`reports/model_card_xgb-20261124-a9b6c81.md`](reports/model_card_xgb-20261124-a9b6c81.md).
Fairness audit statistikdir və ədalətlilik sübutu deyil; yaş, cins-proksi və region üzrə məlum fərqlər sənədləşib.

### Improvement run (2026-12-02, namizəd `xgb-frozenv2-20261202-c0b4bb4`, status: validated, approved deyil)

| | Köhnə `xgb-20261125-e5bb45f` | Yeni namizəd |
|---|---|---|
| Feature / ağac | 242 / 900 | 354 (114 v2 aqreqat) / 3178 |
| OOF ROC-AUC / PR-AUC | 0.7869 / 0.2768 | 0.7911 / 0.2840 |
| Holdout ROC-AUC (CI) / PR-AUC | 0.790 (0.783–0.797) / 0.290 | 0.795 (0.788–0.801) / 0.300 |
| Holdout Brier / ECE | 0.0655 / 0.0021 | 0.0650 / 0.0022 |

Train: RTX 4060 (CUDA), inference CPU. Holdout əvvəl baseline üçün açılıb (decisions/0005). Xülasə:
[`docs/improvement-summary.md`](docs/improvement-summary.md), təcrübələr: [`docs/improvement-log.md`](docs/improvement-log.md),
hesabat: [`reports/validation_report_xgb-frozenv2-20261202-c0b4bb4.md`](reports/validation_report_xgb-frozenv2-20261202-c0b4bb4.md).

### Portfel seqmentləri və risk etiketləri (yalnız təsviri analiz)

İdarəetmə qaydası: **"segments describe; the calibrated PD decides."** Nəzarətsiz klasterləşdirmə yalnız hər risk
bandında *kimin* olduğunu təsvir edir; `target` və `code_gender` klasterləşdirməyə daxil edilmir və klaster ID-si heç vaxt
model feature-ı və ya qərar qaydası kimi istifadə olunmur. UI səviyyəsində band etiketləri tək mənbədən
(`src/evaluation/band_labels.py`) göstərilir: `Low` → **unrisky**, `Medium` → **needs review** (insan baxışı, avtomatik rədd
deyil), `High` → **risky** (API-nin daxili `Low / Medium / High` dəyərləri dəyişmir).

| Göstərici | Dəyər |
|---|---|
| Pipeline (`role='train'`, `n = 246,008`) | `>50%` null drop (`316 → 234` ədədi feature, 5 `*_has_history` saxlanılır) → `skew > 2` üçün `log1p` (`136` sütun) → median imputer → `StandardScaler` → `KMeans(k=6, seed=42, n_init=5)` |
| 20k train silhouette (`k ∈ {4,6,8,10}`) | `k=4`: 0.0911 (max pay 53.9%) · **`k=6`: 0.0697 (seçildi, 5 əsas seqment, max pay 42.2%)** · `k=8`: 0.0383 · `k=10`: 0.0289 |
| Validation `fold 0` ROC-AUC (`n = 49,202`) | Klaster-yalnız `k=2`: **0.5072** · `k=6`: **0.5396** · `k=20`: **0.6042** vs nəzarətli XGBoost OOF: **0.7906** |
| Proksi-qərəz auditi (`>2.0x` populyasiya payı) | `age_group`, `region_rating_client`, `code_gender` üzrə `0` əsas altqrup `2.0x` həddini aşır (maksimum: `Region 1` S1-də `1.69x`) |

Tam seqment hesabatı: [`reports/segments_frozenv2.md`](reports/segments_frozenv2.md).

## Arxitektura

```
data/raw (Kaggle CSV)
   │  src/data          — audit, 6 köməkçi cədvəlin SK_ID_CURR-ə aqreqasiyası, validasiya
   ▼
data/processed/*.parquet + schema.json (data_version)
   │  src/features      — 23 ft_ feature (train və inference EYNİ kod)
   ▼
src/models              — protokol, baseline/benchmark, tuning, model bundle
   ▼
artifacts/models/<version>/   (Git-ə girmir)
   │  src/evaluation, src/explainability — OOF kalibrasiya, hədlər, holdout, SHAP, fairness
   ▼
api/ (FastAPI)  ◄──  app/ (Streamlit)  ·  deployment/ (Docker)
```

Əsas qaydalar: data leakage yoxdur; `application_test` model/hədd seçimində istifadə olunmur; fit yalnız train fold-da;
kalibrasiya və hədlər OOF-da seçilir, holdout yalnız son hesabatda bir dəfə işlədilir.

## Repo strukturu

| Yol | Məzmun |
|---|---|
| `src/data/` | inventar, audit, aqreqasiya, `build`, drift, tək-müraciət validasiyası |
| `src/features/` | `ApplicationFeatures`, `AggregateFeatures`, `Winsorizer` |
| `src/models/` | protokol (split/CV), baseline, benchmark, tuning, bundle |
| `src/evaluation/`, `src/explainability/` | metrik, kalibrasiya, hədlər, risk bandı, `band_labels`, subgroup audit, SHAP |
| `src/analysis/` | `segments.py` — train-only KMeans portfel seqmentasiyası və proksi auditi (yalnız təsviri) |
| `api/`, `app/`, `bank-website/`, `deployment/` | FastAPI, Streamlit, Demo Bank React/Vite UI, Dockerfile və compose |
| `configs/` | `data.yaml`, `training.yaml`, `risk_policy.yaml`, `feature_display_names.yaml` |
| `docs/contracts/` | data, model bundle, API və izah kontraktları |
| `docs/decisions/` | qərar qeydləri 0001–0004 |
| `docs/data/`, `docs/features/` | data dictionary, keyfiyyət və drift hesabatı, feature catalogue |
| `reports/` | validasiya, fairness, model card, OOF/holdout nəticələri |
| `tests/` | unit, evaluation, integration, smoke testlər |
| `data/`, `artifacts/` | Git-ə girmir (raw data, processed data, model bundle-ları) |

## Quraşdırma

Python 3.13 lazımdır (3.13.9 ilə train və test olunub).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Kaggle Home Credit fayllarını `data/raw/` qovluğuna qoyun (`application_train.csv`, `application_test.csv`,
`bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`,
`credit_card_balance.csv`, `installments_payments.csv`). Raw data və model faylları Git-ə daxil edilmir.

## Pipeline-ı işlətmək

```bash
# 1. Data: data/processed/*.parquet və schema.json (deterministikdir, data_version qeyd olunur)
python -m src.data.build

# 2. Modelləşdirmə (protokol configs/training.yaml-dadır; seed 42, 80/20 split, 5-fold CV)
python -m src.models.train_baseline --model logreg
python -m src.models.benchmark --models xgb --save      # bundle yazır: artifacts/models/<version>/
python -m src.models.tune                                # tuning nəticəsi artifacts/models/tuning_results.json

# 3. Validasiya (05): OOF kalibrasiya və hədd təklifi, sonra holdout (bir dəfə)
python -m src.evaluation.run_oof     artifacts/models/<version>
python -m src.evaluation.run_holdout artifacts/models/<version>
python -m src.evaluation.run_audit   artifacts/models/<version> <low_max> <medium_max> oof

# 4. Portfel seqmentləri (yalnız təsviri analiz; DuckDB v_train-də fit, v_holdout-da predict-only hesabat)
python -m src.analysis.segments --tag frozenv2
```

XGBoost və CatBoost GPU-da işləyə bilər (`device: auto`, CPU fallback var); LightGBM və LogReg CPU-dadır.
GPU nəticələri bit-bit təkrarlanmaya bilər; cihaz və kitabxana versiyaları bundle metadata-sında qeyd olunur.

**Bundle statusları:** `unvalidated` (04) → `validated` (05) → `approved` (01). `run_oof` kalibratoru və hədləri
hesablayır, amma `risk_policy.json` yaratmır və statusu dəyişmir. Bu addımı skript edir (hədlər `reports/oof_<version>.json`-dan
tam dəqiqliklə götürülür; biznes təsdiqi `pending` qalır):

```bash
python scripts/approve_bundle.py artifacts/models/<version> --approved-by "Ad Soyad"   # approved
python scripts/approve_bundle.py artifacts/models/<version>                            # yalnız validated
```

`approved` olmayan bundle API-də yalnız `ALLOW_DEV=1` ilə yüklənir, amma `risk_policy.json` hər halda lazımdır.
Bundle qaydaları: [`docs/contracts/model-bundle.md`](docs/contracts/model-bundle.md).

## API və UI

```bash
# API (:8000, lokal SQLite bank.db üçün DATABASE_URL təyin olunmamalıdır)
BUNDLE_DIR=artifacts/models/<version> uvicorn api.main:app --port 8000
# Streamlit UI (:8501, ayrı terminal)
API_URL=http://localhost:8000 streamlit run app/streamlit_app.py
# Demo Bank veb-saytı (:5173, ayrı terminal; /bank/* sorğularını :8000-ə yönləndirir)
cd bank-website/frontend && npm install && npm run dev
```

| Endpoint | Təyinat |
|---|---|
| `GET /health` | servis və bundle vəziyyəti |
| `GET /model-info` | model versiyası, metriklər, feature siyahısı, xəbərdarlıqlar |
| `POST /predict` | ehtimal, risk bandı, `prediction_id`, xəbərdarlıqlar, disclaimer |
| `POST /explain` | `/predict` + SHAP faktorları (`include_values`, `top_n` parametrləri) |
| `POST /predict/batch` | sətir-səviyyəli xəta ilə toplu qiymətləndirmə |
| `POST /bank/credit-check`, `POST /bank/apply` | Demo Bank PIN yoxlaması və yeni müraciət (`risk_band` + `risk_band_label`) |

Interaktiv sənəd: `http://localhost:8000/docs`. Törəmə `ft_*` feature-ları sorğuda göndərmək lazım deyil: API onları
train ilə eyni `src/features` kodundan hesablayır. Loglarda giriş dəyərləri və fərdi izahlar yoxdur.
Streamlit səhifələri: Overview, Single Applicant, Risk Explanation, Batch / Portfolio, Portfolio Segments (yalnız
`reports/segments_*.json` oxuyur; UI daxilində model fit edilmir).

Nümunə sorğular (sintetik, real sətir yoxdur): [`docs/data/sample-applicants.json`](docs/data/sample-applicants.json).

## Docker

```bash
MODEL_VERSION=<version> docker compose -f deployment/docker-compose.yml up --build
```

API `:8000`, UI `:8501`. Image pinlənmiş asılılıqlarla qurulur (`deployment/requirements.txt`, CPU-only), non-root işləyir,
healthcheck var. Bundle image-ə daxil deyil, read-only volume kimi qoşulur. Ətraflı: [`deployment/README.md`](deployment/README.md).

## Testlər

```bash
python -m pytest -q
```

Son yoxlamada 244 test keçib, 1 skip (Docker parity testi; CHECK_DOCKER_PARITY=1 ilə ayrıca keçib). Yoxlanmayanlar: modelin yenidən train ilə təkrarlanması və Streamlit UI-nin real
brauzerdə yoxlanması (UI yalnız Streamlit `AppTest` ilə test olunub).

## Əsas qərarlar

| Qərar | Məzmun |
|---|---|
| [0001](docs/decisions/0001-split-seed-threshold.md) | split, seed, hədd yanaşması, kitabxanalar |
| [0002](docs/decisions/0002-protected-attributes.md) | `code_gender` modeldən xaric (yalnız audit), yaş qalır və audit olunur |
| [0003](docs/decisions/0003-bureau-balance-coverage.md) | `bureau_balance` törəmə sütunları xaric (train 35% / test 100% əhatə sürüşməsi) |
| [0004](docs/decisions/0004-business-legal-review.md) | yalnız demo/prototip, Aİ çərçivəsi (GDPR / AI Act), hədlər fərziyyə |

## Məlum məhdudiyyətlər

- Zaman sütunu yoxdur: zaman əsaslı validasiya mümkün deyil; train/test paylanma sürüşməsi məlumdur (`docs/data/drift-report.md`).
- Cost matrix (FN:FP) fərziyyədir; hədlər və band payları biznes tutumu ilə uzlaşdırılmayıb.
- Model `<30` və `60+` yaş qrupları arasında real defolt fərqindən böyük band fərqi yaradır; yaşı çıxarmaq bunu azaltmır.
- SHAP model davranışını izah edir, səbəb-nəticə sübutu deyil.
- Data mənbəyi Kaggle Home Credit-dir; real məqsəd üçün lisenziya şərtləri yoxlanmalıdır.

## Necə işlənib

Layihə altı agent tərəfindən paralel hazırlanıb (orchestrator, data, features, modeling, validation, product);
hər biri öz git worktree və branch-ında işləyib, `main`-ə inteqrasiya Agent 01 tərəfindən edilib.
Qaydalar: [`CLAUDE.md`](CLAUDE.md), rol təsvirləri: [`docs/agents/`](docs/agents/), arxitektura:
[`docs/architecture/overview.md`](docs/architecture/overview.md).
