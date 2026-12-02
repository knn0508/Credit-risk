# 06 -> 01: Phase A follow-up (Docker 3.13 + GPU parity)
Branch agent/06-product, `improvements` merge olunub. Tam pytest (merge-dən sonra): 204 passed, 1 skipped (221 s); Docker testi ayrıca CHECK_DOCKER_PARITY=1 ilə: passed.

- Dockerfile və hf-space/Dockerfile: `python:3.12-slim` -> `python:3.13-slim`; deployment/README.md `python3.13`. Kök README.md (Agent 01) hələ "Python 3.12" deyir: sən dəyiş.
- Image build: `docker build -f deployment/Dockerfile -t credit-api:parity .` OK, 3 dəq 19 s (ilk, cache-siz), 1.79 GB. Pin-lər 3.13-də quraşdı.
- Image içində: python 3.13.18, xgboost 3.4.1 (xgboost-cpu), scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1, lightgbm 4.7.0, catboost 1.2.10, shap 0.54.1. Training: python 3.13.9 (yalnız patch fərqi), qalanı eyni.
- GPU referans: `artifacts/models/parity_ref_xgb-20261125-e5bb45f_gpu.json` (n=200, `--keep-device`, model cuda-da proqnozlaşdırılıb, giriş sətri yoxdur). gpu.lock: ilk cəhd 20 dəq timeout (Agent 04 tuturdu), ikinci cəhddə alındı, iş bitəndə silindi.
- Docker parity (3.13 CPU image, GPU-trained 3.13 bundle): max|Δ| p_raw = 0.0, p_final = 1.4e-17 (tol 1e-6) -> OK. Bundle yükləmə xətası yox. Qeyd: p_raw fərqinin tam 0 olması mümkündür (eyni ağac cəmi), lakin GPU istifadəsi nvidia-smi ilə ayrıca təsdiqlənməyib; referans faylında device="as_trained", metadata device=cuda.
- Konteyner smoke (bundle read-only mount): /health ok, /model-info 200 (242 feature), /predict 200 sample-applicants[0] ilə (p=0.2266, band High, 0.23 s, 23 törəmə feature avtomatik). Logda həssas məlumat yoxdur.
- check_cpu_parity.py kiçik düzəliş: xgboost/xgboost-cpu dist adı axtarışı (image-də "xgboost: null" göstərirdi).
- Qalan uyğunsuzluq: psycopg pin 3.2.9 (venv 3.3.9), boto3 venv-də yox: runtime-only. Blocker yoxdur.
