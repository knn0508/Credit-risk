# 0007 — bureau annuity sütunları modeldən xaric (decisions/0003 genişlənməsi)
Status: qəbul (Agent 01), 2026-12-01. Əsas: docs/data/bureau-balance-shift-analysis.md (Agent 02).

`bureau_amt_annuity_sum/_mean` (cari 242-feature modeldə) train-də 74% null / test-də 21.6% null, PSI 1.23; train-də bureau.AMT_ANNUITY
"nazik rejim" müştərilərində 99.97% boşdur (bureau_balance ilə eyni ya-hamısı-ya-heç-nə əhatə qanunu). Eyni səbəbdən
`bureauac_active_annuity_sum` / `bureauac_closed_annuity_sum` (v2, PSI 0.98/0.96) də feature setlərinə daxil edilmir.
Qərar: configs/training.yaml `excluded_drift_prefixes`-ə `bureau_amt_annuity_`, `bureauac_active_annuity_`, `bureauac_closed_annuity_` əlavə olunur.
Nəticə: baseline dəyişir → yeni benchmark B1 (annuity-siz, GPU) ölçülür; bütün müqayisələr B1-ə qarşıdır. Köhnə bundle
(xgb-20261125-e5bb45f, annuity daxil) toxunulmazdır. Qalan sürüşmə (adversarial AUC 0.92) izolə edilməyib; qalan risk kimi qeyd olunur.
Regime flag yalnız diaqnostikadır (feature deyil) — 02-nin R2 təklifi.
