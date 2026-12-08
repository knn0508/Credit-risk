/*
 * Project figures used by the presentation.
 * Every number below is copied from the repository; the source file is noted next to it.
 * Nothing here is estimated or invented. Illustrative visuals are flagged in the page itself.
 *
 * Model status (improvement run, branch `improvements`, 2026-12-01/02):
 *  - xgb-frozenv2-20261202-c0b4bb4 = APPROVED (technical) and LIVE since 2026-12-02
 *    (metadata.json validation_status 'approved'; risk_policy_version '...-provisional'; business sign-off pending;
 *     bank-website/Handoff.md 'Update 2026-12-02'; deployment confirmed by the user 2026-12-03)
 *  - previous bundle = xgb-20261125-e5bb45f (old reports name it xgb-20261124-a9b6c81; metrics identical)
 */
window.CR_DATA = {
  // docs/improvement-summary.md, reports/model_card_xgb-frozenv2-20261202-c0b4bb4.md,
  // docs/agent-handoffs/04-to-05-candidate.md
  model: {
    version: 'xgb-frozenv2-20261202-c0b4bb4',
    status: 'approved (technical), live; thresholds provisional',
    live: 'xgb-frozenv2-20261202-c0b4bb4',
    approvedOn: '2026-12-02',   // bank-website/Handoff.md
    algorithm: 'XGBoost',
    features: 354,          // 240 base + 114 v2 aggregates
    base: 240,              // v1 columns + 23 ft_ (after 0007 annuity exclusion)
    engineered: 23,         // ft_ features
    v2: 114,                // w_ 57 · trend_ 9 · prevst_ 25 · bureauac_ 23
    v2Groups: { w: 57, trend: 9, prevst: 25, bureauac: 23 },
    trees: 3178,
    seed: 42,
    calibration: 'Platt (fit on OOF)',
    old: { version: 'xgb-20261125-e5bb45f', features: 242, trees: 900 }
  },

  // docs/data/quality-report.md (row counts from Agent 02 audit of the raw files)
  tables: [
    { key: 'application_train', label: 'application_train', rows: 307511, grain: '1 sətir = 1 müraciət', main: true },
    { key: 'bureau', label: 'bureau', rows: 1716428, grain: 'SK_ID_CURR → çox bureau krediti' },
    { key: 'bureau_balance', label: 'bureau_balance', rows: 27299925, grain: 'aylıq · SK_ID_BUREAU ilə' },
    { key: 'previous_application', label: 'previous_application', rows: 1670214, grain: 'SK_ID_CURR → çox əvvəlki kredit' },
    { key: 'pos_cash', label: 'POS_CASH_balance', rows: 10001358, grain: 'aylıq · SK_ID_PREV' },
    { key: 'credit_card', label: 'credit_card_balance', rows: 3840312, grain: 'aylıq · SK_ID_PREV' },
    { key: 'installments', label: 'installments_payments', rows: 13605401, grain: 'ödəniş sətirləri · SK_ID_PREV' }
  ],
  testRows: 48744,
  defaultRate: 0.08073,

  // docs/data/data-dictionary-v2.md (116 new columns), docs/data/db.md (DuckDB store)
  v2: {
    newCols: 116, usedInModel: 114, windows: [3, 6, 12],
    db: { file: 'data/credit.duckdb', trainCols: 347, testCols: 346 }
  },

  // docs/data/drift-report.md (train vs test PSI, descriptive only)
  // drop: 'bb' = bureau_balance derivatives (decision 0003); 'ann' = bureau annuity (decision 0007, improvement run)
  psi: {
    large: 13, medium: 2, stable: 214, total: 229,
    max: 1.72458,
    top: [
      { col: 'bureau_months_count_max', v: 1.72458, drop: 'bb' },
      { col: 'bureau_months_count_sum', v: 1.62508, drop: 'bb' },
      { col: 'bureau_dpd_share_mean', v: 1.58192, drop: 'bb' },
      { col: 'bureau_dpd_months_sum', v: 1.57392, drop: 'bb' },
      { col: 'bureau_dpd_months_max', v: 1.56623, drop: 'bb' },
      { col: 'bureau_months_oldest_max', v: 1.56501, drop: 'bb' },
      { col: 'bureau_dpd_share_max', v: 1.56493, drop: 'bb' },
      { col: 'bureau_dpd_severe_months_sum', v: 1.55503, drop: 'bb' },
      { col: 'bureau_has_bb_sum', v: 1.34085, drop: 'bb' },
      { col: 'bureau_amt_annuity_sum', v: 1.22985, drop: 'ann' },
      { col: 'bureau_amt_annuity_mean', v: 1.22801, drop: 'ann' },
      { col: 'amt_req_credit_bureau_mon', v: 0.42954, drop: null },
      { col: 'amt_req_credit_bureau_qrt', v: 0.28, drop: null }
    ],
    bbCoverageTrain: 35.0, bbCoverageTest: 100.0, prunedBB: 9, prunedAnn: 2,
    // docs/data/bureau-balance-shift-analysis.md §1, §2.1, §2.4 (customer-level regime)
    regime: { fullTrain: 35.00, fullTest: 99.98, thinAnnuityNull: 99.97 },
    // docs/decisions/0007-exclude-bureau-annuity.md (v2 annuity columns, PSI)
    bureauacAnnuityPsi: [0.98, 0.96]
  },

  // docs/data/adversarial-validation.md §1 (train vs test, LightGBM, 5-fold; diagnostic only)
  adversarial: [
    { set: 'bütün sütunlar', auc: 0.9694 },
    { set: 'bureau_balance-sız', auc: 0.9560 },
    { set: 'bb + annuity-siz', auc: 0.9215 }
  ],

  // reports/fairness_summary_xgb-20261124-a9b6c81.md (holdout default rate by age group;
  // same holdout rows in reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_holdout.md)
  ageDefault: [
    { g: '<30', v: 11.3 }, { g: '30–39', v: 9.6 }, { g: '40–49', v: 7.6 }, { g: '50–59', v: 6.4 }, { g: '60+', v: 5.0 }
  ],

  // docs/features/eda-leakage-report.md (univariate AUC, signal only; 0.5 = no signal)
  univariate: [
    { f: 'ft_ext_source_mean', auc: 0.284, ft: true },
    { f: 'ft_ext_source_min', auc: 0.309, ft: true },
    { f: 'ft_ext_source_prod', auc: 0.330, ft: true },
    { f: 'ext_source_2', auc: 0.344, ft: false },
    { f: 'ext_source_3', auc: 0.351, ft: false },
    { f: 'ext_source_1', auc: 0.418, ft: false },
    { f: 'days_birth', auc: 0.583, ft: false },
    { f: 'ft_credit_goods_ratio', auc: 0.569, ft: true }
  ],

  // docs/improvement-log.md B1-07..B1-23 (6 candidate + 11 removal groups, all rejected)
  featureTrials: { candidateGroups: 6, removalGroups: 11 },

  // ORIGINAL benchmark, 242 features: docs/agent-handoffs/04-to-05-xgb-bundle.md (5-fold OOF ROC-AUC)
  benchmark: [
    { m: 'Dummy', auc: 0.5 },
    { m: 'Random Forest', auc: 0.7631 },
    { m: 'Logistic Reg.', auc: 0.767, approx: true },
    { m: 'CatBoost', auc: 0.7811 },
    { m: 'XGBoost (default)', auc: 0.7844 },
    { m: 'LightGBM', auc: 0.7851 },
    { m: 'XGBoost (tuned)', auc: 0.7869, chosen: true }
  ],

  // Improvement run, 354 features, fixed iterations, 5 seeds: docs/improvement-log.md C1-01..C1-07,
  // docs/agent-handoffs/04-to-05-candidate.md. Acceptance bar: ΔAUC ≥ +0.001 or ΔPR ≥ +0.003.
  improveBench: [
    { m: 'XGBoost tuned', auc: 0.7911, pr: 0.2840, chosen: true },
    { m: 'LightGBM tuned', auc: 0.7908, pr: 0.2835 },
    { m: 'CatBoost default', auc: 0.7846, pr: 0.2779 },
    { m: 'Ensemble · weighted', auc: 0.7914, pr: 0.2847, ens: true },
    { m: 'Ensemble · stacking', auc: 0.7914, pr: 0.2848, ens: true },
    { m: 'Ensemble · average', auc: 0.7907, pr: 0.2848, ens: true }
  ],

  // configs/training_frozen_v2_proposal.yaml (Optuna xgb-b2-frozen-v2 trial41), rounded
  hyper: [
    ['max_depth', '6'], ['learning_rate', '0.0103'], ['n_estimators', '3178'],
    ['colsample_bytree', '0.311'], ['subsample', '0.853'], ['min_child_weight', '9.55'],
    ['reg_lambda', '10.76'], ['reg_alpha', '5.02'], ['gamma', '1.29']
  ],
  // docs/agent-handoffs/04-to-01-phaseB2.md, docs/improvement-log.md B2-00..B2-02, A5, A6
  tuning: { trials: 96, complete: 70, pruned: 26, seeds: 4, dAuc: 0.0017, dPr: 0.0035, eceWeighted: '0.11–0.27' },

  // Improvement waterfall, OOF ROC-AUC: docs/improvement-summary.md, docs/improvement-log.md (B0, B1-01, B1-06, B2-01, C1-01)
  // deltas d = 'What worked' table of docs/improvement-summary.md (measured vs each step's own control, so not exact differences of the bars);
  // holdout (reports/holdout_xgb-frozenv2-20261202-c0b4bb4.json) shown separately — not an OOF step
  waterfall: [
    { l: 'Köhnə baseline · 242', v: 0.7869 },
    { l: 'annuity çıxarıldı (0007)', v: 0.7867, d: '−0.0002' },
    { l: '+ v2 aqreqatlar', v: 0.7895, txt: '0.7894–0.7895', d: '+0.0028' },
    { l: '+ Optuna tuning', v: 0.7911, d: '+0.0017' },
    { l: 'Holdout (ayrı ölçü)', v: 0.7946, holdout: true }
  ],

  // reports/holdout_xgb-frozenv2-20261202-c0b4bb4.json (candidate), reports/oof_xgb-frozenv2-20261202-c0b4bb4.json,
  // docs/improvement-summary.md (OOF 5 seeds), docs/agent-handoffs/05-to-01-phaseD2.md
  holdout: {
    n: 61503, train: 246008,
    rocAuc: 0.7946, ci: [0.7882, 0.8012], prAuc: 0.2995, prBase: 0.081,
    brier: 0.06504, ece: 0.0022, highPrecision: 0.317, highRecall: 0.392,
    oofRocAuc: 0.7911, oofPrAuc: 0.2840,
    thresholds: [0.026554, 0.194462],
    // 10 equal-count bins, calibrated (reliability_cal): [mean predicted, observed default rate]
    reliability: [
      [0.00921, 0.00667], [0.01625, 0.01658], [0.02293, 0.02195], [0.03067, 0.03106], [0.04030, 0.03837],
      [0.05317, 0.04862], [0.07161, 0.07008], [0.09987, 0.10309], [0.15173, 0.15415], [0.31274, 0.31675]
    ],
    bands: [
      { b: 'Low', share: 30.0, dr: 1.50, lift: 0.19, rule: 'p ≤ 0.026554' },
      { b: 'Medium', share: 60.0, dr: 7.43, lift: 0.92, rule: '0.026554 < p ≤ 0.194462' },
      { b: 'High', share: 10.0, dr: 31.7, lift: 3.93, rule: 'p > 0.194462' }
    ]
  },
  // old approved baseline, same holdout: baseline_holdout block of the candidate json + docs/improvement-summary.md
  holdoutOld: {
    rocAuc: 0.7900, ci: [0.7832, 0.7969], prAuc: 0.2904, brier: 0.06549, ece: 0.0021,
    oofRocAuc: 0.7869, oofPrAuc: 0.2768, highPrecision: 0.308, highRecall: 0.377
  },

  // reports/holdout_xgb-frozenv2-20261202-c0b4bb4.json shap_top25_mean_abs_log_odds (mean |SHAP|, log-odds, raw model, holdout 5000 rows)
  shap: [
    ['ft_ext_source_mean', 0.2823], ['ext_source_1', 0.1117], ['ft_credit_term', 0.1078],
    ['ft_credit_goods_ratio', 0.1007], ['amt_annuity', 0.0944], ['ext_source_3', 0.0836],
    ['ext_source_2', 0.0831], ['name_education_type', 0.0823], ['ft_ext_source_min', 0.0670],
    ['ft_ext_source_prod', 0.0656]
  ],
  // reports/shap_proxy_xgb-frozenv2-20261202-c0b4bb4.json (top1_share, group shares; train SHAP = holdout SHAP per 05-to-01-phaseD2.md)
  shapGroups: { v2Share: 19.5, top1Share: 6.8, strongestV2: 'bureauac_active_util', strongestV2Rank: 11 },

  // reports/subgroups_xgb-frozenv2-20261202-c0b4bb4_holdout.md (share of group in High band, holdout default rate)
  fairness: [
    { pair: 'Yaş', a: '<30', aHigh: 17.8, aDr: 11.3, b: '60+', bHigh: 2.8, bDr: 5.0 },
    { pair: 'Gender (proksi)', a: 'M', aHigh: 12.7, aDr: 10.2, b: 'F', bHigh: 8.6, bDr: 7.0 },
    { pair: 'Region reytinqi', a: 'reytinq 3', aHigh: 17.2, aDr: 11.0, b: 'reytinq 1', bHigh: 3.7, bDr: 4.7 }
  ],
  // reports/validation_report_xgb-frozenv2-20261202-c0b4bb4.md §6 (High-share spread, pp, old → new)
  fairnessGap: { age: [14.1, 15.0], gender: [4.3, 4.1], region: [13.9, 13.5], ageCalib: 0.002, v2GenderAuc: 0.64, v2AgeR2: 0.18 },

  // docs/agent-handoffs/06-to-01-phaseE.md
  // docs/agent-handoffs/segments-handoff-antigravity.md §6.1 (merged into `deployment`, not live; tests re-run after the merge)
  tests: 255, testsSkipped: 1,
  latency: { old: { p50: 178, p95: 199 }, new: { p50: 236, p95: 305 } },
  parity: 6.3e-7,

  // reports/segments_frozenv2.json (holdout n=61,503, predict-only); names are plain-Azerbaijani versions of `persona`;
  // why = top distinguishing feature, median vs holdout (reports/segments_frozenv2.md §4)
  segments: [
    { id: 'S1', why: 'əvvəlki müraciət: 0 (hamıda 3)', name: 'İlk dəfə gələnlər', n: 3169, share: 5.15, dr: 5.71, pd: 5.65, low: 44.15, med: 50.49, high: 5.36 },
    { id: 'S2', why: 'ən iri mal: 450 min (hamıda 205 min)', name: 'Təkrar, iri məbləğli', n: 15489, share: 25.18, dr: 6.85, pd: 6.84, low: 36.05, med: 56.52, high: 7.43 },
    { id: 'S3', why: 'kartlı ay, son 12: 11 (hamıda 0)', name: 'Aktiv kredit kartı', n: 12158, share: 19.77, dr: 7.84, pd: 7.73, low: 29.28, med: 62.13, high: 8.59 },
    { id: 'S4', why: 'əvvəlki kredit cəmi: 144 min (hamıda 429 min)', name: 'Az tarixçə, kiçik məbləğ', n: 26058, share: 42.37, dr: 8.25, pd: 8.33, low: 28.37, med: 61.21, high: 10.42 },
    { id: 'S5', why: 'Köhnə POS gecikməsi; 83%-də yalnız kiçik borc', name: 'POS-da köhnə borc qalığı', n: 205, share: 0.33, dr: 16.59, pd: 12.80, low: 13.66, med: 66.83, high: 19.51 },
    { id: 'S6', why: 'gecikən ödəniş, son 6 ay: 2 (hamıda 0)', name: 'Hissəli ödənişi gecikdirən', n: 4424, share: 7.19, dr: 13.22, pd: 13.47, low: 10.90, med: 65.96, high: 23.15 }
  ],
  // same report, fold0_comparison (validation fold 0, n=49,202)
  clusterVsModel: [
    { m: 'Yalnız klaster, k=2', auc: 0.5072 },
    { m: 'Yalnız klaster, k=6', auc: 0.5396 },
    { m: 'Yalnız klaster, k=20', auc: 0.6042 },
    { m: 'XGBoost (nəzarətli)', auc: 0.7906, chosen: true }
  ],
  // plain-language names for the feature charts (code name stays in the tooltip)
  featureNames: {
    ft_ext_source_mean: 'Xarici skorların ortası', ft_ext_source_min: 'Ən zəif xarici skor', ft_ext_source_prod: 'Xarici skorların hasili',
    ext_source_1: 'Xarici skor 1', ext_source_2: 'Xarici skor 2', ext_source_3: 'Xarici skor 3', days_birth: 'Yaş',
    ft_credit_goods_ratio: 'Kredit / mal qiyməti', ft_credit_term: 'Kreditin müddəti', amt_annuity: 'Aylıq ödəniş', name_education_type: 'Təhsil'
  }
};
