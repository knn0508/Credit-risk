/*
 * Project figures used by the presentation.
 * Every number below is copied from the repository; the source file is noted next to it.
 * Nothing here is estimated or invented. Illustrative visuals are flagged in the page itself.
 */
window.CR_DATA = {
  // README.md, reports/model_card_xgb-20261124-a9b6c81.md
  model: {
    version: 'xgb-20261124-a9b6c81',
    algorithm: 'XGBoost',
    features: 242,
    engineered: 23,
    seed: 42,
    calibration: 'Platt (fit on OOF)'
  },

  // docs/data/quality-report.md (row counts from Agent 02 audit of the raw files)
  tables: [
    { key: 'application_train', label: 'application_train', rows: 307511, grain: '1 row = 1 application', main: true },
    { key: 'bureau', label: 'bureau', rows: 1716428, grain: 'SK_ID_CURR → many bureau credits' },
    { key: 'bureau_balance', label: 'bureau_balance', rows: 27299925, grain: 'monthly · via SK_ID_BUREAU' },
    { key: 'previous_application', label: 'previous_application', rows: 1670214, grain: 'SK_ID_CURR → many prior loans' },
    { key: 'pos_cash', label: 'POS_CASH_balance', rows: 10001358, grain: 'monthly · SK_ID_PREV' },
    { key: 'credit_card', label: 'credit_card_balance', rows: 3840312, grain: 'monthly · SK_ID_PREV' },
    { key: 'installments', label: 'installments_payments', rows: 13605401, grain: 'payment rows · SK_ID_PREV' }
  ],
  testRows: 48744,
  defaultRate: 0.08073,

  // docs/data/drift-report.md (train vs test PSI, descriptive only)
  psi: {
    large: 13, medium: 2, stable: 214, total: 229,
    max: 1.72458,
    top: [
      { col: 'bureau_months_count_max', v: 1.72458, bb: true },
      { col: 'bureau_months_count_sum', v: 1.62508, bb: true },
      { col: 'bureau_dpd_share_mean', v: 1.58192, bb: true },
      { col: 'bureau_dpd_months_sum', v: 1.57392, bb: true },
      { col: 'bureau_dpd_months_max', v: 1.56623, bb: true },
      { col: 'bureau_months_oldest_max', v: 1.56501, bb: true },
      { col: 'bureau_dpd_share_max', v: 1.56493, bb: true },
      { col: 'bureau_dpd_severe_months_sum', v: 1.55503, bb: true },
      { col: 'bureau_has_bb_sum', v: 1.34085, bb: true },
      { col: 'bureau_amt_annuity_sum', v: 1.22985, bb: false },
      { col: 'bureau_amt_annuity_mean', v: 1.22801, bb: false },
      { col: 'amt_req_credit_bureau_mon', v: 0.42954, bb: false },
      { col: 'amt_req_credit_bureau_qrt', v: 0.28, bb: false }
    ],
    bbCoverageTrain: 35.0, bbCoverageTest: 100.0, prunedBB: 9
  },

  // reports/fairness_summary_xgb-20261124-a9b6c81.md (holdout default rate by age group)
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

  // docs/agent-handoffs/04-to-05-xgb-bundle.md (5-fold OOF ROC-AUC, same split/folds/feature set)
  benchmark: [
    { m: 'Dummy', auc: 0.5 },
    { m: 'Random Forest', auc: 0.7631 },
    { m: 'Logistic Reg.', auc: 0.767, approx: true },
    { m: 'CatBoost', auc: 0.7811 },
    { m: 'XGBoost (default)', auc: 0.7844 },
    { m: 'LightGBM', auc: 0.7851 },
    { m: 'XGBoost (tuned)', auc: 0.7869, chosen: true }
  ],

  // configs/training.yaml model_params.xgb via docs/agent-handoffs/04-to-05-xgb-bundle.md
  hyper: [
    ['max_depth', '5'], ['learning_rate', '0.05'], ['n_estimators', '900'],
    ['colsample_bytree', '0.3'], ['min_child_weight', '100'], ['reg_lambda', '5']
  ],

  // reports/holdout_xgb-20261124-a9b6c81.json
  holdout: {
    n: 61503, train: 246008,
    rocAuc: 0.790, ci: [0.783, 0.797], prAuc: 0.290, prBase: 0.081,
    brier: 0.0655, ece: 0.0021, highPrecision: 0.308, highRecall: 0.377,
    oofRocAuc: 0.787, oofPrAuc: 0.277,
    // 10 equal-count bins, calibrated: [mean predicted, observed default rate]
    reliability: [
      [0.00905, 0.00829], [0.01658, 0.01528], [0.02365, 0.02227], [0.03168, 0.03171], [0.04158, 0.03951],
      [0.05482, 0.05350], [0.07304, 0.07171], [0.10082, 0.09837], [0.15062, 0.15902], [0.30547, 0.30764]
    ],
    bands: [
      { b: 'Low', share: 30.0, dr: 1.53, lift: 0.19, rule: 'p ≤ 0.0274' },
      { b: 'Medium', share: 60.1, dr: 7.60, lift: 0.94, rule: '0.0274 < p ≤ 0.1915' },
      { b: 'High', share: 9.9, dr: 30.8, lift: 3.81, rule: 'p > 0.1915' }
    ]
  },

  // reports/holdout_xgb-20261124-a9b6c81.json shap_top25_mean_abs_log_odds (mean |SHAP|, log-odds, raw model)
  shap: [
    ['ft_ext_source_mean', 0.1916], ['ext_source_1', 0.1356], ['ft_ext_source_min', 0.1241],
    ['ft_credit_term', 0.1213], ['amt_annuity', 0.1043], ['ft_credit_goods_ratio', 0.1039],
    ['ext_source_2', 0.0990], ['ft_ext_source_prod', 0.0952], ['ext_source_3', 0.0944],
    ['name_education_type', 0.0862]
  ],

  // reports/fairness_summary_xgb-20261124-a9b6c81.md (share of group in High band, holdout default rate)
  fairness: [
    { pair: 'Age', a: '<30', aHigh: 17.9, aDr: 11.3, b: '60+', bHigh: 2.8, bDr: 5.0 },
    { pair: 'Gender (proxy)', a: 'M', aHigh: 12.9, aDr: 10.2, b: 'F', bHigh: 8.5, bDr: 7.0 },
    { pair: 'Region rating', a: 'rating 3', aHigh: 17.6, aDr: 11.0, b: 'rating 1', bHigh: 3.7, bDr: 4.7 }
  ],

  tests: 139 // README.md "Testlər" (last recorded run)
};
