"""Render docs/data/adversarial-validation.md from data/interim/adversarial.json. Usage: python -m src.data.adversarial_report"""
import json
from pathlib import Path

SET_NOTES = {
    "all": "all columns of processed_v2 (base + new)",
    "no_bureau_balance9": "all minus the 9 bureau_balance columns (decisions/0003)",
    "base_only": "base (v1) columns only, incl. the 9",
    "new_only": "the 116 new v2 columns only",
    "no_bb9_no_new": "base minus the 9 (= current model feature pool before the model's own exclusions)",
    "no_bb9_no_annuity": "all minus the 9 and minus bureau annuity columns (`bureau_amt_annuity_*`, `bureauac_*_annuity_sum`)",
    "no_bb9_no_annuity_no_new": "base minus the 9 and minus `bureau_amt_annuity_*`",
}


def render():
    j = json.loads(Path("data/interim/adversarial.json").read_text(encoding="utf-8"))
    L = ["# Adversarial validation train vs test (Agent 02, task A3)",
         "Reproduce: `python -m src.data.adversarial && python -m src.data.adversarial_report` (CPU only).",
         f"Label = is_test (train {j['rows']['train']:,} vs test {j['rows']['test']:,}), {j['n_features']} features of `data/processed_v2` "
         f"(no TARGET, no SK_ID_CURR), LightGBM CPU {j['params']['n_estimators']} trees, lr {j['params']['learning_rate']}, "
         f"{j['threads']} threads, 5-fold stratified, seed 42; runtime {j['runtime_seconds']} s.",
         "**Diagnostic only**: no sample weights, no row selection and no feature selection are derived from it; test stays out of model/threshold choice (CLAUDE.md). "
         "AUC 0.5 = train and test indistinguishable; near 1 = a model can tell them apart.", "",
         "## 1. CV AUC by feature set", "| feature set | n features | AUC mean | std | folds | note |", "|---|---|---|---|---|---|"]
    for k, v in j["cv_auc"].items():
        L.append(f"| {k} | {v['n_features']} | **{v['mean']:.4f}** | {v['std']:.4f} | {', '.join(f'{x:.4f}' for x in v['folds'])} | {SET_NOTES.get(k, '')} |")
    L += ["", "## 2. Top drifting features (full fit on all columns)",
          "Gain share = share of total gain of the adversarial model; univariate AUC = how well that single column separates train from test (NaN as its own low value, folded to >=0.5).",
          "", "| rank | column | gain share | univariate AUC | new v2 group |", "|---|---|---|---|---|"]
    for i, r in enumerate(j["top_gain_importance"][:20], 1):
        L.append(f"| {i} | `{r['column']}` | {r['gain_share']:.4f} | {r['univariate_auc']:.4f} | {r['new_v2_group'] or '-'} |")
    L += ["", "Top univariate separators:", "", "| column | univariate AUC | new v2 group |", "|---|---|---|"]
    for r in j["top_univariate_auc"][:15]:
        L.append(f"| `{r['column']}` | {r['univariate_auc']:.4f} | {r['new_v2_group'] or '-'} |")
    L += ["", "## 3. Do the new v2 columns drift?", f"Total gain share of the 116 new columns in the full adversarial model: **{j['new_total_gain_share']:.4f}**.", "",
          "| group | n | max univariate AUC | mean univariate AUC | total gain share |", "|---|---|---|---|---|"]
    for g, v in j["new_group_summary"].items():
        L.append(f"| {g} | {v['n']} | {v['max_univariate_auc']:.4f} | {v['mean_univariate_auc']:.4f} | {v['gain_share_total']:.4f} |")
    L += ["", "Ten new columns with the highest univariate AUC:", "", "| column | group | univariate AUC | gain share |", "|---|---|---|---|"]
    for r in j["new_columns"][:10]:
        L.append(f"| `{r['column']}` | {r['group']} | {r['univariate_auc']:.4f} | {r['gain_share']:.5f} |")
    c = j["cv_auc"]
    L += ["", "## 4. Reading (diagnostic, no action derived here)",
          f"- Train and test are almost perfectly separable ({c['all']['mean']:.3f} with everything). The 9 bureau_balance columns and the bureau annuity columns are the strongest single separators "
          f"(section 2; see `bureau-balance-shift-analysis.md` for the cause: a customer-level bureau data regime that is 35% of bureau holders in train, ~100% in test).",
          f"- Removing the 9 (decisions/0003) only lowers AUC to {c['no_bureau_balance9']['mean']:.3f}; additionally removing the annuity columns gives {c['no_bb9_no_annuity']['mean']:.3f}. "
          "A very high AUC remains after that, so the population difference is NOT limited to those columns. Which other columns carry it was not isolated in this run "
          "(high-gain columns such as `bureau_days_credit_enddate_max`, `bureau_days_credit_min`, `amt_req_credit_bureau_*` have univariate AUC near 0.5 but high gain, i.e. the signal is in interactions/missingness patterns); not run: iterative drop-top-k, per-regime adversarial models.",
          f"- New v2 columns: `w_*` (max univariate AUC {j['new_group_summary']['w']['max_univariate_auc']:.3f}), `trend_*` ({j['new_group_summary']['trend']['max_univariate_auc']:.3f}) and `prevst_*` "
          f"({j['new_group_summary']['prevst']['max_univariate_auc']:.3f}) show little drift on their own. The only drifting new columns are `bureauac_active_annuity_sum` / `bureauac_closed_annuity_sum` (annuity regime proxy); "
          f"the gain share of `bureauac_*` ({j['new_group_summary']['bureauac']['gain_share_total']:.3f}) is almost entirely those two. "
          f"Adding all non-annuity new columns moves the no-bb9/no-annuity set from {c['no_bb9_no_annuity_no_new']['mean']:.4f} to {c['no_bb9_no_annuity']['mean']:.4f} (+{c['no_bb9_no_annuity']['mean'] - c['no_bb9_no_annuity_no_new']['mean']:.4f}).",
          "- Caveat: this AUC says nothing about predictive validity of the credit-risk model; it says train-based scores may not transfer unchanged to a test-like population.",
          "- Hyperparameters were fixed a priori (not tuned); fold AUCs vary by <= 0.003, so differences below ~0.003 are noise."]
    Path("docs/data/adversarial-validation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote docs/data/adversarial-validation.md")


if __name__ == "__main__":
    render()
