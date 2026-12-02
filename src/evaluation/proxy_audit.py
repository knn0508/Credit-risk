"""Phase D helpers (holdout-free): subgroup deltas vs a baseline, SHAP group importance, proxy checks.
Statistical audit, not proof of fairness. SHAP = model behaviour, not causality."""
from __future__ import annotations

import numpy as np
import pandas as pd

V2_GROUPS = ("w_", "trend_", "prevst_", "bureauac_")


def subgroup_delta(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Two audit() tables (same group column) -> side-by-side with deltas (new - old). 'insufficient' AUC -> NaN."""
    keep = ["group", "n", "default_rate", "mean_p_cal", "calib_gap", "high_share", "auc"]
    new, old = new[keep].assign(group=new.group.astype(str)), old[keep].assign(group=old.group.astype(str))
    m = new.merge(old, on="group", how="outer", suffixes=("_new", "_old"), validate="1:1")
    for c in ("auc_new", "auc_old"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["d_high_share"] = m.high_share_new - m.high_share_old
    m["d_auc"] = m.auc_new - m.auc_old
    m["d_calib_gap"] = m.calib_gap_new - m.calib_gap_old
    return m


def parse_audit_md(text: str) -> dict:
    """Read run_audit/run_holdout markdown back: {group_col: DataFrame} from '## <group_col>' + its table."""
    out, sec, rows = {}, None, []

    def flush():
        if sec and len(rows) > 2 and sec not in out:
            df = pd.DataFrame(rows[2:], columns=rows[0])
            for c in df.columns:
                if c not in ("group", "auc"):
                    df[c] = pd.to_numeric(df[c])
            df["auc"] = df.auc.map(lambda v: v if v == "insufficient" else float(v))
            out[sec] = df

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            sec, rows = (line[3:].strip() if line.startswith("## ") else None), []
        elif line.startswith("|") and sec:
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    flush()
    return out


def disparity(table: pd.DataFrame, min_n: int = 1000) -> dict:
    """Spread across groups with n >= min_n: High-share range, AUC range, max |calibration gap|."""
    t = table[table.n >= min_n]
    auc = pd.to_numeric(t.auc, errors="coerce").dropna()
    return {"groups": int(len(t)), "high_share_range": float(t.high_share.max() - t.high_share.min()) if len(t) else float("nan"),
            "auc_range": float(auc.max() - auc.min()) if len(auc) else float("nan"),
            "max_abs_calib_gap": float(t.calib_gap.abs().max()) if len(t) else float("nan")}


def feature_group(name: str) -> str:
    for p in V2_GROUPS:
        if name.startswith(p):
            return p
    return "ft_" if name.startswith("ft_") else "v1"


def group_importance(imp: pd.Series) -> pd.DataFrame:
    """mean|SHAP| per feature -> sum / share / n_features per group (w_, trend_, prevst_, bureauac_, ft_, v1)."""
    g = imp.groupby(imp.index.map(feature_group))
    out = pd.DataFrame({"n_features": g.size(), "sum_mean_abs_shap": g.sum()})
    out["share"] = out.sum_mean_abs_shap / imp.sum()
    return out.sort_values("sum_mean_abs_shap", ascending=False)


def proxy_correlations(X: pd.DataFrame, attr: pd.Series, top: int = 10) -> pd.DataFrame:
    """Spearman rho of each numeric column with an attribute (pairwise non-null); top |rho|."""
    a = pd.Series(np.asarray(attr, float), index=X.index)
    ar = a.rank()
    rows = []
    for c in X.columns:
        x = pd.to_numeric(X[c], errors="coerce")
        m = x.notna() & a.notna()
        if m.sum() < 100 or x[m].nunique() < 2:
            continue
        rho = float(np.corrcoef(x[m].rank(), ar[m].rank())[0, 1])
        rows.append({"feature": c, "rho": rho, "n": int(m.sum())})
    df = pd.DataFrame(rows, columns=["feature", "rho", "n"])
    return df.reindex(df.rho.abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)
