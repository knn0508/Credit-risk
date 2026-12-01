"""A9: feature selection ANALİZİ (CPU, n_jobs=4, GPU YOXDUR). Holdout və application_test istifadə olunmur.
1) gain importance: XGBoost (cfg model_params) CPU fit, YALNIZ train-hissənin CV fold-0 train alt-hissəsində.
2) korrelyasiya: train-hissədən 50k nümunədə Spearman; |rho|>=0.90 klasterləri.
İşə sal: python notebooks/eda/selection_analysis.py   (cwd = worktree)
Çıxış: docs/features/selection_importance.csv, docs/features/selection_corr_pairs.csv
"""
import time
import numpy as np
import pandas as pd

from src.models import benchmark, protocol
from src.models.train_baseline import load_xy

OUT = "docs/features"
cfg = protocol.load_config()
seed = cfg["random_seed"]
X, y, ids = load_xy(cfg)
split = protocol.make_split(ids, y, seed, cfg["holdout_size"])
tr = ids.isin(set(split["train_ids"])).to_numpy()
Xt, yt = X[tr].reset_index(drop=True), y[tr].reset_index(drop=True)
k, a, b = next(protocol.cv_folds(yt, seed, cfg["cv_folds"]))   # fold 0
Xa, ya = Xt.iloc[a], yt.iloc[a]
print("train-part", len(Xt), "fold0-train", len(Xa), "features", Xt.shape[1], flush=True)

t0 = time.time()
est = benchmark.make("xgb", Xa, seed, {**cfg["model_params"]["xgb"], "n_jobs": 4}, device="cpu")
est.fit(Xa, ya)
booster = est[-1].get_booster()
names = list(est[:-1].get_feature_names_out())
booster.feature_names = names
gain = booster.get_score(importance_type="gain")
tgain = booster.get_score(importance_type="total_gain")
cover = booster.get_score(importance_type="weight")
print("fit s", round(time.time() - t0), flush=True)
imp = pd.DataFrame({"feature": names})
imp["avg_gain"] = imp.feature.map(gain).fillna(0.0)
imp["total_gain"] = imp.feature.map(tgain).fillna(0.0)
imp["splits"] = imp.feature.map(cover).fillna(0).astype(int)
imp["gain_share"] = imp.total_gain / imp.total_gain.sum()
imp["nan_rate_trainpart"] = imp.feature.map(Xt.isna().mean()).round(4)
imp = imp.sort_values("total_gain", ascending=False).reset_index(drop=True)
imp["rank"] = imp.index + 1
imp["cum_share"] = imp.gain_share.cumsum()
imp.to_csv(f"{OUT}/selection_importance.csv", index=False, float_format="%.6g")

num = Xt.select_dtypes("number")
s = num.sample(50000, random_state=seed)
cor = s.corr(method="spearman").abs()
iu = np.triu_indices(len(cor), 1)
pairs = pd.DataFrame({"a": cor.index[iu[0]], "b": cor.columns[iu[1]], "abs_rho": cor.values[iu]})
pairs = pairs[pairs.abs_rho >= 0.90].sort_values("abs_rho", ascending=False)
pairs.to_csv(f"{OUT}/selection_corr_pairs.csv", index=False, float_format="%.4f")
print("pairs>=0.90:", len(pairs), flush=True)
print(imp.head(25).to_string())
