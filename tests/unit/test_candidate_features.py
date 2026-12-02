"""A8 namizəd qruplar: defolt OFF, NaN/0-bölmə, inf yoxdur, TARGET-siz, paritet (tək sətir == batch), sütun adları unikal."""
import io

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import ALL_GROUPS, FEATURE_GROUPS, AggregateFeatures, ApplicationFeatures, CandidateFeatures, add_feature_groups
from src.features.candidate_features import EXT_WEIGHTS, group_columns
from src.features.application_features import FEATURE_NAMES
from src.features.aggregate_features import FEATURE_NAMES_B

PATH = "data/processed/application_train.parquet"


@pytest.fixture(scope="module")
def data():
    try:
        d = pd.read_parquet(PATH).set_index("sk_id_curr")
    except FileNotFoundError:
        pytest.skip("processed data yoxdur")
    return d.sample(2000, random_state=42).drop(columns="target")


def toy(**kw):
    base = dict(amt_credit=[100.0], amt_income_total=[50.0], amt_annuity=[10.0], amt_goods_price=[80.0],
                days_birth=[-10958.0], days_employed=[-3652.0], cnt_fam_members=[2.0], cnt_children=[1.0],
                days_last_phone_change=[-730.0], days_registration=[-1000.0], days_id_publish=[-500.0], ext_source_1=[0.5], ext_source_2=[0.6], ext_source_3=[0.7])
    base.update({k: [v] for k, v in kw.items()})
    d = pd.DataFrame(base)
    for i in range(2, 22):
        d[f"flag_document_{i}"] = 0
    for s in ("hour", "day", "week", "mon", "qrt", "year"):
        d[f"amt_req_credit_bureau_{s}"] = 0.0
    return d


def test_default_off_is_noop(data):
    assert CandidateFeatures().fit(data).transform(data).shape == (len(data), 0)
    assert add_feature_groups(data, []) is data
    assert add_feature_groups(data, ()) is data
    # cari 23 ft_ dəyişməyib
    assert len(FEATURE_NAMES) + len(FEATURE_NAMES_B) == 23


def test_registry_unique_and_no_clash_with_existing():
    cols = [c for g in ALL_GROUPS for c in FEATURE_GROUPS[g]]
    assert len(cols) == len(set(cols))
    assert not set(cols) & set(FEATURE_NAMES) | set(cols) & set(FEATURE_NAMES_B)
    assert all(c.startswith("ft_") for c in cols)


def test_unknown_group_raises():
    with pytest.raises(ValueError):
        CandidateFeatures(["nope"]).fit(toy())


def test_column_order_follows_registry_not_input():
    assert group_columns(["extra_ratios", "ext_weighted"]) == group_columns(["ext_weighted", "extra_ratios"])


def test_known_values():
    o = CandidateFeatures(ALL_GROUPS).fit(toy()).transform(toy()).iloc[0]
    w = EXT_WEIGHTS
    assert o.ft_ext_weighted_mean == pytest.approx((.5 * 2 + .6 * 3 + .7 * 4) / 9)
    assert o.ft_ext_mean_x_age == pytest.approx(0.6 * 30.0, rel=1e-3)
    assert o.ft_credit_goods_gap_income == pytest.approx((100 - 80) / 50)
    assert o.ft_income_per_adult == pytest.approx(50 / (2 - 1))
    assert o.ft_annuity_goods_ratio == pytest.approx(10 / 80)
    assert o.ft_children_ratio == pytest.approx(0.5)
    assert o.ft_ext_mean_x_credit_term == pytest.approx(0.6 * 10)


def test_nan_and_zero_division():
    d = toy(amt_income_total=0.0, amt_annuity=0.0, amt_goods_price=0.0, cnt_fam_members=0.0,
            ext_source_1=np.nan, ext_source_2=np.nan, ext_source_3=np.nan, days_employed=365243.0)
    o = CandidateFeatures(ALL_GROUPS).fit(d).transform(d).iloc[0]
    assert o.isna().all()  # heç bir inf / saxta 0 yoxdur
    assert not np.isinf(o.to_numpy(dtype=float)).any()


def test_weighted_renormalises_over_available():
    d = toy(ext_source_1=np.nan, ext_source_2=0.4, ext_source_3=0.8)
    o = CandidateFeatures(["ext_weighted"]).fit(d).transform(d).iloc[0]
    assert o.ft_ext_weighted_mean == pytest.approx((0.4 * 3 + 0.8 * 4) / 7)
    d1 = toy(ext_source_1=np.nan, ext_source_2=0.4, ext_source_3=np.nan)
    o1 = CandidateFeatures(["ext_weighted"]).fit(d1).transform(d1).iloc[0]
    assert o1.ft_ext_weighted_mean == pytest.approx(0.4) and np.isnan(o1.ft_ext_source_std)


def test_employed_anomaly_propagates_nan():
    d = toy(days_employed=365243.0)
    o = CandidateFeatures(["ext_x_tenure"]).fit(d).transform(d).iloc[0]
    assert o.isna().all()


def test_no_target_needed_and_input_not_mutated(data):
    before = data.copy()
    assert "target" not in data.columns
    CandidateFeatures(ALL_GROUPS).fit(data).transform(data)
    pd.testing.assert_frame_equal(before, data)


def test_real_data_no_inf_and_nulls_reported(data):
    o = CandidateFeatures(ALL_GROUPS).fit(data).transform(data)
    assert list(o.columns) == group_columns(ALL_GROUPS) and o.index.equals(data.index)
    assert not np.isinf(o.to_numpy()).any()
    assert (o.notna().mean() > 0.3).all()


def roundtrip(o):
    b = io.BytesIO(); joblib.dump(o, b); b.seek(0); return joblib.load(b)


@pytest.mark.parametrize("groups", [[g] for g in ALL_GROUPS] + [ALL_GROUPS])
def test_single_row_equals_batch(data, groups):
    t = roundtrip(CandidateFeatures(groups).fit(data))
    batch = t.transform(data)
    for i in (0, 7, 1999):
        pd.testing.assert_frame_equal(t.transform(data.iloc[[i]]), batch.iloc[[i]], check_exact=True)


def test_add_feature_groups_keeps_existing_columns_and_rejects_duplicates(data):
    out = add_feature_groups(data, ["ext_weighted"])
    assert list(out.columns[:len(data.columns)]) == list(data.columns)
    assert out.shape[1] == data.shape[1] + 3
    with pytest.raises(ValueError):
        add_feature_groups(out, ["ext_weighted"])


def test_existing_features_unchanged_by_candidates(data):
    base = pd.concat([ApplicationFeatures().fit(data).transform(data), AggregateFeatures().fit(data).transform(data)], axis=1)
    again = pd.concat([ApplicationFeatures().fit(add_feature_groups(data, ALL_GROUPS)).transform(add_feature_groups(data, ALL_GROUPS)),
                       AggregateFeatures().fit(data).transform(data)], axis=1)
    pd.testing.assert_frame_equal(base, again, check_exact=True)


# --- A9 removal qrupları + ablation konfiqləri ---
def test_removal_groups_valid_and_safe():
    from src.features.removal_groups import REMOVAL_GROUPS, removal_columns
    assert all(len(set(v)) == len(v) and v for v in REMOVAL_GROUPS.values())
    assert all("code_gender" not in v for v in REMOVAL_GROUPS.values())
    assert removal_columns("drop_docs_keep_3") == [f"flag_document_{i}" for i in range(2, 22) if i != 3]
    with pytest.raises(ValueError):
        removal_columns("nope")


def test_removal_columns_exist_in_current_feature_matrix():
    from src.features.removal_groups import REMOVAL_GROUPS
    from src.models import protocol
    from src.models.train_baseline import load_xy
    try:
        X, _, _ = load_xy(protocol.load_config())
    except FileNotFoundError:
        pytest.skip("processed data yoxdur")
    for n, cols in REMOVAL_GROUPS.items():
        assert not [c for c in cols if c not in X.columns], n


def test_ablation_emit_and_commands(tmp_path):
    import json, yaml
    from src.features.ablation_config import emit, variants
    m = emit(str(tmp_path))
    names = [v["name"] for v in m]
    assert names[0] == "baseline" and "add_all" in names and len(names) == len(set(names)) == len(variants())
    b = yaml.safe_load((tmp_path / "baseline.yaml").read_text(encoding="utf-8"))
    assert b["feature_groups"] == [] and b["drop_features"] == [] and b["use_ft"] is True
    a = [x for x in m if x["name"] == "add_ext_weighted"][0]
    assert "--feature-groups ext_weighted" in a["command"] and a["n_added"] == 3
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))


def test_default_pipeline_unchanged_by_registry(data):
    """03-ün canlı bundle-ı üçün: defolt ft_ sütunları və sırası dəyişməyib."""
    base = pd.concat([ApplicationFeatures().fit(data).transform(data), AggregateFeatures().fit(data).transform(data)], axis=1)
    assert list(base.columns) == FEATURE_NAMES + FEATURE_NAMES_B and base.shape[1] == 23
