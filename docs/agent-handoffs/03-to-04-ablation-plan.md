# 03 -> 04: ablation planı (improvement run, A8-A10)
Branch `agent/03-features`. Hamısı CPU-da hazırlanıb; GPU istifadə olunmayıb; OOF ablation-lar "not run" (orkestrator GPU pass-ı).

## 1. Namizəd feature qrupları (`src/features/candidate_features.py`, defolt OFF)
`from src.features import CandidateFeatures, FEATURE_GROUPS, ALL_GROUPS, add_feature_groups`. Stateless, çəkilər a priori sabit (ext_source_1/2/3 = 2/3/4, mövcud olanlar üzrə normallaşır), TARGET-siz, ApplicationFeatures ilə eyni NaN/0-bölmə siyasəti (məxrəc<=0 -> NaN, inf yox). Defolt dəyişmir: 23 ft_ və sütun sırası eynidir (test `test_default_pipeline_unchanged_by_registry`).

| Qrup | Sütunlar | Train NaN % (50k nümunə) | Ən yaxın mövcud sütunla abs rho | Proksi riski |
|---|---|---|---|---|
| ext_weighted | ft_ext_weighted_mean, ft_ext_source_std, ft_ext_source_max | 0.05 / 12.06 / 0.05 | 0.987 (ft_ext_source_mean ilə demək olar dublikat) / 0.67 / 0.78 | yox |
| ext_x_age | ft_ext_mean_x_age, ft_ext_min_x_age | 0.05 | 0.81 / 0.91 | YAŞ proksisi (ft_age_years ilə hasil) |
| ext_x_tenure | ft_ext_mean_x_employed_years, ft_ext_mean_x_employed_age_ratio | 18.06 (staj anomaliyası NaN) | 0.95 (days_employed) / 0.94 | yaşla qismən korrelyasiyalı |
| ext_x_annuity | ft_ext_mean_x_annuity_income, ft_ext_mean_x_credit_term, ft_ext_mean_x_credit_income | 0.06 | 0.83 / 0.79 / 0.89 | yox |
| extra_ratios | ft_annuity_per_person, ft_credit_per_person, ft_children_ratio, ft_annuity_goods_ratio, ft_credit_goods_gap_income, ft_income_per_adult | <=0.09 | 0.74 / 0.84 / 0.994 (cnt_children) / 0.95 (ft_credit_term) / 0.88 / 0.89 | AİLƏ proksisi (children_ratio, *_per_person, income_per_adult) |

Qeyd: ilkin variantdakı monoton dublikatlar (1-credit/goods, 1-12*annuity/income, günlər->il) ölçülmüş |rho|=1.0 səbəbi ilə çıxarılıb. Cəmi 3+2+2+3+6 = 16 yeni feature.
Unit test statusu (`tests/unit/test_candidate_features.py`, yaşıl): defolt no-op, naməlum qrup xətası, sütun sırası registry-dən, bilinən qiymətlər, NaN/0-bölmə/inf, ext çəkilərinin yenidən normallaşması, staj anomaliyası NaN, input mutasiyası yox, real data inf yox, tək-sətir == batch paritet (joblib round-trip; hər qrup ayrıca və hamısı), mövcud ft_ dəyişməzliyi, `add_feature_groups` dublikat qoruması, removal sütunlarının mövcudluğu, konfiq/manifest emissiyası.
Proksi: 05 audit etməlidir (decisions/0002). code_gender heç bir yerdə yoxdur.

## 2. Ablation konfiqləri
```
python -m src.features.ablation_config --dry-run                  # modelsiz, hər variantın feature sayı
python -m src.features.ablation_config --out artifacts/ablation   # 18 konfiq + manifest.json (hər variantın hazır əmri)
```
18 variant: baseline; add_ext_weighted, add_ext_x_age, add_ext_x_tenure, add_ext_x_annuity, add_extra_ratios, add_all; 11 removal (drop_*). Konfiq = configs/training.yaml surəti + `feature_groups`, `drop_features`, `ablation_name` (configs/-ə toxunulmur; çıxış artifacts/ablation, Git-ə girmir).
Dry-run (ölçülmüş, modelsiz) feature sayları: baseline 242; add_ext_weighted 245; add_ext_x_age 244; add_ext_x_tenure 244; add_ext_x_annuity 245; add_extra_ratios 248; add_all 258; drop_docs_keep_3 223; drop_housing_mode_medi 214; drop_housing_medi 228; drop_raw_days_dups 238; drop_ext_min_prod 240; drop_zero_gain 213; drop_bottom10pct_gain 218; drop_bottom25pct_gain 182; drop_bottom40pct_gain 145; drop_corr099_lowgain 209; drop_corr095_lowgain 182.

## 3. Runner hook (src/models, Agent 04 tətbiq edir; mən toxunmuram)
Yalnız `add_*` variantları hook tələb edir; `--drop` artıq `benchmark.py`-da var. Minimal patch (benchmark.py main()):
```python
ap.add_argument("--feature-groups", nargs="*", default=None, help="src.features.FEATURE_GROUPS qrupları")
...
X, y, ids = load_xy(cfg)
from src.features import add_feature_groups
groups = a.feature_groups if a.feature_groups is not None else (cfg.get("feature_groups") or [])
X = add_feature_groups(X, groups)          # drop-dan ƏVVƏL; qrup boşdursa X dəyişmir
drop = list(dict.fromkeys([*a.drop, *(cfg.get("drop_features") or [])]))   # sonra a.drop əvəzinə drop
```
Eyni əlavə `tune.py`-də. `bundle.save_bundle` `feature_groups`-u metadata-ya yazmalıdır: namizəd qrup qəbul olunarsa serving (06) `add_feature_groups(df, bundle.feature_groups)` çağırmalıdır, əks halda train/inference fərqi yaranır. Bu kontrakt dəyişikliyidir, Agent 01-ə sorğu lazımdır. Canlı bundle üçün heç nə dəyişmir (feature_groups boş).
Nümunə əmrlər (manifest.json-dan):
`python -m src.models.benchmark --config artifacts/ablation/add_ext_weighted.yaml --models xgb --tag -ab-add_ext_weighted --feature-groups ext_weighted`
`python -m src.models.benchmark --config artifacts/ablation/drop_zero_gain.yaml --models xgb --tag -ab-drop_zero_gain --drop <29 sütun, manifest-də>`
Hook olmadan yalnız removal variantları işləyir.

## 4. Removal qrupları (`src/features/removal_groups.py`), hamısı "unmeasured"
Siyahı və əsas: docs/features/selection-analysis.md. Shell: `--drop $(python -m src.features.removal_groups drop_zero_gain)`. Birləşmə: `removal_columns("a","b")`. Bütün sütunlar cari 242 feature setdə mövcuddur (test ilə).

## 5. Tövsiyə olunan GPU pass sırası (bir job bir anda)
baseline (B0 təkrarı, 0.7869 / 0.2768) -> 5 add_* -> add_all -> drop_zero_gain, drop_docs_keep_3, drop_housing_mode_medi, drop_raw_days_dups, drop_corr099_lowgain, drop_bottom25pct_gain -> qalan removal -> qəbul olunanların birləşməsi. Qəbul meyarı improvement-log ilə eynidir. Holdout bu mərhələdə YOX.

## 6. A10 (spec)
docs/features/new-aggregate-features-spec.md: kod yoxdur; 02-nin real sütun adları gələndən sonra `FEATURE_GROUPS`-a əlavə (w, trend, prevst, bureauac).

## 7. Məhdudiyyətlər
- Importance bir seed / bir fold; data-driven removal qrupları statik snapshot-dır.
- ft_ext_weighted_mean ft_ext_source_mean ilə |rho|=0.987: ablation-da fayda verməyə bilər.
