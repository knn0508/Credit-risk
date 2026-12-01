"""Skorlama məntiqi. Feature/preprocessing məntiqi təkrarlanmır: bundle-dakı model Pipeline-dır."""
import re
import uuid
from datetime import datetime, timezone

import pandas as pd

from api.bundle import Bundle
from api.schemas import Prediction


def _band(p: float, policy: dict) -> str:
    # Qayda 05-in src/evaluation/risk_bands.py funksiyasındadır; burada özbaşına yazılmır.
    from src.evaluation.risk_bands import band
    return band(p, policy["low_max"], policy["medium_max"])


def _coerce(b: Bundle, df: pd.DataFrame) -> pd.DataFrame:
    """JSON null → object dtype problemini həll edir: tipləri background (train) dtype-larına gətirir.
    Rəqəm sütununa mətn gəlsə ValueError (→ 422)."""
    ref = b.ref_dtypes()
    for c in df.columns:
        t = ref.get(c)
        if t is not None and pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t):
            df[c] = pd.to_numeric(df[c], errors="raise").astype("float64")
        elif t is not None and not pd.api.types.is_numeric_dtype(t):
            df[c] = df[c].astype(t)  # kateqorik: train dtype (null → NaN/NA)
        elif df[c].isna().all():
            df[c] = df[c].astype("float64")  # referans yoxdur, bütün-null: float NaN
    return df


def row_is_valid(b: Bundle, a: dict) -> bool:
    """DataFrame qurmadan ucuz yoxlama: background-a görə rəqəm sütunlarında rəqəm/null olmalıdır."""
    for c, t in b.ref_dtypes().items():
        v = a.get(c)
        if v is None or not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t):
            continue
        try:
            float(v)
        except (ValueError, TypeError):
            return False
    return True


def _transformers() -> list:
    """src/features-dəki stateless feature transformerlər (train ilə EYNİ kod); yeni sinif __all__-a əlavə olunsa avtomatik görünür.
    Winsorizer state saxlayır (fit train-də) → burada istifadə olunmur."""
    import src.features as F
    out = []
    for name in F.__all__:
        obj = getattr(F, name)
        if name == "Winsorizer" or not isinstance(obj, type):  # __all__ sabitlər/funksiyalar da saxlayır (FEATURE_GROUPS, ...)
            continue
        t = obj().fit(pd.DataFrame())
        out.append(t)
    return out


def _derived_names() -> list[str]:
    return [str(n) for t in _transformers() for n in t.get_feature_names_out()]


def _derive(b: Bundle, applicants: list[dict]) -> pd.DataFrame:
    """ft_* feature-ları train ilə EYNİ src/features kodundan hesablayır; yalnız bundle-ın istədikləri.
    Sorğuda artıq verilmiş ft_* dəyəri üstünlük təşkil edir. Transformerin oxuduğu xam sütun sorğuda yoxdursa NaN
    (train davranışı); lazımi sütun siyahısı transformerin özündən (KeyError) öyrənilir, əl ilə siyahı yoxdur.
    Rəqəm olmayan dəyər → ValueError (→ 422)."""
    want_set = set(b.feature_names)
    ts = [(t, [str(n) for n in t.get_feature_names_out() if str(n) in want_set]) for t in _transformers()]
    ts = [(t, w) for t, w in ts if w]
    if not ts:
        return pd.DataFrame(index=range(len(applicants)))
    cols = sorted({k for a in applicants for k in a} | want_set)
    raw = pd.DataFrame([{c: a.get(c) for c in cols} for a in applicants], columns=cols)
    ref = b.ref_dtypes()
    for c in cols:  # yumşaq tip: kateqorik/mətn sütunlar toxunulmaz, rəqəm olmayanlar transformerdə TypeError verir
        t = ref.get(c)
        if t is not None and not pd.api.types.is_numeric_dtype(t):
            continue
        try:
            raw[c] = pd.to_numeric(raw[c], errors="raise").astype("float64")
        except (ValueError, TypeError):
            if t is not None:
                raise ValueError("rəqəm sütununa mətn gəldi")
    parts = []
    for t, w in ts:
        for _ in range(len(raw.columns) + 64):  # çatışan xam sütunu NaN ilə doldur və yenidən cəhd et
            try:
                parts.append(t.transform(raw)[w])
                break
            except KeyError as e:  # d["x"] → 'x'; d[[...]] → "['a', 'b'] not in index"
                msg = str(e.args[0])
                miss = [m for m in (re.findall(r"'([^']+)'", msg) or [msg]) if m not in raw.columns]
                if not miss:
                    raise ValueError("törəmə feature üçün xam sütun tapılmadı")
                for m in miss:
                    raw[m] = float("nan")
            except TypeError as e:
                raise ValueError("xam giriş rəqəm deyil") from e
        else:
            raise ValueError("törəmə feature hesablanmadı")
    return pd.concat(parts, axis=1)


def to_frame(b: Bundle, applicants: list[dict]) -> tuple[pd.DataFrame, list[list[str]]]:
    """Sütunları feature_names sırasına salır; çatışan → NaN+warning, naməlum → ignore+warning.
    Törəmə ft_* sorğuda yoxdursa avtomatik hesablanır (xəbərdarlıq sayı ayrıca)."""
    known = set(b.feature_names)
    derived = set(_derived_names()) & known
    ft = _derive(b, applicants)
    rows, warns = [], []
    for n, a in enumerate(applicants):
        w = []
        auto = [f for f in b.feature_names if f in derived and a.get(f) is None]
        missing = [f for f in b.feature_names if f not in a and f not in derived]
        unknown = [k for k in a if k not in known and k != "SK_ID_CURR"]
        if missing:
            w.append(f"{len(missing)} çatışmayan sahə null qəbul edildi")
        if unknown:
            w.append(f"{len(unknown)} naməlum sahə nəzərə alınmadı")
        if auto:
            w.append(f"{len(auto)} törəmə (ft_) feature avtomatik hesablandı")
        row = {f: a.get(f) for f in b.feature_names}
        for f in auto:
            row[f] = ft.iloc[n][f]
        rows.append(row)
        warns.append(w)
    return _coerce(b, pd.DataFrame(rows, columns=b.feature_names)), warns


def score(b: Bundle, applicants: list[dict]) -> list[Prediction]:
    X, warns = to_frame(b, applicants)
    p = b.model.predict_proba(X)[:, 1]
    calibrated = b.use_calibrator
    if calibrated:
        p = b.calibrator.predict(p)
    now = datetime.now(timezone.utc).isoformat()
    out = []
    for pi, w in zip(p, warns):
        w = list(w) + b.warnings
        if not calibrated:
            w.append("calibrator tətbiq olunmur (yoxdur və ya metadata.calibrated!=true): xam ehtimal istifadə olunur")
        if b.dev_mode:
            w.append("DEV rejimi: bundle təsdiqlənməyib")
        out.append(Prediction(
            prediction_id=str(uuid.uuid4()), timestamp=now,
            model_version=b.metadata["model_version"],
            prediction_probability=float(pi), risk_band=_band(float(pi), b.risk_policy),
            calibrated=calibrated, warnings=w))
    return out
