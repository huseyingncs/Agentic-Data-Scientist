from typing import Any, Dict, Optional
import pandas as pd
import hashlib


def infer_target_column(df: pd.DataFrame) -> Optional[str]:
    """
    Heuristic target inference:
      - prefer common target-like column names
      - else last column if it has relatively low cardinality
    """
    candidates = ["target", "label", "class", "y", "outcome"]
    lower_map = {c.lower(): c for c in df.columns}
    for k in candidates:
        if k in lower_map:
            return lower_map[k]

    last = df.columns[-1]
    uniq = df[last].nunique(dropna=True)
    n = len(df)
    if n > 0 and (uniq <= 50 or (uniq / max(n, 1) < 0.05)):
        return last
    return None


def is_classification_target(series: pd.Series) -> bool:
    if series.dtype == "object" or str(series.dtype).startswith("category"):
        return True
    uniq = series.nunique(dropna=True)
    return uniq <= 50


def dataset_fingerprint(df: pd.DataFrame, target: str) -> str:
    cols = ",".join(df.columns.astype(str).tolist())
    dtypes = ",".join([f"{c}:{str(df[c].dtype)}" for c in df.columns])
    shape = f"{df.shape[0]}x{df.shape[1]}"
    base = f"{shape}|{target}|{cols}|{dtypes}"

    digest = hashlib.md5(base.encode("utf-8")).hexdigest()[:12]
    return f"fp_{digest}"


def profile_dataset(df: pd.DataFrame, target: str) -> Dict[str, Any]:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset columns.")

    y = df[target]
    profile: Dict[str, Any] = {}

    profile["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}
    profile["columns"] = df.columns.astype(str).tolist()

    missing = (df.isna().mean() * 100).round(2).to_dict()
    profile["missing_pct"] = {str(k): float(v) for k, v in missing.items()}

    profile["target"] = str(target)
    profile["target_dtype"] = str(y.dtype)
    profile["is_classification"] = bool(is_classification_target(y))

    # Feature types
    X = df.drop(columns=[target])
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.astype(str).tolist()
    cat_cols = [c for c in X.columns.astype(str).tolist() if c not in numeric_cols]

    profile["n_numeric"] = len(numeric_cols)
    profile["n_categorical"] = len(cat_cols)
    profile["total_missing_pct"] = round(float(df.isna().mean().mean() * 100), 2)
    profile["n_classes"] = int(y.nunique(dropna=True)) if profile["is_classification"] else None

    high_card_cats = [
        c for c in cat_cols
        if df[c].nunique(dropna=True) > 50
    ]

    constant_cols = [
        c for c in df.columns.astype(str).tolist()
        if df[c].nunique(dropna=True) <= 1
    ]

    profile["high_cardinality_categoricals"] = high_card_cats
    profile["n_high_cardinality_categoricals"] = len(high_card_cats)
    profile["constant_columns"] = constant_cols
    profile["n_constant_columns"] = len(constant_cols)

    profile["feature_types"] = {"numeric": numeric_cols, "categorical": cat_cols}
    profile["n_unique_by_col"] = {
        str(c): int(df[c].nunique(dropna=True)) for c in df.columns.astype(str)
    }

    estimated_ohe_dim = sum(
        int(df[c].nunique(dropna=True)) for c in cat_cols
    )
    profile["estimated_ohe_dim"] = int(estimated_ohe_dim)

    notes = []
    if profile["shape"]["rows"] < 1000:
        notes.append("Small dataset (<1000 rows): prefer simpler models / guard against overfitting.")
    if profile["shape"]["cols"] > 100:
        notes.append("High dimensionality (>100 columns): watch one-hot expansion and overfitting.")
    if profile["total_missing_pct"] > 10:
        notes.append("Overall missingness is notable (>10%): review imputation strategy carefully.")
    if len(high_card_cats) > 0:
        notes.append(
            f"High-cardinality categorical features detected: {', '.join(high_card_cats[:5])}"
        )
    if len(constant_cols) > 0:
        notes.append(
            f"Constant/near-constant columns detected: {', '.join(constant_cols[:5])}"
        )
    if estimated_ohe_dim > 100:
        notes.append("Estimated one-hot expansion is large (>100): watch memory usage and overfitting.")

    profile["notes"] = notes

    # Class balance if classification
    if profile["is_classification"]:
        vc = y.value_counts(dropna=False)
        profile["class_counts"] = {str(k): int(v) for k, v in vc.items()}
        if len(vc) >= 2:
            ratio = float(vc.max() / max(vc.min(), 1))
        else:
            ratio = 1.0
        profile["imbalance_ratio"] = round(ratio, 3)
        if ratio >= 3.0:
            profile["notes"].append(
                "Imbalance detected (ratio >= 3.0): prioritise macro metrics / balanced accuracy."
            )
    else:
        profile["class_counts"] = None
        profile["imbalance_ratio"] = None
        profile["notes"].append(
            "Non-classification target detected: this template focuses on classification."
        )

    return profile