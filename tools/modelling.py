from typing import Any, Dict, List, Tuple, Optional

import pandas as pd
import numpy as np

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    StratifiedKFold,
    RandomizedSearchCV,
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


# ---------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------

def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except Exception:
        return default


# ---------------------------------------------------------------------
# encoding / preprocessing
# ---------------------------------------------------------------------

def get_encoding_strategy(
    profile: Dict[str, Any],
    encoding_mode: Optional[str] = None,
) -> Dict[str, Any]:
    high_card_cats = set(profile.get("high_cardinality_categoricals", []))
    estimated_ohe_dim = int(profile.get("estimated_ohe_dim", 0) or 0)
    rows = int(profile.get("shape", {}).get("rows", 0) or 0)

    auto_compact = bool(high_card_cats) or estimated_ohe_dim > 100

    if encoding_mode == "compact_ohe":
        use_compact_ohe = True
    elif encoding_mode == "standard_ohe":
        use_compact_ohe = False
    else:
        use_compact_ohe = auto_compact

    min_frequency = 2 if rows < 200 else 0.01
    max_categories = 25 if estimated_ohe_dim > 500 else 50

    return {
        "compact_ohe_applied": bool(use_compact_ohe),
        "high_cardinality_detected": bool(high_card_cats),
        "high_cardinality_columns": sorted(list(high_card_cats)),
        "estimated_ohe_dim_before": estimated_ohe_dim,
        "handle_unknown": "infrequent_if_exist" if use_compact_ohe else "ignore",
        "min_frequency": min_frequency if use_compact_ohe else None,
        "max_categories": max_categories if use_compact_ohe else None,
        "encoding_mode_used": encoding_mode or "auto",
    }


def make_numeric_only_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fallback profile that drops all categorical columns from preprocessing.
    Useful when OHE or categorical handling becomes unstable.
    """
    new_profile = dict(profile)
    feature_types = dict(profile.get("feature_types", {}))
    feature_types["categorical"] = []
    feature_types["numeric"] = list(profile.get("feature_types", {}).get("numeric", []))
    new_profile["feature_types"] = feature_types

    new_profile["high_cardinality_categoricals"] = []
    new_profile["n_high_cardinality_categoricals"] = 0
    new_profile["estimated_ohe_dim"] = 0

    notes = list(new_profile.get("notes", []))
    notes.append("Fallback applied: numeric-only preprocessing used after categorical handling failure.")
    new_profile["notes"] = notes

    new_profile["encoding_strategy"] = {
        "compact_ohe_applied": False,
        "high_cardinality_detected": False,
        "high_cardinality_columns": [],
        "estimated_ohe_dim_before": int(profile.get("estimated_ohe_dim", 0) or 0),
        "handle_unknown": None,
        "min_frequency": None,
        "max_categories": None,
        "fallback_mode": "numeric_only",
        "encoding_mode_used": "numeric_only_fallback",
    }

    return new_profile


def build_preprocessor(
    profile: Dict[str, Any],
    encoding_mode: Optional[str] = None,
) -> ColumnTransformer:
    num_cols = profile["feature_types"]["numeric"]
    cat_cols = profile["feature_types"]["categorical"]

    strategy = get_encoding_strategy(profile, encoding_mode=encoding_mode)

    numeric_transformer = SkPipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True)),
    ])

    try:
        if strategy["compact_ohe_applied"]:
            ohe = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=strategy["min_frequency"],
                max_categories=strategy["max_categories"],
                sparse_output=False,
            )
        else:
            ohe = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
    except TypeError:
        try:
            if strategy["compact_ohe_applied"]:
                ohe = OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=strategy["min_frequency"],
                    max_categories=strategy["max_categories"],
                    sparse=False,
                )
            else:
                ohe = OneHotEncoder(
                    handle_unknown="ignore",
                    sparse=False,
                )
        except TypeError:
            ohe = OneHotEncoder(
                handle_unknown="ignore",
                sparse=False,
            )

    categorical_transformer = SkPipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------
# model selection
# ---------------------------------------------------------------------

def select_models(profile: Dict[str, Any], seed: int = 42) -> List[Tuple[str, Any]]:
    rows = profile["shape"]["rows"]
    cols = profile["shape"]["cols"]
    imb = float(profile.get("imbalance_ratio") or 1.0)
    class_weight = "balanced" if imb >= 3.0 else None

    candidates: List[Tuple[str, Any]] = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=2000, class_weight=class_weight)),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                n_jobs=-1,
                class_weight=class_weight,
            ),
        ),
    ]

    if rows <= 50000:
        candidates.append(("GradientBoosting", GradientBoostingClassifier(random_state=seed)))

    if rows <= 20000 and cols <= 200:
        candidates.append(("SVC_RBF", SVC(kernel="rbf", probability=True, class_weight=class_weight)))

    return candidates


# ---------------------------------------------------------------------
# threshold tuning
# ---------------------------------------------------------------------

def _binary_holdout_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    minority_label: Any,
    majority_label: Any,
) -> Dict[str, Any]:
    labels = [majority_label, minority_label]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if cm.shape != (2, 2):
        return {
            "minority_precision": 0.0,
            "minority_recall": 0.0,
            "minority_f1": 0.0,
            "majority_precision": 0.0,
            "majority_recall": 0.0,
            "majority_f1": 0.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
            "false_positive_count": 0,
            "false_negative_count": 0,
            "binary_confusion_matrix_majority_first": cm.tolist(),
        }

    tn, fp = cm[0]
    fn, tp = cm[1]

    minority_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    minority_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    minority_f1 = (
        2 * minority_precision * minority_recall / (minority_precision + minority_recall)
        if (minority_precision + minority_recall) > 0
        else 0.0
    )

    majority_precision = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    majority_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    majority_f1 = (
        2 * majority_precision * majority_recall / (majority_precision + majority_recall)
        if (majority_precision + majority_recall) > 0
        else 0.0
    )

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "minority_precision": float(minority_precision),
        "minority_recall": float(minority_recall),
        "minority_f1": float(minority_f1),
        "majority_precision": float(majority_precision),
        "majority_recall": float(majority_recall),
        "majority_f1": float(majority_f1),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "false_positive_count": int(fp),
        "false_negative_count": int(fn),
        "binary_confusion_matrix_majority_first": cm.tolist(),
    }


def _make_threshold_grid(grid_mode: str) -> List[float]:
    if grid_mode == "recall_focused":
        return [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
    if grid_mode == "precision_focused":
        return [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]
    return [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]


def find_best_threshold(
    y_true: np.ndarray,
    y_proba_pos: np.ndarray,
    classes: np.ndarray,
    majority_label: Optional[Any] = None,
    objective: str = "balanced_accuracy",
    minority_precision_floor: Optional[float] = None,
    grid_mode: str = "standard",
) -> Tuple[float, np.ndarray]:
    """
    Backward-compatible threshold search.

    Old tests call:
        find_best_threshold(y_true, y_proba, classes)

    New code can call with:
        majority_label=..., objective=..., minority_precision_floor=..., grid_mode=...
    """
    neg_label = classes[0]
    pos_label = classes[1]

    if majority_label is None:
        majority_label = neg_label
    minority_label = pos_label if pos_label != majority_label else neg_label

    best_threshold = 0.50
    best_score = -1e18
    best_pred = np.where(y_proba_pos >= best_threshold, pos_label, neg_label)
    best_metrics_summary = None

    for thr in _make_threshold_grid(grid_mode):
        y_pred_thr = np.where(y_proba_pos >= thr, pos_label, neg_label)

        bal_acc = balanced_accuracy_score(y_true, y_pred_thr)
        f1_macro_val = f1_score(y_true, y_pred_thr, average="macro", zero_division=0)

        per_class = _binary_holdout_metrics(
            y_true=y_true,
            y_pred=y_pred_thr,
            minority_label=minority_label,
            majority_label=majority_label,
        )

        minority_precision = per_class["minority_precision"]
        minority_recall = per_class["minority_recall"]
        false_positive_rate = per_class["false_positive_rate"]

        if objective == "minority_recall_priority":
            if minority_precision_floor is not None and minority_precision < minority_precision_floor:
                score = -1000.0 + minority_precision
            else:
                score = (
                    0.55 * minority_recall
                    + 0.20 * minority_precision
                    + 0.15 * bal_acc
                    + 0.10 * f1_macro_val
                    - 0.10 * false_positive_rate
                )
        elif objective == "precision_guarded":
            if minority_precision_floor is not None and minority_precision < minority_precision_floor:
                score = -1000.0 + minority_precision
            else:
                score = (
                    0.50 * minority_precision
                    + 0.20 * minority_recall
                    + 0.20 * bal_acc
                    + 0.10 * f1_macro_val
                )
        else:
            # legacy / default behaviour
            score = bal_acc + 1e-6 * f1_macro_val

        if score > best_score:
            best_score = float(score)
            best_threshold = float(thr)
            best_pred = y_pred_thr
            best_metrics_summary = {
                "balanced_accuracy": float(bal_acc),
                "f1_macro": float(f1_macro_val),
                "minority_precision": float(minority_precision),
                "minority_recall": float(minority_recall),
                "false_positive_rate": float(false_positive_rate),
            }

    _ = best_metrics_summary  # for backward compatibility, caller may ignore
    return best_threshold, best_pred


def find_best_threshold_on_validation(
    pipe,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
    objective: str = "balanced_accuracy",
    minority_precision_floor: Optional[float] = None,
    grid_mode: str = "standard",
) -> Tuple[float, Dict[str, Any]]:
    """
    Learn a threshold on an inner validation split from the training data only.
    This avoids using the test set for threshold selection.
    """
    if y_train.nunique(dropna=True) != 2:
        return 0.50, {
            "objective": objective,
            "grid_mode": grid_mode,
            "minority_precision_floor": minority_precision_floor,
            "best_score": None,
            "best_threshold_metrics": {},
            "status": "not_binary",
        }

    stratify = y_train if y_train.value_counts().min() >= 2 else None

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=seed,
        stratify=stratify,
    )

    val_pipe = clone(pipe)
    val_pipe.fit(X_fit, y_fit)

    model = val_pipe.named_steps["model"]
    if not hasattr(model, "predict_proba"):
        return 0.50, {
            "objective": objective,
            "grid_mode": grid_mode,
            "minority_precision_floor": minority_precision_floor,
            "best_score": None,
            "best_threshold_metrics": {},
            "status": "no_predict_proba",
        }

    classes = model.classes_
    if len(classes) != 2:
        return 0.50, {
            "objective": objective,
            "grid_mode": grid_mode,
            "minority_precision_floor": minority_precision_floor,
            "best_score": None,
            "best_threshold_metrics": {},
            "status": "not_binary",
        }

    y_val_np = y_val.to_numpy()
    y_proba = val_pipe.predict_proba(X_val)[:, 1]

    value_counts = y_train.value_counts()
    majority_label = value_counts.idxmax()

    best_threshold = 0.50
    best_score = -1e18
    best_threshold_metrics = {}

    neg_label = classes[0]
    pos_label = classes[1]
    minority_label = pos_label if pos_label != majority_label else neg_label

    for thr in _make_threshold_grid(grid_mode):
        y_pred_thr = np.where(y_proba >= thr, pos_label, neg_label)
        bal_acc = balanced_accuracy_score(y_val_np, y_pred_thr)
        f1_macro_val = f1_score(y_val_np, y_pred_thr, average="macro", zero_division=0)

        per_class = _binary_holdout_metrics(
            y_true=y_val_np,
            y_pred=y_pred_thr,
            minority_label=minority_label,
            majority_label=majority_label,
        )

        minority_precision = per_class["minority_precision"]
        minority_recall = per_class["minority_recall"]
        false_positive_rate = per_class["false_positive_rate"]

        if objective == "minority_recall_priority":
            if minority_precision_floor is not None and minority_precision < minority_precision_floor:
                score = -1000.0 + minority_precision
            else:
                score = (
                    0.55 * minority_recall
                    + 0.20 * minority_precision
                    + 0.15 * bal_acc
                    + 0.10 * f1_macro_val
                    - 0.10 * false_positive_rate
                )
        elif objective == "precision_guarded":
            if minority_precision_floor is not None and minority_precision < minority_precision_floor:
                score = -1000.0 + minority_precision
            else:
                score = (
                    0.50 * minority_precision
                    + 0.20 * minority_recall
                    + 0.20 * bal_acc
                    + 0.10 * f1_macro_val
                )
        else:
            score = bal_acc + 1e-6 * f1_macro_val

        if score > best_score:
            best_score = float(score)
            best_threshold = float(thr)
            best_threshold_metrics = {
                "balanced_accuracy": float(bal_acc),
                "f1_macro": float(f1_macro_val),
                "minority_precision": float(minority_precision),
                "minority_recall": float(minority_recall),
                "false_positive_rate": float(false_positive_rate),
            }

    return best_threshold, {
        "objective": objective,
        "grid_mode": grid_mode,
        "minority_precision_floor": minority_precision_floor,
        "best_score": float(best_score) if best_score > -1e17 else None,
        "best_threshold_metrics": best_threshold_metrics,
        "status": "ok",
    }


# ---------------------------------------------------------------------
# uncertainty / tuning
# ---------------------------------------------------------------------

def _bootstrap_summary(values: List[float]) -> Dict[str, Any]:
    """
    Compute bootstrap uncertainty summary for a list of fold scores.
    Returns mean, std, standard error, and 95% CI.
    """
    if not values or len(values) < 3:
        return {
            "available": False,
            "reason": "Too few values for bootstrap confidence interval.",
        }

    arr = np.asarray(values, dtype=float)
    arr_mean = float(np.mean(arr))
    arr_std = float(np.std(arr))

    if np.allclose(arr_std, 0.0):
        return {
            "available": True,
            "mean": arr_mean,
            "std": arr_std,
            "standard_error": 0.0,
            "ci_low": None,
            "ci_high": None,
            "degenerate": True,
        }

    try:
        from scipy.stats import bootstrap

        rng = np.random.default_rng(42)

        res = bootstrap(
            (arr,),
            np.mean,
            confidence_level=0.95,
            n_resamples=2000,
            method="BCa",
            rng=rng,
        )

        return {
            "available": True,
            "mean": arr_mean,
            "std": arr_std,
            "standard_error": float(res.standard_error),
            "ci_low": float(res.confidence_interval.low),
            "ci_high": float(res.confidence_interval.high),
            "degenerate": False,
        }
    except Exception as e:
        return {
            "available": False,
            "reason": f"Bootstrap failed: {type(e).__name__}: {e}",
        }


def tune_pipeline(
    name: str,
    pipe,
    X_train,
    y_train,
    seed: int,
    use_tuning: bool,
    search_budget_n_iter: int,
):
    if not use_tuning:
        return pipe, False, None, {}, 0

    n_iter = int(search_budget_n_iter)

    if name == "LogisticRegression":
        param_distributions = {
            "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "model__solver": ["lbfgs"],
        }
    elif name == "RandomForest":
        param_distributions = {
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
    elif name == "GradientBoosting":
        param_distributions = {
            "model__n_estimators": [100, 150, 200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3],
            "model__subsample": [0.85, 1.0],
        }
    elif name == "SVC_RBF":
        param_distributions = {
            "model__C": [0.1, 1.0, 10.0],
            "model__gamma": [0.001, 0.01, 0.1],
        }
    else:
        return pipe, False, None, {}, 0

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="balanced_accuracy",
        cv=3,
        random_state=seed,
        n_jobs=1,
        refit=True,
    )

    search.fit(X_train, y_train)

    best_params = {
        k: (v.item() if hasattr(v, "item") else v)
        for k, v in search.best_params_.items()
    }

    return search.best_estimator_, True, float(search.best_score_), best_params, min(
        n_iter,
        len(list(search.cv_results_["params"])) if "params" in search.cv_results_ else n_iter,
    )


# ---------------------------------------------------------------------
# composite selection score
# ---------------------------------------------------------------------

def _compute_selection_score(
    metrics: Dict[str, Any],
    selection_policy: str = "balanced_accuracy",
    selection_minority_precision_floor: Optional[float] = None,
    selection_score_weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    primary_bal_acc = metrics.get("cv_mean_balanced_accuracy")
    if primary_bal_acc is None:
        primary_bal_acc = metrics.get("balanced_accuracy", 0.0)

    primary_f1 = metrics.get("cv_mean_f1_macro")
    if primary_f1 is None:
        primary_f1 = metrics.get("f1_macro", 0.0)

    minority_precision = metrics.get("minority_precision", 0.0)
    minority_recall = metrics.get("minority_recall", 0.0)

    primary_bal_acc = _safe_float(primary_bal_acc)
    primary_f1 = _safe_float(primary_f1)
    minority_precision = _safe_float(minority_precision)
    minority_recall = _safe_float(minority_recall)

    if selection_policy != "composite":
        return primary_bal_acc, 0.0

    weights = selection_score_weights or {
        "balanced_accuracy": 0.40,
        "f1_macro": 0.15,
        "minority_precision": 0.30,
        "minority_recall": 0.15,
    }

    score = (
        weights.get("balanced_accuracy", 0.0) * primary_bal_acc
        + weights.get("f1_macro", 0.0) * primary_f1
        + weights.get("minority_precision", 0.0) * minority_precision
        + weights.get("minority_recall", 0.0) * minority_recall
    )

    penalty = 0.0
    if selection_minority_precision_floor is not None and minority_precision < selection_minority_precision_floor:
        penalty = float(selection_minority_precision_floor - minority_precision)
        score -= penalty

    return float(score), float(penalty)


# ---------------------------------------------------------------------
# core single-attempt fit/eval
# ---------------------------------------------------------------------

def _fit_evaluate_single_attempt(
    name: str,
    model: Any,
    profile: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    threshold_tuning: bool,
    threshold_objective: str = "balanced_accuracy",
    threshold_minority_precision_floor: Optional[float] = None,
    threshold_grid_mode: str = "standard",
    use_smote: bool = False,
    use_tuning: bool = False,
    use_cv: bool = True,
    cv_folds: int = 5,
    search_budget_n_iter: int = 5,
    fallback_label: str = "primary",
    encoding_mode: Optional[str] = None,
    selection_policy: str = "balanced_accuracy",
    selection_minority_precision_floor: Optional[float] = None,
    selection_score_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    preprocessor = build_preprocessor(profile, encoding_mode=encoding_mode)

    use_smote_for_model = (
        use_smote
        and name != "DummyMostFrequent"
        and y_train.nunique(dropna=True) == 2
        and y_train.value_counts().min() >= 6
    )

    if use_smote_for_model:
        pipe = ImbPipeline(steps=[
            ("preprocess", preprocessor),
            ("smote", SMOTE(random_state=seed, k_neighbors=5)),
            ("model", model),
        ])
    else:
        pipe = SkPipeline(steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ])

    pipe, tuning_used, tuning_best_score, tuning_best_params, search_budget_used = tune_pipeline(
        name=name,
        pipe=pipe,
        X_train=X_train,
        y_train=y_train,
        seed=seed,
        use_tuning=use_tuning,
        search_budget_n_iter=search_budget_n_iter,
    )

    if use_cv:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

        cv_results = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "balanced_accuracy": "balanced_accuracy",
                "f1_macro": "f1_macro",
            },
            return_train_score=False,
        )

        cv_mean_bal_acc = float(np.mean(cv_results["test_balanced_accuracy"]))
        cv_std_bal_acc = float(np.std(cv_results["test_balanced_accuracy"]))
        cv_mean_f1 = float(np.mean(cv_results["test_f1_macro"]))
        cv_std_f1 = float(np.std(cv_results["test_f1_macro"]))

        cv_fold_scores_bal_acc = [float(x) for x in cv_results["test_balanced_accuracy"]]
        cv_fold_scores_f1 = [float(x) for x in cv_results["test_f1_macro"]]

        bootstrap_bal_acc = _bootstrap_summary(cv_fold_scores_bal_acc)
        bootstrap_f1 = _bootstrap_summary(cv_fold_scores_f1)
    else:
        cv_mean_bal_acc = None
        cv_std_bal_acc = None
        cv_mean_f1 = None
        cv_std_f1 = None

        cv_fold_scores_bal_acc = []
        cv_fold_scores_f1 = []

        bootstrap_bal_acc = {
            "available": False,
            "reason": "CV disabled",
        }
        bootstrap_f1 = {
            "available": False,
            "reason": "CV disabled",
        }

    threshold_tuned = False
    threshold_used = 0.50
    threshold_tuning_summary = {
        "objective": threshold_objective,
        "grid_mode": threshold_grid_mode,
        "minority_precision_floor": threshold_minority_precision_floor,
        "best_score": None,
        "best_threshold_metrics": {},
        "status": "disabled",
    }

    if (
        threshold_tuning
        and name != "DummyMostFrequent"
        and y_train.nunique(dropna=True) == 2
    ):
        threshold_used, threshold_tuning_summary = find_best_threshold_on_validation(
            pipe=pipe,
            X_train=X_train,
            y_train=y_train,
            seed=seed,
            objective=threshold_objective,
            minority_precision_floor=threshold_minority_precision_floor,
            grid_mode=threshold_grid_mode,
        )
        threshold_tuned = True

    pipe.fit(X_train, y_train)

    if (
        threshold_tuned
        and hasattr(pipe.named_steps["model"], "predict_proba")
        and len(pipe.named_steps["model"].classes_) == 2
    ):
        classes = pipe.named_steps["model"].classes_
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = np.where(y_proba >= threshold_used, classes[1], classes[0])
    else:
        y_pred = pipe.predict(X_test)

    y_test_np = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.asarray(y_test)
    labels, counts = np.unique(y_test_np, return_counts=True)
    if len(labels) == 2:
        minority_label = labels[np.argmin(counts)]
        majority_label = labels[np.argmax(counts)]
        per_class = _binary_holdout_metrics(
            y_true=y_test_np,
            y_pred=y_pred,
            minority_label=minority_label,
            majority_label=majority_label,
        )
    else:
        minority_label = None
        majority_label = None
        per_class = {
            "minority_precision": 0.0,
            "minority_recall": 0.0,
            "minority_f1": 0.0,
            "majority_precision": 0.0,
            "majority_recall": 0.0,
            "majority_f1": 0.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
            "false_positive_count": 0,
            "false_negative_count": 0,
            "binary_confusion_matrix_majority_first": [],
        }

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "threshold_tuned": bool(threshold_tuned),
        "threshold_used": float(threshold_used),
        "threshold_tuning_summary": threshold_tuning_summary,
        "threshold_objective": threshold_objective,
        "threshold_grid_mode": threshold_grid_mode,
        "threshold_minority_precision_floor": threshold_minority_precision_floor,
        "smote_used": bool(use_smote_for_model),
        "tuning_used": bool(tuning_used),
        "tuning_best_score": float(tuning_best_score) if tuning_best_score is not None else None,
        "tuning_best_params": tuning_best_params,
        "search_budget_n_iter": int(search_budget_used),
        "use_cv": bool(use_cv),
        "cv_folds_used": int(cv_folds) if use_cv else 0,
        "cv_mean_balanced_accuracy": cv_mean_bal_acc,
        "cv_std_balanced_accuracy": cv_std_bal_acc,
        "cv_mean_f1_macro": cv_mean_f1,
        "cv_std_f1_macro": cv_std_f1,
        "cv_fold_scores_balanced_accuracy": cv_fold_scores_bal_acc,
        "cv_fold_scores_f1_macro": cv_fold_scores_f1,
        "bootstrap_balanced_accuracy": bootstrap_bal_acc,
        "bootstrap_f1_macro": bootstrap_f1,
        "uncertainty_summary": {
            "balanced_accuracy": bootstrap_bal_acc,
            "f1_macro": bootstrap_f1,
        },
        "execution_status": "ok" if fallback_label == "primary" else "degraded",
        "fallback_strategy": None if fallback_label == "primary" else fallback_label,
        "minority_class": minority_label.item() if hasattr(minority_label, "item") else minority_label,
        "majority_class": majority_label.item() if hasattr(majority_label, "item") else majority_label,
        **per_class,
    }

    selection_score, selection_penalty = _compute_selection_score(
        metrics=metrics,
        selection_policy=selection_policy,
        selection_minority_precision_floor=selection_minority_precision_floor,
        selection_score_weights=selection_score_weights,
    )

    metrics["selection_score"] = float(selection_score)
    metrics["selection_primary_balanced_accuracy"] = float(
        metrics["cv_mean_balanced_accuracy"]
        if metrics["cv_mean_balanced_accuracy"] is not None
        else metrics["balanced_accuracy"]
    )
    metrics["selection_primary_f1_macro"] = float(
        metrics["cv_mean_f1_macro"]
        if metrics["cv_mean_f1_macro"] is not None
        else metrics["f1_macro"]
    )
    metrics["selection_policy"] = selection_policy
    metrics["selection_minority_precision_floor"] = selection_minority_precision_floor
    metrics["meets_minority_precision_floor"] = (
        True
        if selection_minority_precision_floor is None
        else bool(metrics["minority_precision"] >= selection_minority_precision_floor)
    )
    metrics["selection_penalty"] = float(selection_penalty)

    return {
        "name": name,
        "pipeline": pipe,
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def _call_fit_evaluate_single_attempt_compat(
    *,
    name: str,
    model: Any,
    profile: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    threshold_tuning: bool,
    threshold_objective: str,
    threshold_minority_precision_floor: Optional[float],
    threshold_grid_mode: str,
    use_smote: bool,
    use_tuning: bool,
    use_cv: bool,
    cv_folds: int,
    search_budget_n_iter: int,
    fallback_label: str,
    encoding_mode: Optional[str],
    selection_policy: str,
    selection_minority_precision_floor: Optional[float],
    selection_score_weights: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    # newest signature
    try:
        return _fit_evaluate_single_attempt(
            name=name,
            model=model,
            profile=profile,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            seed=seed,
            threshold_tuning=threshold_tuning,
            threshold_objective=threshold_objective,
            threshold_minority_precision_floor=threshold_minority_precision_floor,
            threshold_grid_mode=threshold_grid_mode,
            use_smote=use_smote,
            use_tuning=use_tuning,
            use_cv=use_cv,
            cv_folds=cv_folds,
            search_budget_n_iter=search_budget_n_iter,
            fallback_label=fallback_label,
            encoding_mode=encoding_mode,
            selection_policy=selection_policy,
            selection_minority_precision_floor=selection_minority_precision_floor,
            selection_score_weights=selection_score_weights,
        )
    except TypeError:
        pass

    # old signature with encoding_mode but without selection params
    try:
        return _fit_evaluate_single_attempt(
            name=name,
            model=model,
            profile=profile,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            seed=seed,
            threshold_tuning=threshold_tuning,
            threshold_objective=threshold_objective,
            threshold_minority_precision_floor=threshold_minority_precision_floor,
            threshold_grid_mode=threshold_grid_mode,
            use_smote=use_smote,
            use_tuning=use_tuning,
            use_cv=use_cv,
            cv_folds=cv_folds,
            search_budget_n_iter=search_budget_n_iter,
            fallback_label=fallback_label,
            encoding_mode=encoding_mode,
        )
    except TypeError:
        pass

    # very old signature
    return _fit_evaluate_single_attempt(
        name=name,
        model=model,
        profile=profile,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        seed=seed,
        threshold_tuning=threshold_tuning,
        use_smote=use_smote,
        use_tuning=use_tuning,
        use_cv=use_cv,
        cv_folds=cv_folds,
        search_budget_n_iter=search_budget_n_iter,
        fallback_label=fallback_label,
    )


# ---------------------------------------------------------------------
# fallback training
# ---------------------------------------------------------------------

def train_single_model_with_fallback(
    name: str,
    model: Any,
    profile: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    threshold_tuning: bool,
    threshold_objective: str = "balanced_accuracy",
    threshold_minority_precision_floor: Optional[float] = None,
    threshold_grid_mode: str = "standard",
    use_smote: bool = False,
    use_tuning: bool = False,
    use_cv: bool = True,
    cv_folds: int = 5,
    search_budget_n_iter: int = 5,
    encoding_mode: Optional[str] = None,
    selection_policy: str = "balanced_accuracy",
    selection_minority_precision_floor: Optional[float] = None,
    selection_score_weights: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    attempt_errors: List[Dict[str, str]] = []

    attempt_configs = [
        {
            "label": "primary",
            "profile": profile,
            "use_smote": use_smote,
            "use_tuning": use_tuning,
        }
    ]

    if use_smote or use_tuning:
        attempt_configs.append(
            {
                "label": "no_smote_no_tuning",
                "profile": profile,
                "use_smote": False,
                "use_tuning": False,
            }
        )

    if len(profile.get("feature_types", {}).get("categorical", [])) > 0:
        attempt_configs.append(
            {
                "label": "numeric_only_fallback",
                "profile": make_numeric_only_profile(profile),
                "use_smote": False,
                "use_tuning": False,
            }
        )

    seen_labels = set()
    deduped_attempts = []
    for cfg in attempt_configs:
        if cfg["label"] not in seen_labels:
            deduped_attempts.append(cfg)
            seen_labels.add(cfg["label"])

    for cfg in deduped_attempts:
        try:
            result = _call_fit_evaluate_single_attempt_compat(
                name=name,
                model=model,
                profile=cfg["profile"],
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                seed=seed,
                threshold_tuning=threshold_tuning,
                threshold_objective=threshold_objective,
                threshold_minority_precision_floor=threshold_minority_precision_floor,
                threshold_grid_mode=threshold_grid_mode,
                use_smote=cfg["use_smote"],
                use_tuning=cfg["use_tuning"],
                use_cv=use_cv,
                cv_folds=cv_folds,
                search_budget_n_iter=search_budget_n_iter,
                fallback_label=cfg["label"],
                encoding_mode=encoding_mode,
                selection_policy=selection_policy,
                selection_minority_precision_floor=selection_minority_precision_floor,
                selection_score_weights=selection_score_weights,
            )
            if attempt_errors:
                result["metrics"]["attempt_errors"] = attempt_errors
            return result, attempt_errors
        except Exception as e:
            attempt_errors.append(
                {
                    "attempt": cfg["label"],
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                }
            )
            continue

    raise RuntimeError(f"All attempts failed for model {name}")


# ---------------------------------------------------------------------
# profile reconstruction
# ---------------------------------------------------------------------

def profile_from_df_and_target(
    df: pd.DataFrame,
    target: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    fallback_profile: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """
    Lightweight reconstruction of the profile needed during fallback-aware training.
    Uses the current dataset shape and dtypes.
    """
    if fallback_profile is not None:
        return fallback_profile

    X = df.drop(columns=[target])
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.astype(str).tolist()
    cat_cols = [c for c in X.columns.astype(str).tolist() if c not in numeric_cols]

    estimated_ohe_dim = 0
    for c in cat_cols:
        estimated_ohe_dim += int(df[c].nunique(dropna=True))

    high_card = [c for c in cat_cols if df[c].nunique(dropna=True) > 50]

    profile = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "feature_types": {"numeric": numeric_cols, "categorical": cat_cols},
        "high_cardinality_categoricals": high_card,
        "estimated_ohe_dim": int(estimated_ohe_dim),
        "notes": [],
    }
    return profile


def _call_train_single_model_with_fallback_compat(
    *,
    name: str,
    model: Any,
    profile: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    threshold_tuning: bool,
    threshold_objective: str,
    threshold_minority_precision_floor: Optional[float],
    threshold_grid_mode: str,
    use_smote: bool,
    use_tuning: bool,
    use_cv: bool,
    cv_folds: int,
    search_budget_n_iter: int,
    encoding_mode: Optional[str],
    selection_policy: str = "balanced_accuracy",
    selection_minority_precision_floor: Optional[float] = None,
    selection_score_weights: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    try:
        return train_single_model_with_fallback(
            name=name,
            model=model,
            profile=profile,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            seed=seed,
            threshold_tuning=threshold_tuning,
            threshold_objective=threshold_objective,
            threshold_minority_precision_floor=threshold_minority_precision_floor,
            threshold_grid_mode=threshold_grid_mode,
            use_smote=use_smote,
            use_tuning=use_tuning,
            use_cv=use_cv,
            cv_folds=cv_folds,
            search_budget_n_iter=search_budget_n_iter,
            encoding_mode=encoding_mode,
            selection_policy=selection_policy,
            selection_minority_precision_floor=selection_minority_precision_floor,
            selection_score_weights=selection_score_weights,
        )
    except TypeError:
        try:
            return train_single_model_with_fallback(
                name=name,
                model=model,
                profile=profile,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                seed=seed,
                threshold_tuning=threshold_tuning,
                use_smote=use_smote,
                use_tuning=use_tuning,
                use_cv=use_cv,
                cv_folds=cv_folds,
                search_budget_n_iter=search_budget_n_iter,
                encoding_mode=encoding_mode,
            )
        except TypeError:
            return train_single_model_with_fallback(
                name=name,
                model=model,
                profile=profile,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                seed=seed,
                threshold_tuning=threshold_tuning,
                use_smote=use_smote,
                use_tuning=use_tuning,
                use_cv=use_cv,
                cv_folds=cv_folds,
                search_budget_n_iter=search_budget_n_iter,
            )


# ---------------------------------------------------------------------
# training all models
# ---------------------------------------------------------------------

def train_models(
    df: pd.DataFrame,
    target: str,
    preprocessor: ColumnTransformer,
    candidates: List[Tuple[str, Any]],
    seed: int,
    test_size: float,
    output_dir: str,
    verbose: bool = True,
    threshold_tuning: bool = True,
    threshold_objective: str = "balanced_accuracy",
    threshold_minority_precision_floor: Optional[float] = None,
    threshold_grid_mode: str = "standard",
    use_smote: bool = False,
    use_tuning: bool = False,
    use_cv: bool = True,
    cv_folds: int = 5,
    search_budget_n_iter: int = 5,
    encoding_mode: Optional[str] = None,
    selection_policy: str = "balanced_accuracy",
    selection_minority_precision_floor: Optional[float] = None,
    selection_score_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    # kept for API compatibility with existing orchestrator/tests
    _ = preprocessor
    _ = output_dir

    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found.")

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    mask = ~y.isna()
    X = X.loc[mask]
    y = y.loc[mask]

    stratify = y if (y.nunique(dropna=True) > 1 and y.value_counts().min() >= 2) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )

    results: List[Dict[str, Any]] = []
    failed_models: List[Dict[str, Any]] = []

    for name, model in candidates:
        if verbose:
            print(f"[Modelling] Training: {name}")

        try:
            result, _ = _call_train_single_model_with_fallback_compat(
                name=name,
                model=model,
                profile=profile_from_df_and_target(df, target, X_train, y_train, fallback_profile=None),
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                seed=seed,
                threshold_tuning=threshold_tuning,
                threshold_objective=threshold_objective,
                threshold_minority_precision_floor=threshold_minority_precision_floor,
                threshold_grid_mode=threshold_grid_mode,
                use_smote=use_smote,
                use_tuning=use_tuning,
                use_cv=use_cv,
                cv_folds=cv_folds,
                search_budget_n_iter=search_budget_n_iter,
                encoding_mode=encoding_mode,
                selection_policy=selection_policy,
                selection_minority_precision_floor=selection_minority_precision_floor,
                selection_score_weights=selection_score_weights,
            )
            results.append(result)
        except Exception as e:
            failed_models.append(
                {
                    "model": name,
                    "status": "fail",
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                }
            )

    if not results:
        raise RuntimeError("All candidate models failed. No successful model could be trained.")

    if selection_policy == "composite":
        results.sort(
            key=lambda r: (
                _safe_float(r["metrics"].get("selection_score"), -1.0),
                _safe_float(r["metrics"].get("cv_mean_balanced_accuracy"), -1.0),
                _safe_float(r["metrics"].get("cv_mean_f1_macro"), -1.0),
                _safe_float(r["metrics"].get("balanced_accuracy"), -1.0),
            ),
            reverse=True,
        )
    elif use_cv:
        results.sort(
            key=lambda r: (
                _safe_float(r["metrics"].get("cv_mean_balanced_accuracy"), -1.0),
                _safe_float(r["metrics"].get("cv_mean_f1_macro"), -1.0),
                _safe_float(r["metrics"].get("balanced_accuracy"), -1.0),
            ),
            reverse=True,
        )
    else:
        results.sort(
            key=lambda r: (
                _safe_float(r["metrics"].get("balanced_accuracy"), -1.0),
                _safe_float(r["metrics"].get("f1_macro"), -1.0),
            ),
            reverse=True,
        )

    return {
        "results": results,
        "best": results[0],
        "all_metrics": [r["metrics"] for r in results],
        "failed_models": failed_models,
    }