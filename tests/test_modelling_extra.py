import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from tools.modelling import (
    get_encoding_strategy,
    make_numeric_only_profile,
    find_best_threshold,
    _bootstrap_summary,
    tune_pipeline,
)


def test_get_encoding_strategy_uses_compact_ohe_when_needed():
    profile = {
        "shape": {"rows": 500, "cols": 10},
        "high_cardinality_categoricals": ["industry", "company_name"],
        "estimated_ohe_dim": 300,
    }

    strategy = get_encoding_strategy(profile)

    assert strategy["compact_ohe_applied"] is True
    assert strategy["high_cardinality_detected"] is True
    assert strategy["handle_unknown"] == "infrequent_if_exist"
    assert strategy["max_categories"] in (25, 50)


def test_get_encoding_strategy_returns_standard_when_safe():
    profile = {
        "shape": {"rows": 500, "cols": 10},
        "high_cardinality_categoricals": [],
        "estimated_ohe_dim": 20,
    }

    strategy = get_encoding_strategy(profile)

    assert strategy["compact_ohe_applied"] is False
    assert strategy["high_cardinality_detected"] is False
    assert strategy["handle_unknown"] == "ignore"


def test_make_numeric_only_profile_removes_categoricals():
    profile = {
        "feature_types": {
            "numeric": ["x1", "x2"],
            "categorical": ["cat1", "cat2"],
        },
        "high_cardinality_categoricals": ["cat1"],
        "n_high_cardinality_categoricals": 1,
        "estimated_ohe_dim": 40,
        "notes": [],
    }

    new_profile = make_numeric_only_profile(profile)

    assert new_profile["feature_types"]["categorical"] == []
    assert new_profile["high_cardinality_categoricals"] == []
    assert new_profile["estimated_ohe_dim"] == 0
    assert any("numeric-only preprocessing" in n for n in new_profile["notes"])


def test_find_best_threshold_can_move_away_from_default():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.10, 0.20, 0.55, 0.60, 0.70, 0.95])
    classes = np.array([0, 1])

    threshold, y_pred = find_best_threshold(y_true, y_proba, classes)

    assert threshold != 0.50
    assert len(y_pred) == len(y_true)


def test_bootstrap_summary_returns_confidence_interval():
    values = [0.81, 0.84, 0.83, 0.88, 0.86]

    result = _bootstrap_summary(values)

    assert result["available"] is True
    assert "mean" in result
    assert "std" in result
    assert "standard_error" in result
    assert "ci_low" in result
    assert "ci_high" in result
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]


def test_tune_pipeline_returns_same_pipe_when_disabled():
    pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    X_train = pd.DataFrame({"x1": [1, 2, 3, 4], "x2": [4, 3, 2, 1]})
    y_train = pd.Series([0, 0, 1, 1])

    tuned_pipe, tuning_used, best_score, best_params, budget = tune_pipeline(
        name="LogisticRegression",
        pipe=pipe,
        X_train=X_train,
        y_train=y_train,
        seed=42,
        use_tuning=False,
        search_budget_n_iter=5,
    )

    assert tuned_pipe is pipe
    assert tuning_used is False
    assert best_score is None
    assert best_params == {}
    assert budget == 0