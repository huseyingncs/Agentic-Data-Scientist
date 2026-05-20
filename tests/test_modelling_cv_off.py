import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from tools.modelling import build_preprocessor, train_models


def test_train_models_with_cv_disabled_sets_cv_fields_to_none(tmp_path):
    df = pd.DataFrame({
        "num1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "cat1": ["a", "a", "a", "b", "b", "b", "c", "c", "c", "c"],
        "label": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    })

    profile = {
        "feature_types": {
            "numeric": ["num1"],
            "categorical": ["cat1"],
        },
        "high_cardinality_categoricals": [],
        "estimated_ohe_dim": 3,
        "shape": {"rows": 10, "cols": 3},
    }

    preprocessor = build_preprocessor(profile)

    candidates = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
    ]

    result = train_models(
        df=df,
        target="label",
        preprocessor=preprocessor,
        candidates=candidates,
        seed=42,
        test_size=0.3,
        output_dir=str(tmp_path),
        verbose=False,
        threshold_tuning=False,
        use_smote=False,
        use_tuning=False,
        use_cv=False,
        cv_folds=5,
        search_budget_n_iter=5,
    )

    best = result["best"]["metrics"]

    assert best["use_cv"] is False
    assert best["cv_folds_used"] == 0
    assert best["cv_mean_balanced_accuracy"] is None
    assert best["cv_std_balanced_accuracy"] is None
    assert best["cv_mean_f1_macro"] is None
    assert best["cv_std_f1_macro"] is None
    assert best["cv_fold_scores_balanced_accuracy"] == []
    assert best["cv_fold_scores_f1_macro"] == []

    assert best["bootstrap_balanced_accuracy"]["available"] is False
    assert best["bootstrap_balanced_accuracy"]["reason"] == "CV disabled"
    assert best["bootstrap_f1_macro"]["available"] is False
    assert best["bootstrap_f1_macro"]["reason"] == "CV disabled"


def test_train_models_with_cv_disabled_sorts_by_holdout_metric(tmp_path):
    df = pd.DataFrame({
        "num1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "cat1": ["a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d"],
        "label": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
    })

    profile = {
        "feature_types": {
            "numeric": ["num1"],
            "categorical": ["cat1"],
        },
        "high_cardinality_categoricals": [],
        "estimated_ohe_dim": 4,
        "shape": {"rows": 12, "cols": 3},
    }

    preprocessor = build_preprocessor(profile)

    candidates = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
    ]

    result = train_models(
        df=df,
        target="label",
        preprocessor=preprocessor,
        candidates=candidates,
        seed=42,
        test_size=0.25,
        output_dir=str(tmp_path),
        verbose=False,
        threshold_tuning=False,
        use_smote=False,
        use_tuning=False,
        use_cv=False,
        cv_folds=5,
        search_budget_n_iter=5,
    )

    all_metrics = result["all_metrics"]

    assert all_metrics[0]["balanced_accuracy"] >= all_metrics[-1]["balanced_accuracy"]