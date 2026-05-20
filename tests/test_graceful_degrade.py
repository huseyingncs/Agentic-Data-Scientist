import pandas as pd
import pytest

import tools.modelling as modelling


def make_dummy_data():
    X_train = pd.DataFrame({
        "num1": [1, 2, 3, 4, 5, 6, 7, 8],
        "cat1": ["a", "a", "b", "b", "c", "c", "d", "d"],
    })
    y_train = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    X_test = pd.DataFrame({
        "num1": [9, 10],
        "cat1": ["a", "d"],
    })
    y_test = pd.Series([0, 1])

    profile = {
        "shape": {"rows": 10, "cols": 3},
        "feature_types": {
            "numeric": ["num1"],
            "categorical": ["cat1"],
        },
        "high_cardinality_categoricals": ["cat1"],
        "estimated_ohe_dim": 200,
        "notes": [],
    }
    return X_train, y_train, X_test, y_test, profile


def test_fallback_succeeds_after_primary_failure(monkeypatch):
    X_train, y_train, X_test, y_test, profile = make_dummy_data()
    calls = []

    def fake_fit_attempt(
        name,
        model,
        profile,
        X_train,
        y_train,
        X_test,
        y_test,
        seed,
        threshold_tuning,
        use_smote,
        use_tuning,
        use_cv,
        cv_folds,
        search_budget_n_iter,
        fallback_label,
    ):
        calls.append(fallback_label)

        if fallback_label == "primary":
            raise RuntimeError("Primary attempt failed intentionally")

        if fallback_label == "no_smote_no_tuning":
            raise RuntimeError("Second attempt failed intentionally")

        return {
            "name": name,
            "pipeline": None,
            "metrics": {
                "model": name,
                "accuracy": 1.0,
                "balanced_accuracy": 1.0,
                "f1_macro": 1.0,
                "precision_macro": 1.0,
                "recall_macro": 1.0,
                "threshold_tuned": False,
                "threshold_used": 0.5,
                "smote_used": False,
                "tuning_used": False,
                "tuning_best_score": None,
                "tuning_best_params": {},
                "search_budget_n_iter": 0,
                "cv_folds_used": 5,
                "cv_mean_balanced_accuracy": 1.0,
                "cv_std_balanced_accuracy": 0.0,
                "cv_mean_f1_macro": 1.0,
                "cv_std_f1_macro": 0.0,
                "execution_status": "degraded",
                "fallback_strategy": fallback_label,
            },
            "X_test": X_test,
            "y_test": y_test,
            "y_pred": y_test,
        }

    monkeypatch.setattr(modelling, "_fit_evaluate_single_attempt", fake_fit_attempt)

    result, errors = modelling.train_single_model_with_fallback(
        name="LogisticRegression",
        model=object(),
        profile=profile,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        seed=42,
        threshold_tuning=True,
        use_smote=True,
        use_tuning=True,
        use_cv=True,
        cv_folds=5,
        search_budget_n_iter=5,
    )

    assert result["metrics"]["execution_status"] == "degraded"
    assert result["metrics"]["fallback_strategy"] == "numeric_only_fallback"
    assert len(errors) == 2
    assert calls == ["primary", "no_smote_no_tuning", "numeric_only_fallback"]


def test_train_models_records_failed_models_but_continues(monkeypatch):
    df = pd.DataFrame({
        "num1": [1, 2, 3, 4, 5, 6, 7, 8],
        "cat1": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "label": [0, 0, 0, 0, 1, 1, 1, 1],
    })

    call_count = {"broken": 0, "working": 0}

    def fake_train_single_model_with_fallback(
        name,
        model,
        profile,
        X_train,
        y_train,
        X_test,
        y_test,
        seed,
        threshold_tuning,
        use_smote,
        use_tuning,
        use_cv,
        cv_folds,
        search_budget_n_iter,
    ):
        if name == "BrokenModel":
            call_count["broken"] += 1
            raise RuntimeError("Broken model failed completely")

        call_count["working"] += 1
        return (
            {
                "name": name,
                "pipeline": None,
                "metrics": {
                    "model": name,
                    "accuracy": 0.9,
                    "balanced_accuracy": 0.9,
                    "f1_macro": 0.9,
                    "precision_macro": 0.9,
                    "recall_macro": 0.9,
                    "threshold_tuned": False,
                    "threshold_used": 0.5,
                    "smote_used": False,
                    "tuning_used": False,
                    "tuning_best_score": None,
                    "tuning_best_params": {},
                    "search_budget_n_iter": 0,
                    "cv_folds_used": 5,
                    "cv_mean_balanced_accuracy": 0.9,
                    "cv_std_balanced_accuracy": 0.0,
                    "cv_mean_f1_macro": 0.9,
                    "cv_std_f1_macro": 0.0,
                    "execution_status": "ok",
                    "fallback_strategy": None,
                },
                "X_test": X_test,
                "y_test": y_test,
                "y_pred": y_test,
            },
            []
        )

    monkeypatch.setattr(modelling, "train_single_model_with_fallback", fake_train_single_model_with_fallback)

    preprocessor = modelling.build_preprocessor({
        "feature_types": {
            "numeric": ["num1"],
            "categorical": ["cat1"],
        },
        "high_cardinality_categoricals": [],
        "estimated_ohe_dim": 2,
        "shape": {"rows": 8, "cols": 3},
    })

    candidates = [
        ("BrokenModel", object()),
        ("WorkingModel", object()),
    ]

    result = modelling.train_models(
        df=df,
        target="label",
        preprocessor=preprocessor,
        candidates=candidates,
        seed=42,
        test_size=0.25,
        output_dir="outputs",
        verbose=False,
        threshold_tuning=False,
        use_smote=False,
        use_tuning=False,
        use_cv=True,
        cv_folds=5,
        search_budget_n_iter=5,
    )

    assert result["best"]["metrics"]["model"] == "WorkingModel"
    assert len(result["failed_models"]) == 1
    assert result["failed_models"][0]["model"] == "BrokenModel"
    assert call_count["broken"] == 1
    assert call_count["working"] == 1


def test_train_models_raises_when_all_models_fail(monkeypatch):
    df = pd.DataFrame({
        "num1": [1, 2, 3, 4, 5, 6, 7, 8],
        "cat1": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "label": [0, 0, 0, 0, 1, 1, 1, 1],
    })

    def fake_train_single_model_with_fallback(*args, **kwargs):
        raise RuntimeError("Everything failed")

    monkeypatch.setattr(modelling, "train_single_model_with_fallback", fake_train_single_model_with_fallback)

    preprocessor = modelling.build_preprocessor({
        "feature_types": {
            "numeric": ["num1"],
            "categorical": ["cat1"],
        },
        "high_cardinality_categoricals": [],
        "estimated_ohe_dim": 2,
        "shape": {"rows": 8, "cols": 3},
    })

    candidates = [
        ("BrokenModel1", object()),
        ("BrokenModel2", object()),
    ]

    with pytest.raises(RuntimeError, match="All candidate models failed"):
        modelling.train_models(
            df=df,
            target="label",
            preprocessor=preprocessor,
            candidates=candidates,
            seed=42,
            test_size=0.25,
            output_dir="outputs",
            verbose=False,
            threshold_tuning=False,
            use_smote=False,
            use_tuning=False,
            use_cv=True,
            cv_folds=5,
            search_budget_n_iter=5,
        )