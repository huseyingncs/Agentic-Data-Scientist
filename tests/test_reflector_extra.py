from agents.reflector import (
    reflect,
    _per_class_diagnosis,
    _generalization_diagnosis,
    derive_replan_settings,
)


def test_per_class_diagnosis_binary_confusion_matrix():
    classification_report_dict = {
        "False": {
            "precision": 0.70,
            "recall": 0.55,
            "f1-score": 0.61,
            "support": 20,
        },
        "True": {
            "precision": 0.91,
            "recall": 0.94,
            "f1-score": 0.92,
            "support": 80,
        },
        "accuracy": 0.86,
        "macro avg": {
            "precision": 0.805,
            "recall": 0.745,
            "f1-score": 0.765,
            "support": 100,
        },
        "weighted avg": {
            "precision": 0.868,
            "recall": 0.86,
            "f1-score": 0.858,
            "support": 100,
        },
    }

    confusion_matrix = [
        [11, 9],
        [14, 66],
    ]

    result = _per_class_diagnosis(classification_report_dict, confusion_matrix)

    assert result["available"] is True
    assert result["minority_class"] == "False"
    assert result["majority_class"] == "True"
    assert result["minority_precision"] == 0.70
    assert result["minority_recall"] == 0.55
    assert any("False negatives exceed false positives" in n for n in result["notes"])


def test_generalization_diagnosis_handles_cv_disabled():
    evaluation = {
        "balanced_accuracy": 0.82,
        "cv_mean_balanced_accuracy": None,
    }

    notes = _generalization_diagnosis(evaluation)

    assert any("Cross-validation is disabled" in n for n in notes)


def test_reflect_includes_statistical_and_per_class_diagnostics():
    dataset_profile = {
        "shape": {"rows": 500, "cols": 10},
        "imbalance_ratio": 4.0,
        "encoding_strategy": {
            "compact_ohe_applied": True
        },
        "high_cardinality_categoricals": ["industry"],
        "estimated_ohe_dim": 180,
        "n_constant_columns": 1,
    }

    evaluation = {
        "model": "RandomForest",
        "balanced_accuracy": 0.84,
        "f1_macro": 0.78,
        "cv_mean_balanced_accuracy": 0.87,
    }

    all_metrics = [
        {
            "model": "RandomForest",
            "cv_mean_balanced_accuracy": 0.87,
            "cv_mean_f1_macro": 0.80,
            "cv_fold_scores_balanced_accuracy": [0.82, 0.88, 0.86, 0.89, 0.90],
        },
        {
            "model": "GradientBoosting",
            "cv_mean_balanced_accuracy": 0.84,
            "cv_mean_f1_macro": 0.78,
            "cv_fold_scores_balanced_accuracy": [0.79, 0.83, 0.82, 0.85, 0.84],
        },
        {
            "model": "DummyMostFrequent",
            "balanced_accuracy": 0.50,
        },
    ]

    classification_report_dict = {
        "False": {
            "precision": 0.68,
            "recall": 0.55,
            "f1-score": 0.61,
            "support": 20,
        },
        "True": {
            "precision": 0.90,
            "recall": 0.93,
            "f1-score": 0.91,
            "support": 80,
        },
        "accuracy": 0.85,
        "macro avg": {
            "precision": 0.79,
            "recall": 0.74,
            "f1-score": 0.76,
            "support": 100,
        },
        "weighted avg": {
            "precision": 0.86,
            "recall": 0.85,
            "f1-score": 0.85,
            "support": 100,
        },
    }

    confusion_matrix = [
        [11, 9],
        [14, 66],
    ]

    result = reflect(
        dataset_profile=dataset_profile,
        evaluation=evaluation,
        all_metrics=all_metrics,
        classification_report_dict=classification_report_dict,
        confusion_matrix=confusion_matrix,
    )

    assert result["best_model"] == "RandomForest"
    assert "statistical_tests" in result
    assert "per_class_diagnosis" in result
    assert result["per_class_diagnosis"]["available"] is True
    assert isinstance(result["issues"], list)
    assert isinstance(result["suggestions"], list)
    assert any("minority" in s.lower() or "false negatives" in s.lower() for s in result["suggestions"])


def test_derive_replan_settings_enables_imbalance_and_search_controls():
    reflection = {
        "issues": [
            "Class imbalance is substantial.",
            "Model ranking may be unstable across folds.",
            "Estimated one-hot expansion is large.",
        ]
    }

    plan_settings = {
        "memory_mode": "exact",
        "similarity_top_k": 3,
        "threshold_tuning": False,
        "use_smote": False,
        "use_tuning": False,
        "cv_folds": 3,
        "search_budget_n_iter": 5,
        "encoding_mode": "standard_ohe",
    }

    dataset_profile = {
        "shape": {"rows": 508, "cols": 16},
    }

    new_settings = derive_replan_settings(reflection, plan_settings, dataset_profile)

    assert new_settings["threshold_tuning"] is True
    assert new_settings["use_smote"] is True
    assert new_settings["use_tuning"] is True
    assert new_settings["cv_folds"] >= 5
    assert new_settings["search_budget_n_iter"] >= 8
    assert new_settings["encoding_mode"] == "compact_ohe"


def test_derive_replan_settings_keeps_existing_values_when_no_matching_issues():
    reflection = {
        "issues": []
    }

    plan_settings = {
        "memory_mode": "exact",
        "similarity_top_k": 3,
        "threshold_tuning": True,
        "use_smote": False,
        "use_tuning": False,
        "cv_folds": 5,
        "search_budget_n_iter": 5,
        "encoding_mode": "compact_ohe",
    }

    dataset_profile = {
        "shape": {"rows": 100, "cols": 5},
    }

    new_settings = derive_replan_settings(reflection, plan_settings, dataset_profile)

    assert new_settings == plan_settings