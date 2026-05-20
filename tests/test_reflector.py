from agents.reflector import reflect, should_replan, apply_replan_strategy


def test_reflect_adds_small_dataset_suggestions():
    dataset_profile = {
        "shape": {"rows": 20, "cols": 6},
        "imbalance_ratio": 1.0,
        "notes": ["Small dataset (<1000 rows): prefer simpler models / guard against overfitting."],
    }

    evaluation = {
        "model": "LogisticRegression",
        "balanced_accuracy": 1.0,
        "f1_macro": 1.0,
    }

    all_metrics = [
        {"model": "LogisticRegression", "balanced_accuracy": 1.0, "f1_macro": 1.0},
        {"model": "DummyMostFrequent", "balanced_accuracy": 0.5, "f1_macro": 0.33},
    ]

    reflection = reflect(dataset_profile, evaluation, all_metrics)

    assert reflection["status"] == "ok"
    assert any("Dataset is small" in s for s in reflection["suggestions"])
    assert any("small" in s.lower() for s in reflection["suggestions"])
    assert reflection["replan_recommended"] is False


def test_reflect_flags_low_improvement_over_dummy():
    dataset_profile = {
        "shape": {"rows": 5000, "cols": 10},
        "imbalance_ratio": 1.0,
        "notes": [],
    }

    evaluation = {
        "model": "RandomForest",
        "balanced_accuracy": 0.53,
        "f1_macro": 0.58,
    }

    all_metrics = [
        {"model": "RandomForest", "balanced_accuracy": 0.53, "f1_macro": 0.58},
        {"model": "DummyMostFrequent", "balanced_accuracy": 0.50, "f1_macro": 0.33},
    ]

    reflection = reflect(dataset_profile, evaluation, all_metrics)

    assert reflection["status"] == "needs_attention"
    assert len(reflection["issues"]) > 0
    assert reflection["replan_recommended"] is True


def test_reflect_adds_imbalance_issue_and_suggestion():
    dataset_profile = {
        "shape": {"rows": 5000, "cols": 10},
        "imbalance_ratio": 4.0,
        "notes": [],
    }

    evaluation = {
        "model": "LogisticRegression",
        "balanced_accuracy": 0.72,
        "f1_macro": 0.70,
    }

    all_metrics = [
        {"model": "LogisticRegression", "balanced_accuracy": 0.72, "f1_macro": 0.70},
        {"model": "DummyMostFrequent", "balanced_accuracy": 0.50, "f1_macro": 0.33},
    ]

    reflection = reflect(dataset_profile, evaluation, all_metrics)

    assert any("imbalance" in issue.lower() for issue in reflection["issues"])
    assert any("smote" in s.lower() or "class_weight" in s.lower() for s in reflection["suggestions"])


def test_should_replan_reads_flag():
    reflection = {"replan_recommended": True}
    assert should_replan(reflection) is True


def test_apply_replan_strategy_adds_steps():
    plan = [
        "profile_dataset",
        "build_preprocessor",
        "select_models",
        "train_models",
        "evaluate",
        "reflect",
        "write_report",
    ]

    dataset_profile = {
        "notes": []
    }

    reflection = {
        "issues": ["Class imbalance is substantial."],
        "suggestions": ["Inspect feature quality and data quality."],
    }

    new_plan, new_profile = apply_replan_strategy(plan, dataset_profile, reflection)

    assert "replan_attempt" in new_plan
    assert "Replan: adjusting strategy after reflection." in new_profile["notes"]