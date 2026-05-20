from agents.planner import create_plan


def test_small_dataset_adds_small_dataset_step():
    profile = {
        "shape": {"rows": 200, "cols": 10},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 1.0,
        "is_classification": True,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 2,
        "n_constant_columns": 0,
    }

    plan = create_plan(profile)

    assert "check_small_dataset_strategy" in plan["summary"]


def test_imbalanced_dataset_adds_imbalance_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 4.5,
        "is_classification": True,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 5,
        "n_constant_columns": 0,
    }

    plan = create_plan(profile)

    assert "consider_imbalance_strategy" in plan["summary"]


def test_high_missingness_adds_missing_data_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 25.0, "b": 5.0},
        "imbalance_ratio": 1.0,
        "is_classification": True,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 5,
        "n_constant_columns": 0,
    }

    plan = create_plan(profile)

    assert "handle_missing_data" in plan["summary"]


def test_high_cardinality_adds_high_cardinality_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 1.0,
        "is_classification": True,
        "n_high_cardinality_categoricals": 2,
        "estimated_ohe_dim": 60,
        "n_constant_columns": 0,
    }

    plan = create_plan(profile)

    assert "watch_high_cardinality_categoricals" in plan["summary"]


def test_large_ohe_adds_large_ohe_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 1.0,
        "is_classification": True,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 150,
        "n_constant_columns": 0,
    }

    plan = create_plan(profile)

    assert "watch_large_ohe_expansion" in plan["summary"]


def test_constant_columns_adds_constant_column_review_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 1.0,
        "is_classification": True,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 5,
        "n_constant_columns": 1,
    }

    plan = create_plan(profile)

    assert "review_constant_columns" in plan["summary"]


def test_memory_hint_adds_prioritize_model_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 1.0,
        "is_classification": True,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 5,
        "n_constant_columns": 0,
    }

    memory_hint = {
        "best_model": "RandomForest"
    }

    plan = create_plan(profile, memory_hint=memory_hint)

    assert "prioritize_model:RandomForest" in plan["summary"]


def test_non_classification_adds_warning_step():
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "missing_pct": {"a": 0.0, "b": 0.0},
        "imbalance_ratio": 1.0,
        "is_classification": False,
        "n_high_cardinality_categoricals": 0,
        "estimated_ohe_dim": 5,
        "n_constant_columns": 0,
    }

    plan = create_plan(profile)

    assert "warn_non_classification_target" in plan["summary"]