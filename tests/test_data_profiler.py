import pandas as pd
from tools.data_profiler import infer_target_column, dataset_fingerprint, profile_dataset


def test_infer_target_column_finds_label():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "salary": [1000, 2000, 3000],
        "label": [0, 1, 0],
    })
    assert infer_target_column(df) == "label"


def test_dataset_fingerprint_is_deterministic():
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": ["x", "y", "z"],
        "label": [0, 1, 0],
    })
    fp1 = dataset_fingerprint(df, "label")
    fp2 = dataset_fingerprint(df, "label")
    assert fp1 == fp2


def test_profile_dataset_contains_new_meta_features():
    df = pd.DataFrame({
        "age": [20, 30, None, 40],
        "city": ["A", "B", "A", None],
        "label": [0, 1, 0, 1],
    })
    profile = profile_dataset(df, "label")

    assert "n_numeric" in profile
    assert "n_categorical" in profile
    assert "total_missing_pct" in profile
    assert "estimated_ohe_dim" in profile


def test_profile_dataset_detects_imbalance_note():
    df = pd.DataFrame({
        "x1": [1, 2, 3, 4, 5, 6],
        "label": [0, 0, 0, 0, 0, 1],
    })
    profile = profile_dataset(df, "label")

    assert profile["imbalance_ratio"] >= 3.0
    assert any("Imbalance detected" in note for note in profile["notes"])