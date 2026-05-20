from pathlib import Path

from agents.memory import JSONMemory


def test_memory_upsert_get_and_add_note(tmp_path):
    mem_path = tmp_path / "agent_memory.json"
    memory = JSONMemory(str(mem_path))

    fp = "fp_test_001"
    record = {
        "target": "label",
        "shape": {"rows": 100, "cols": 6},
        "n_numeric": 4,
        "n_categorical": 1,
        "n_classes": 2,
        "imbalance_ratio": 1.5,
        "total_missing_pct": 3.0,
        "estimated_ohe_dim": 8,
        "best_model": "LogisticRegression",
    }

    memory.upsert_dataset_record(fp, record)
    fetched = memory.get_dataset_record(fp)

    assert fetched is not None
    assert fetched["target"] == "label"
    assert fetched["shape"]["rows"] == 100
    assert fetched["best_model"] == "LogisticRegression"

    memory.add_note("Test note")
    assert "notes" in memory.data
    assert len(memory.data["notes"]) == 1
    assert memory.data["notes"][0]["msg"] == "Test note"


def test_build_meta_feature_vector_has_expected_keys(tmp_path):
    mem_path = tmp_path / "agent_memory.json"
    memory = JSONMemory(str(mem_path))

    profile = {
        "shape": {"rows": 500, "cols": 12},
        "n_numeric": 8,
        "n_categorical": 3,
        "n_classes": 2,
        "total_missing_pct": 10.5,
        "imbalance_ratio": 2.2,
        "estimated_ohe_dim": 50,
    }

    vec = memory.build_meta_feature_vector(profile)

    expected_keys = {
        "rows_log",
        "cols_log",
        "n_numeric",
        "n_categorical",
        "n_classes",
        "total_missing_pct",
        "imbalance_ratio",
        "estimated_ohe_log",
    }

    assert expected_keys.issubset(set(vec.keys()))
    assert vec["n_numeric"] == 8.0
    assert vec["n_categorical"] == 3.0
    assert vec["n_classes"] == 2.0


def test_memory_similarity_excludes_fingerprint_and_returns_top_k(tmp_path):
    mem_path = tmp_path / "agent_memory.json"
    memory = JSONMemory(str(mem_path))

    record_1 = {
        "shape": {"rows": 500, "cols": 12},
        "n_numeric": 8,
        "n_categorical": 3,
        "n_classes": 2,
        "total_missing_pct": 10.0,
        "imbalance_ratio": 2.0,
        "estimated_ohe_dim": 40,
        "best_model": "LogisticRegression",
    }

    record_2 = {
        "shape": {"rows": 520, "cols": 13},
        "n_numeric": 8,
        "n_categorical": 4,
        "n_classes": 2,
        "total_missing_pct": 11.0,
        "imbalance_ratio": 2.1,
        "estimated_ohe_dim": 45,
        "best_model": "RandomForest",
    }

    record_3 = {
        "shape": {"rows": 5000, "cols": 40},
        "n_numeric": 35,
        "n_categorical": 2,
        "n_classes": 2,
        "total_missing_pct": 0.0,
        "imbalance_ratio": 12.0,
        "estimated_ohe_dim": 5,
        "best_model": "SVC_RBF",
    }

    record_1["meta_feature_vector"] = memory.build_meta_feature_vector(record_1)
    record_2["meta_feature_vector"] = memory.build_meta_feature_vector(record_2)
    record_3["meta_feature_vector"] = memory.build_meta_feature_vector(record_3)

    memory.upsert_dataset_record("fp_a", record_1)
    memory.upsert_dataset_record("fp_b", record_2)
    memory.upsert_dataset_record("fp_c", record_3)

    current_profile = {
        "shape": {"rows": 510, "cols": 12},
        "n_numeric": 8,
        "n_categorical": 3,
        "n_classes": 2,
        "total_missing_pct": 10.2,
        "imbalance_ratio": 2.05,
        "estimated_ohe_dim": 42,
    }

    similar = memory.find_similar_datasets(
        current_profile=current_profile,
        exclude_fingerprint="fp_a",
        top_k=2,
    )

    assert len(similar) == 2
    assert all(item["fingerprint"] != "fp_a" for item in similar)
    assert similar[0]["fingerprint"] == "fp_b"
    assert "combined_similarity" in similar[0]