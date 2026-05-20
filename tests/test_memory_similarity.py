from agents.memory import JSONMemory


def test_find_similar_datasets_returns_best_match():
    memory = JSONMemory(path="test_agent_memory.json")
    memory.data = {
        "datasets": {
            "fp_a": {
                "shape": {"rows": 500, "cols": 20},
                "n_numeric": 10,
                "n_categorical": 5,
                "n_classes": 2,
                "total_missing_pct": 5.0,
                "imbalance_ratio": 2.0,
                "estimated_ohe_dim": 100,
                "best_model": "LogisticRegression",
            },
            "fp_b": {
                "shape": {"rows": 10000, "cols": 50},
                "n_numeric": 40,
                "n_categorical": 5,
                "n_classes": 2,
                "total_missing_pct": 30.0,
                "imbalance_ratio": 10.0,
                "estimated_ohe_dim": 1000,
                "best_model": "RandomForest",
            },
        }
    }

    query_profile = {
        "shape": {"rows": 520, "cols": 22},
        "n_numeric": 11,
        "n_categorical": 5,
        "n_classes": 2,
        "total_missing_pct": 6.0,
        "imbalance_ratio": 2.2,
        "estimated_ohe_dim": 120,
    }

    sims = memory.find_similar_datasets(query_profile, top_k=2)

    assert len(sims) == 2
    assert sims[0]["fingerprint"] == "fp_a"
    assert sims[0]["best_model"] == "LogisticRegression"
    assert "cosine_similarity" in sims[0]
    assert "euclidean_distance" in sims[0]
    assert "combined_similarity" in sims[0]