from tools.modelling import get_encoding_strategy


def test_compact_ohe_is_enabled_for_high_cardinality_profile():
    profile = {
        "shape": {"rows": 500, "cols": 10},
        "estimated_ohe_dim": 1200,
        "high_cardinality_categoricals": ["company_id", "ticker"],
    }

    strategy = get_encoding_strategy(profile)

    assert strategy["compact_ohe_applied"] is True
    assert strategy["handle_unknown"] == "infrequent_if_exist"
    assert strategy["max_categories"] is not None