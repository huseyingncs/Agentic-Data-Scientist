from typing import Any, Dict, List, Optional


def make_step(name: str, reason: str, enabled: bool = True) -> Dict[str, Any]:
    return {
        "name": name,
        "reason": reason,
        "enabled": enabled,
    }


def _default_selection_weights(is_binary_imbalanced: bool) -> Dict[str, float]:
    if is_binary_imbalanced:
        return {
            "balanced_accuracy": 0.40,
            "f1_macro": 0.15,
            "minority_precision": 0.30,
            "minority_recall": 0.15,
        }

    return {
        "balanced_accuracy": 0.60,
        "f1_macro": 0.40,
        "minority_precision": 0.0,
        "minority_recall": 0.0,
    }


def create_plan(
    dataset_profile: Dict[str, Any],
    memory_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rows = int(dataset_profile.get("shape", {}).get("rows", 0) or 0)
    imb = float(dataset_profile.get("imbalance_ratio") or 1.0)
    is_classification = bool(dataset_profile.get("is_classification", True))
    n_classes = int(dataset_profile.get("n_classes", 0) or 0)
    estimated_ohe_dim = int(dataset_profile.get("estimated_ohe_dim", 0) or 0)
    n_constant_columns = int(dataset_profile.get("n_constant_columns", 0) or 0)

    total_missing_pct = dataset_profile.get("total_missing_pct")
    if total_missing_pct is None:
        missing_dict = dataset_profile.get("missing_pct", {})
        total_missing_pct = max(missing_dict.values()) if missing_dict else 0.0
    total_missing_pct = float(total_missing_pct or 0.0)

    high_card_cols = dataset_profile.get("high_cardinality_categoricals")
    if high_card_cols is None:
        n_high = int(dataset_profile.get("n_high_cardinality_categoricals", 0) or 0)
        high_card_cols = ["high_card_feature"] * n_high if n_high > 0 else []
    high_card_cols = list(high_card_cols)

    exact_match = None
    similar_datasets: List[Dict[str, Any]] = []

    if memory_hint:
        if isinstance(memory_hint, dict) and (
            "exact_match" in memory_hint or "similar_datasets" in memory_hint
        ):
            exact_match = memory_hint.get("exact_match")
            similar_datasets = memory_hint.get("similar_datasets", []) or []
        else:
            exact_match = memory_hint

    prioritized_model = None
    memory_mode = "none"
    memory_confidence = "none"

    if exact_match and isinstance(exact_match, dict):
        prioritized_model = exact_match.get("best_model")
        memory_mode = "exact"
        memory_confidence = "high"
    elif similar_datasets:
        top_similar = similar_datasets[0]
        top_conf = str(top_similar.get("memory_confidence", "low")).lower()

        if top_conf in {"medium", "high"} and top_similar.get("best_model"):
            prioritized_model = top_similar.get("best_model")
            memory_mode = "similarity"
            memory_confidence = top_conf
        else:
            memory_mode = "similarity"
            memory_confidence = top_conf

    is_binary_imbalanced = bool(is_classification and n_classes == 2 and imb >= 3.0)

    settings = {
        "memory_mode": memory_mode,
        "memory_confidence": memory_confidence,
        "similarity_top_k": len(similar_datasets),
        "threshold_tuning": bool(is_classification),
        "threshold_objective": (
            "balanced_accuracy_with_precision_floor"
            if is_binary_imbalanced
            else "balanced_accuracy"
        ),
        "threshold_grid_mode": "standard",
        "threshold_minority_precision_floor": 0.35 if is_binary_imbalanced else None,
        "use_smote": bool(is_binary_imbalanced),
        "use_tuning": bool(rows <= 5000),
        "cv_folds": 3 if rows < 300 else 5,
        "search_budget_n_iter": 3 if rows > 5000 else 5,
        "encoding_mode": "compact_ohe" if (high_card_cols or estimated_ohe_dim > 100) else "standard_ohe",
        "selection_policy": "composite" if is_classification else "balanced_accuracy",
        "selection_minority_precision_floor": 0.35 if is_binary_imbalanced else None,
        "selection_score_weights": _default_selection_weights(is_binary_imbalanced),
        "focus_top_models_only": False,
    }

    steps: List[Dict[str, Any]] = []

    steps.append(make_step("profile_dataset", "Always profile the dataset first."))

    if not is_classification:
        steps.append(
            make_step(
                "warn_non_classification_target",
                "Target does not look like a classification target.",
            )
        )

    if total_missing_pct > 10:
        steps.append(
            make_step(
                "handle_missing_data",
                "Missingness is notable and should be handled carefully.",
            )
        )

    if len(high_card_cols) > 0:
        steps.append(
            make_step(
                "watch_high_cardinality_categoricals",
                "High-cardinality categorical features detected.",
            )
        )

    if estimated_ohe_dim > 100:
        steps.append(
            make_step(
                "watch_large_ohe_expansion",
                "Estimated one-hot expansion is large.",
            )
        )

    if n_constant_columns > 0:
        steps.append(
            make_step(
                "review_constant_columns",
                "Constant or near-constant columns were detected.",
            )
        )

    steps.append(
        make_step(
            "build_preprocessor",
            f"Use encoding mode: {settings['encoding_mode']}",
        )
    )

    if rows < 1000:
        steps.append(
            make_step(
                "check_small_dataset_strategy",
                "Small dataset detected; prefer stable and simpler approaches.",
            )
        )

    steps.append(
        make_step(
            "select_models",
            "Select candidate models based on dataset profile.",
        )
    )

    if is_binary_imbalanced:
        steps.append(
            make_step(
                "set_precision_guardrails",
                "Use minority-precision-aware ranking and constrained threshold tuning.",
            )
        )

    if prioritized_model:
        if memory_mode == "exact":
            reason = "Memory strongly suggests this model worked well previously on the same dataset."
        elif memory_mode == "similarity":
            reason = f"Memory suggests this model worked well on a semantically similar dataset with {memory_confidence} confidence."
        else:
            reason = "Memory provided a prior model hint."

        steps.append(make_step(f"prioritize_model:{prioritized_model}", reason))
    elif similar_datasets:
        steps.append(
            make_step(
                "consult_memory_hint",
                "Similar prior runs were found, but confidence was too low to prioritize any specific model.",
            )
        )

    if imb >= 3.0:
        steps.append(
            make_step(
                "consider_imbalance_strategy",
                "Class imbalance detected; consider SMOTE, threshold tuning, and precision-aware ranking.",
            )
        )

    if settings["use_tuning"]:
        steps.append(
            make_step(
                "tune_hyperparameters",
                f"Use lightweight search budget n_iter={settings['search_budget_n_iter']}.",
            )
        )

    steps.append(make_step("train_models", "Train all enabled candidates."))
    steps.append(make_step("evaluate", "Evaluate trained models."))
    steps.append(make_step("reflect", "Analyze model outcomes and generate suggestions."))
    steps.append(make_step("write_report", "Write markdown summary and save artefacts."))

    summary = [step["name"] for step in steps if step.get("enabled", True)]

    return {
        "steps": steps,
        "settings": settings,
        "summary": summary,
    }
