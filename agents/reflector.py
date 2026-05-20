from typing import Any, Dict, List, Tuple

import numpy as np


def _append_unique(xs: List[str], value: str) -> None:
    if value not in xs:
        xs.append(value)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _compute_statistical_tests(all_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare the top two models using CV fold scores.
    Preference order:
    1) selection_score
    2) cv_mean_balanced_accuracy
    3) cv_mean_f1_macro
    """
    if len(all_metrics) < 2:
        return {"available": False, "reason": "Not enough models to compare."}

    sorted_metrics = sorted(
        all_metrics,
        key=lambda m: (
            _safe_float(m.get("selection_score"), -1.0),
            _safe_float(m.get("cv_mean_balanced_accuracy"), -1.0),
            _safe_float(m.get("cv_mean_f1_macro"), -1.0),
        ),
        reverse=True,
    )

    best = sorted_metrics[0]
    runner_up = sorted_metrics[1]

    a = best.get("cv_fold_scores_balanced_accuracy", [])
    b = runner_up.get("cv_fold_scores_balanced_accuracy", [])

    if not a or not b:
        return {"available": False, "reason": "CV fold score vectors not found."}

    if len(a) != len(b):
        return {"available": False, "reason": "Fold score lengths differ."}

    if len(a) < 3:
        return {"available": False, "reason": "Too few folds for meaningful paired testing."}

    result = {
        "available": True,
        "best_model": best.get("model"),
        "runner_up_model": runner_up.get("model"),
        "n_folds": len(a),
    }

    try:
        from scipy.stats import ttest_rel, wilcoxon, bootstrap

        a_arr = np.asarray(a, dtype=float)
        b_arr = np.asarray(b, dtype=float)
        diff = a_arr - b_arr

        ttest = ttest_rel(a_arr, b_arr, alternative="two-sided")
        result["paired_ttest"] = {
            "statistic": float(ttest.statistic),
            "pvalue": float(ttest.pvalue),
        }

        wil = wilcoxon(a_arr, b_arr, alternative="two-sided", method="auto")
        result["wilcoxon"] = {
            "statistic": float(wil.statistic),
            "pvalue": float(wil.pvalue),
        }

        boot = bootstrap(
            (diff,),
            np.mean,
            confidence_level=0.95,
            n_resamples=2000,
            method="BCa",
            random_state=42,
        )
        result["bootstrap_ci_mean_difference_balanced_accuracy"] = {
            "low": float(boot.confidence_interval.low),
            "high": float(boot.confidence_interval.high),
            "mean_difference": float(np.mean(diff)),
        }

    except Exception as e:
        result["available"] = False
        result["reason"] = f"Statistical test failed: {type(e).__name__}: {e}"

    return result


def _per_class_diagnosis(
    classification_report_dict: Dict[str, Any] | None,
    confusion_matrix: List[List[int]] | None,
) -> Dict[str, Any]:
    if not classification_report_dict:
        return {
            "available": False,
            "reason": "classification_report_dict not provided.",
            "notes": [],
        }

    class_keys = [
        k for k in classification_report_dict.keys()
        if k not in {"accuracy", "macro avg", "weighted avg"}
    ]

    if len(class_keys) < 2:
        return {
            "available": False,
            "reason": "Not enough per-class entries in classification_report_dict.",
            "notes": [],
        }

    supports = {
        k: _safe_float(classification_report_dict[k].get("support", 0), 0.0)
        for k in class_keys
    }

    minority_class = min(supports, key=supports.get)
    majority_class = max(supports, key=supports.get)

    minority_precision = _safe_float(classification_report_dict[minority_class].get("precision", 0.0))
    minority_recall = _safe_float(classification_report_dict[minority_class].get("recall", 0.0))
    minority_f1 = _safe_float(classification_report_dict[minority_class].get("f1-score", 0.0))

    majority_precision = _safe_float(classification_report_dict[majority_class].get("precision", 0.0))
    majority_recall = _safe_float(classification_report_dict[majority_class].get("recall", 0.0))
    majority_f1 = _safe_float(classification_report_dict[majority_class].get("f1-score", 0.0))

    notes: List[str] = []
    false_positive_rate = None
    false_negative_rate = None
    false_positive_count = None
    false_negative_count = None

    if confusion_matrix and len(confusion_matrix) == 2 and len(confusion_matrix[0]) == 2:
        tn, fp = confusion_matrix[0]
        fn, tp = confusion_matrix[1]

        false_positive_count = int(fp)
        false_negative_count = int(fn)

        denom_neg = tn + fp
        denom_pos = tp + fn

        false_positive_rate = float(fp / denom_neg) if denom_neg > 0 else 0.0
        false_negative_rate = float(fn / denom_pos) if denom_pos > 0 else 0.0

        if fn > fp:
            notes.append("False negatives exceed false positives in the binary confusion matrix.")
        elif fp > fn:
            notes.append("False positives exceed false negatives in the binary confusion matrix.")
        else:
            notes.append("False positives and false negatives are balanced in the binary confusion matrix.")

    return {
        "available": True,
        "minority_class": minority_class,
        "majority_class": majority_class,
        "minority_precision": minority_precision,
        "minority_recall": minority_recall,
        "minority_f1": minority_f1,
        "majority_precision": majority_precision,
        "majority_recall": majority_recall,
        "majority_f1": majority_f1,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "false_positive_count": false_positive_count,
        "false_negative_count": false_negative_count,
        "notes": notes,
    }


def _generalization_diagnosis(evaluation: Dict[str, Any]) -> List[str]:
    notes: List[str] = []

    holdout_bal_acc = _safe_float(evaluation.get("balanced_accuracy"), 0.0)
    cv_mean_bal_acc_raw = evaluation.get("cv_mean_balanced_accuracy")

    if cv_mean_bal_acc_raw is None:
        notes.append("Cross-validation is disabled, so only hold-out performance is available.")
        return notes

    cv_mean_bal_acc = _safe_float(cv_mean_bal_acc_raw, 0.0)

    if holdout_bal_acc < 0.70 and cv_mean_bal_acc < 0.70:
        notes.append(
            "Both hold-out and cross-validation balanced accuracy are low, suggesting possible underfitting."
        )

    if cv_mean_bal_acc - holdout_bal_acc > 0.05:
        notes.append(
            "Cross-validation performance is noticeably better than hold-out performance, suggesting possible overfitting or split instability."
        )

    if holdout_bal_acc - cv_mean_bal_acc > 0.05:
        notes.append(
            "Hold-out performance is noticeably better than cross-validation performance, suggesting a favorable split or unstable ranking."
        )

    return notes


def _derive_recommended_actions(
    issues: List[str],
    per_class: Dict[str, Any],
    statistical_tests: Dict[str, Any],
) -> List[str]:
    actions: List[str] = []

    if "Class imbalance is substantial." in issues:
        _append_unique(actions, "enable_imbalance_controls")
        _append_unique(actions, "switch_to_precision_aware_selection")

    if "Model ranking may be unstable across folds." in issues:
        _append_unique(actions, "focus_top_models")
        _append_unique(actions, "increase_search_budget")

    if per_class.get("available"):
        minority_precision = _safe_float(per_class.get("minority_precision"), 0.0)
        minority_recall = _safe_float(per_class.get("minority_recall"), 0.0)
        fp_rate = per_class.get("false_positive_rate")
        fn_rate = per_class.get("false_negative_rate")
        fp_count = per_class.get("false_positive_count")
        fn_count = per_class.get("false_negative_count")

        if minority_precision + 0.10 < minority_recall:
            _append_unique(actions, "raise_decision_threshold")
        elif minority_recall + 0.10 < minority_precision:
            _append_unique(actions, "lower_decision_threshold")

        if "raise_decision_threshold" in actions and "lower_decision_threshold" in actions:
            if fp_count is not None and fn_count is not None:
                if fp_count > fn_count:
                    actions = [a for a in actions if a != "lower_decision_threshold"]
                elif fn_count > fp_count:
                    actions = [a for a in actions if a != "raise_decision_threshold"]
                else:
                    actions = [a for a in actions if a != "lower_decision_threshold"]
            elif fp_rate is not None and fn_rate is not None:
                if fp_rate > fn_rate:
                    actions = [a for a in actions if a != "lower_decision_threshold"]
                else:
                    actions = [a for a in actions if a != "raise_decision_threshold"]
            else:
                actions = [a for a in actions if a != "lower_decision_threshold"]

    if statistical_tests.get("available"):
        diff_ci = statistical_tests.get("bootstrap_ci_mean_difference_balanced_accuracy")
        if diff_ci is not None:
            if diff_ci["low"] <= 0.0 <= diff_ci["high"]:
                _append_unique(actions, "focus_top_models")

    return actions


def reflect(
    dataset_profile: Dict[str, Any],
    evaluation: Dict[str, Any],
    all_metrics: List[Dict[str, Any]],
    classification_report_dict: Dict[str, Any] | None = None,
    confusion_matrix: List[List[int]] | None = None,
) -> Dict[str, Any]:
    best_model = evaluation.get("model")
    bal_acc = _safe_float(evaluation.get("balanced_accuracy"), 0.0)
    f1_macro = _safe_float(evaluation.get("f1_macro"), 0.0)
    imb = _safe_float(dataset_profile.get("imbalance_ratio"), 1.0)

    issues: List[str] = []
    suggestions: List[str] = []

    encoding_strategy = dataset_profile.get("encoding_strategy", {})
    compact_ohe_applied = bool(encoding_strategy.get("compact_ohe_applied", False))
    high_card_cols = dataset_profile.get("high_cardinality_categoricals", [])
    estimated_ohe_dim = int(dataset_profile.get("estimated_ohe_dim", 0) or 0)
    n_constant_columns = int(dataset_profile.get("n_constant_columns", 0) or 0)

    dummy = next((m for m in all_metrics if "Dummy" in str(m.get("model", ""))), None)
    if dummy is not None:
        dummy_ba = _safe_float(dummy.get("balanced_accuracy"), 0.0)
        improvement = bal_acc - dummy_ba
        if improvement < 0.05:
            _append_unique(
                issues,
                f"Best model only {improvement:.3f} better than baseline. Weak signal or pipeline issues.",
            )
            _append_unique(
                suggestions,
                "Check for target leakage, verify target quality, or improve feature engineering.",
            )

    if dataset_profile.get("shape", {}).get("rows", 0) < 1000:
        _append_unique(
            suggestions,
            "Dataset is small; interpret perfect or near-perfect scores carefully and prefer simpler, more stable approaches.",
        )
        _append_unique(
            suggestions,
            "Because the dataset is small, watch for unstable results from a single train/test split.",
        )

    if high_card_cols:
        if compact_ohe_applied:
            _append_unique(
                suggestions,
                "High-cardinality features were detected, and compact OHE mitigation was applied.",
            )
        else:
            _append_unique(issues, "High-cardinality categorical features may increase encoding complexity.")
            _append_unique(
                suggestions,
                "Consider reviewing encoding strategy and guarding against one-hot expansion.",
            )

    if estimated_ohe_dim > 100:
        if compact_ohe_applied:
            _append_unique(
                suggestions,
                "Large pre-mitigation OHE risk was detected, but compact OHE was applied to control category expansion.",
            )
        else:
            _append_unique(issues, "Estimated one-hot expansion is large.")
            _append_unique(
                suggestions,
                "Watch memory usage and overfitting risk; consider sparse encoding or different preprocessing choices.",
            )

    if n_constant_columns > 0:
        _append_unique(
            suggestions,
            "Review constant or near-constant columns; they may add little predictive value.",
        )

    if f1_macro < 0.60:
        _append_unique(issues, "Macro F1 score is modest (<0.60).")
        _append_unique(
            suggestions,
            "Try different models, tune hyperparameters, or improve preprocessing.",
        )

    if imb >= 3.0:
        _append_unique(issues, "Class imbalance is substantial.")
        _append_unique(
            suggestions,
            "Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.",
        )

    statistical_tests = _compute_statistical_tests(all_metrics)

    if statistical_tests.get("available"):
        p_t = _safe_float(statistical_tests["paired_ttest"]["pvalue"], 1.0)
        p_w = _safe_float(statistical_tests["wilcoxon"]["pvalue"], 1.0)

        diff_ci = statistical_tests.get("bootstrap_ci_mean_difference_balanced_accuracy")
        ci_width = None
        if diff_ci is not None:
            ci_width = diff_ci["high"] - diff_ci["low"]

        if p_t >= 0.05 and p_w >= 0.05:
            _append_unique(
                suggestions,
                "The top two models are not clearly separated by paired statistical tests across CV folds.",
            )
        else:
            _append_unique(
                suggestions,
                "The top model shows statistically supported superiority over the runner-up across CV folds.",
            )

        if ci_width is not None and ci_width > 0.05:
            _append_unique(
                suggestions,
                "Bootstrap confidence interval for fold-wise balanced-accuracy difference is relatively wide, suggesting instability.",
            )
            _append_unique(issues, "Model ranking may be unstable across folds.")
    else:
        _append_unique(
            suggestions,
            f"Statistical comparison not available: {statistical_tests.get('reason', 'unknown reason')}.",
        )

    per_class = _per_class_diagnosis(classification_report_dict, confusion_matrix)

    if per_class.get("available"):
        minority_precision = _safe_float(per_class.get("minority_precision"), 0.0)
        minority_recall = _safe_float(per_class.get("minority_recall"), 0.0)

        if minority_recall < 0.60:
            _append_unique(issues, "Minority-class recall is weak.")
            _append_unique(
                suggestions,
                "The minority class appears difficult; consider stronger imbalance handling or threshold adjustment.",
            )

        if minority_recall + 0.10 < _safe_float(per_class.get("majority_recall"), 0.0):
            _append_unique(
                suggestions,
                "The minority class is substantially harder than the majority class.",
            )

        if minority_precision + 0.10 < minority_recall:
            _append_unique(
                suggestions,
                "Minority-class recall is higher than precision, suggesting more false positives.",
            )

        if minority_recall + 0.10 < minority_precision:
            _append_unique(
                suggestions,
                "Minority-class precision is higher than recall, suggesting more false negatives.",
            )

        for n in per_class.get("notes", []):
            _append_unique(suggestions, n)
    else:
        _append_unique(suggestions, "Per-class diagnostic information was not available.")

    generalization_notes = _generalization_diagnosis(evaluation)
    for n in generalization_notes:
        _append_unique(suggestions, n)

    recommended_actions = _derive_recommended_actions(
        issues=issues,
        per_class=per_class,
        statistical_tests=statistical_tests,
    )

    replan_recommended = False
    if issues and f1_macro < 0.95:
        replan_recommended = True

    if statistical_tests.get("available"):
        p_t = _safe_float(statistical_tests["paired_ttest"]["pvalue"], 1.0)
        p_w = _safe_float(statistical_tests["wilcoxon"]["pvalue"], 1.0)
        diff_ci = statistical_tests.get("bootstrap_ci_mean_difference_balanced_accuracy")
        ci_width = None
        if diff_ci is not None:
            ci_width = diff_ci["high"] - diff_ci["low"]

        if (p_t >= 0.05 and p_w >= 0.05) or (ci_width is not None and ci_width > 0.05):
            replan_recommended = True

    status = "needs_attention" if issues else "ok"

    return {
        "status": status,
        "best_model": best_model,
        "issues": issues,
        "suggestions": suggestions,
        "recommended_actions": recommended_actions,
        "replan_recommended": replan_recommended,
        "statistical_tests": statistical_tests,
        "per_class_diagnosis": per_class,
    }


def should_replan(reflection: Dict[str, Any]) -> bool:
    return bool(reflection.get("replan_recommended", False))


def derive_replan_settings(
    reflection: Dict[str, Any],
    plan_settings: Dict[str, Any],
    dataset_profile: Dict[str, Any],
) -> Dict[str, Any]:
    new_settings = dict(plan_settings)
    issues = reflection.get("issues", [])
    actions = reflection.get("recommended_actions", [])

    if "Class imbalance is substantial." in issues or "enable_imbalance_controls" in actions:
        new_settings["use_smote"] = True
        new_settings["threshold_tuning"] = True

    # issue-based fallback so older tests still pass even if recommended_actions is absent
    if "Model ranking may be unstable across folds." in issues or "increase_search_budget" in actions:
        new_settings["use_tuning"] = True
        new_settings["search_budget_n_iter"] = max(
            int(new_settings.get("search_budget_n_iter", 5)),
            8,
        )
        new_settings["cv_folds"] = max(
            int(new_settings.get("cv_folds", 5)),
            5,
        )

    if "switch_to_precision_aware_selection" in actions:
        new_settings["selection_policy"] = "composite"
        new_settings["selection_minority_precision_floor"] = 0.40
        new_settings["selection_score_weights"] = {
            "balanced_accuracy": 0.40,
            "f1_macro": 0.15,
            "minority_precision": 0.30,
            "minority_recall": 0.15,
        }
        new_settings["threshold_objective"] = "minority_recall_priority"
        new_settings["threshold_minority_precision_floor"] = 0.35
        new_settings["threshold_grid_mode"] = "recall_focused"

    if "focus_top_models" in actions:
        new_settings["focus_top_models_only"] = True

    if "raise_decision_threshold" in actions:
        new_settings["threshold_objective"] = "precision_guarded"
        new_settings["threshold_minority_precision_floor"] = max(
            _safe_float(new_settings.get("threshold_minority_precision_floor"), 0.35),
            0.45,
        )
        new_settings["threshold_grid_mode"] = "precision_focused"

    elif "lower_decision_threshold" in actions:
        new_settings["threshold_objective"] = "minority_recall_priority"
        new_settings["threshold_minority_precision_floor"] = max(
            _safe_float(new_settings.get("threshold_minority_precision_floor"), 0.0),
            0.25,
        )
        new_settings["threshold_grid_mode"] = "recall_focused"

    if (
        "High-cardinality categorical features may increase encoding complexity." in issues
        or "Estimated one-hot expansion is large." in issues
    ):
        new_settings["encoding_mode"] = "compact_ohe"

    return new_settings


def apply_replan_strategy(
    plan: List[str],
    dataset_profile: Dict[str, Any],
    reflection: Dict[str, Any],
) -> Tuple[List[str], Dict[str, Any]]:
    new_plan = list(plan)
    new_profile = dict(dataset_profile)

    notes = list(new_profile.get("notes", []))
    notes.append("Replan: adjusting strategy after reflection.")
    new_profile["notes"] = notes

    issues = reflection.get("issues", [])
    actions = reflection.get("recommended_actions", [])

    if "Class imbalance is substantial." in issues or "enable_imbalance_controls" in actions:
        if "replan_enable_imbalance_controls" not in new_plan:
            new_plan.append("replan_enable_imbalance_controls")

    if "switch_to_precision_aware_selection" in actions:
        if "replan_switch_selection_metric" not in new_plan:
            new_plan.append("replan_switch_selection_metric")

    if "focus_top_models" in actions:
        if "replan_focus_top_models" not in new_plan:
            new_plan.append("replan_focus_top_models")

    if "Model ranking may be unstable across folds." in issues or "increase_search_budget" in actions:
        if "replan_increase_search_budget" not in new_plan:
            new_plan.append("replan_increase_search_budget")

    if "raise_decision_threshold" in actions:
        if "replan_raise_decision_threshold" not in new_plan:
            new_plan.append("replan_raise_decision_threshold")
    elif "lower_decision_threshold" in actions:
        if "replan_lower_decision_threshold" not in new_plan:
            new_plan.append("replan_lower_decision_threshold")

    if (
        "High-cardinality categorical features may increase encoding complexity." in issues
        or "Estimated one-hot expansion is large." in issues
    ):
        if "replan_compact_ohe" not in new_plan:
            new_plan.append("replan_compact_ohe")

    if "replan_attempt" not in new_plan:
        new_plan.append("replan_attempt")

    return new_plan, new_profile