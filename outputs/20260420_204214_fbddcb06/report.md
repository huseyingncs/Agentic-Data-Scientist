# Agentic Data Scientist Report

**Run ID:** `20260420_204214_fbddcb06`  
**Started (UTC):** 2026-04-20T20:42:14Z  
**Dataset:** `data/global_corporate_ghg_emissions_2022_2023.csv`  
**Target:** `third_party_verified`  
**Fingerprint:** `fp_e27eda70032c`  

## Dataset Profile
- Rows: **508**
- Columns: **21**
- Classification: **True**
- Imbalance ratio: **3.233**

**Feature Types**
- Numeric (9): reporting_year, scope1_mt_co2e, scope2_location_mt_co2e, scope2_market_mt_co2e, scope3_total_mt_co2e, scope1_plus_scope2_location_mt, emissions_intensity_mt_per_musd, revenue_usd_millions, net_zero_target_year
- Categorical (11): company_id, company_name, ticker, country, region, sector, industry, reporting_standard, data_source, notes, data_collection_date

**Notes**
- Small dataset (<1000 rows): prefer simpler models / guard against overfitting.
- Overall missingness is notable (>10%): review imputation strategy carefully.
- High-cardinality categorical features detected: company_id, company_name, ticker, industry, notes
- Constant/near-constant columns detected: data_collection_date
- Estimated one-hot expansion is large (>100): watch memory usage and overfitting.
- Imbalance detected (ratio >= 3.0): prioritise macro metrics / balanced accuracy.
- Compact OHE mitigation applied: rare categories grouped and category expansion capped.
- Replan: adjusting strategy after reflection.

## Plan
- profile_dataset
- handle_missing_data
- watch_high_cardinality_categoricals
- watch_large_ohe_expansion
- review_constant_columns
- build_preprocessor
- check_small_dataset_strategy
- select_models
- prioritize_model:SVC_RBF
- consider_imbalance_strategy
- tune_hyperparameters
- train_models
- evaluate
- reflect
- write_report
- replan_enable_imbalance_controls
- replan_switch_selection_metric
- replan_focus_top_models
- replan_attempt

## Results (Best Model)
**Model:** `RandomForest`

- Accuracy: **0.922**
- Balanced accuracy: **0.862**
- Macro F1: **0.884**
- Macro Precision: **0.913**
- Macro Recall: **0.862**
- Threshold tuned: **True**
- Threshold used: **0.5**
- SMOTE used: **True**
- Hyperparameter tuning used: **True**

- Balanced Accuracy 95% Bootstrap CI: **[0.871, 0.954]** (SE=0.020)
- F1 Macro 95% Bootstrap CI: **[0.864, 0.937]** (SE=0.019)


## Reflection Summary
**Status:** `needs_attention`  
**Replan recommended:** `True`  
**Improvement from previous iteration:** `{'balanced_accuracy': -0.001603, 'minority_precision': 0.108333, 'selection_score': -0.032742}`  
**Diminishing returns:** `False`  

**Issues**
- Class imbalance is substantial.

**Suggestions**
- Dataset is small; interpret perfect or near-perfect scores carefully and prefer simpler, more stable approaches.
- Because the dataset is small, watch for unstable results from a single train/test split.
- High-cardinality features were detected, and compact OHE mitigation was applied.
- Large pre-mitigation OHE risk was detected, but compact OHE was applied to control category expansion.
- Review constant or near-constant columns; they may add little predictive value.
- Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.
- The top two models are not clearly separated by paired statistical tests across CV folds.
- The minority class is substantially harder than the majority class.
- Minority-class precision is higher than recall, suggesting more false negatives.
- False positives exceed false negatives in the binary confusion matrix.

## Classification Report
~~~text
              precision    recall  f1-score   support

       False       0.90      0.75      0.82        24
        True       0.93      0.97      0.95        78

    accuracy                           0.92       102
   macro avg       0.91      0.86      0.88       102
weighted avg       0.92      0.92      0.92       102

~~~

## All Candidate Metrics
~~~json
[
  {
    "model": "RandomForest",
    "accuracy": 0.9215686274509803,
    "balanced_accuracy": 0.8621794871794872,
    "f1_macro": 0.884090909090909,
    "precision_macro": 0.9134146341463415,
    "recall_macro": 0.8621794871794872,
    "threshold_tuned": true,
    "threshold_used": 0.5,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": 0.8511278195488721,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.8972431077694235,
        "f1_macro": 0.8972431077694235,
        "minority_precision": 0.8421052631578947,
        "minority_recall": 0.8421052631578947,
        "false_positive_rate": 0.047619047619047616
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": true,
    "tuning_used": true,
    "tuning_best_score": 0.8908856111526015,
    "tuning_best_params": {
      "model__n_estimators": 200,
      "model__min_samples_split": 10,
      "model__min_samples_leaf": 1,
      "model__max_depth": 20
    },
    "search_budget_n_iter": 5,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.9052122241086588,
    "cv_std_balanced_accuracy": 0.044411016324596715,
    "cv_mean_f1_macro": 0.899484985867691,
    "cv_std_f1_macro": 0.04327927786119157,
    "cv_fold_scores_balanced_accuracy": [
      0.8758064516129033,
      0.9393039049235994,
      0.8646010186757216,
      0.9758064516129032,
      0.8705432937181664
    ],
    "cv_fold_scores_f1_macro": [
      0.8822564102564102,
      0.9474594594594594,
      0.8392857142857142,
      0.9510179399314654,
      0.8774054054054055
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.9052122241086588,
      "std": 0.044411016324596715,
      "standard_error": 0.019935959273585175,
      "ci_low": 0.8714601018675723,
      "ci_high": 0.9539049235993209,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.899484985867691,
      "std": 0.04327927786119157,
      "standard_error": 0.01935593449865672,
      "ci_low": 0.864097930897931,
      "ci_high": 0.9365539379020532,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.9052122241086588,
        "std": 0.044411016324596715,
        "standard_error": 0.019935959273585175,
        "ci_low": 0.8714601018675723,
        "ci_high": 0.9539049235993209,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.899484985867691,
        "std": 0.04327927786119157,
        "standard_error": 0.01935593449865672,
        "ci_low": 0.864097930897931,
        "ci_high": 0.9365539379020532,
        "degenerate": false
      }
    },
    "execution_status": "ok",
    "fallback_strategy": null,
    "minority_class": false,
    "majority_class": true,
    "minority_precision": 0.9,
    "minority_recall": 0.75,
    "minority_f1": 0.8181818181818182,
    "majority_precision": 0.926829268292683,
    "majority_recall": 0.9743589743589743,
    "majority_f1": 0.9500000000000001,
    "false_positive_rate": 0.02564102564102564,
    "false_negative_rate": 0.25,
    "false_positive_count": 2,
    "false_negative_count": 6,
    "binary_confusion_matrix_majority_first": [
      [
        76,
        2
      ],
      [
        6,
        18
      ]
    ],
    "selection_score": 0.8795076375236173,
    "selection_primary_balanced_accuracy": 0.9052122241086588,
    "selection_primary_f1_macro": 0.899484985867691,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": true,
    "selection_penalty": 0.0
  },
  {
    "model": "GradientBoosting",
    "accuracy": 0.9019607843137255,
    "balanced_accuracy": 0.8637820512820513,
    "f1_macro": 0.8637820512820513,
    "precision_macro": 0.8637820512820513,
    "recall_macro": 0.8637820512820513,
    "threshold_tuned": true,
    "threshold_used": 0.6,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": 0.8511278195488721,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.8972431077694235,
        "f1_macro": 0.8972431077694235,
        "minority_precision": 0.8421052631578947,
        "minority_recall": 0.8421052631578947,
        "false_positive_rate": 0.047619047619047616
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": true,
    "tuning_used": true,
    "tuning_best_score": 0.8892830470500374,
    "tuning_best_params": {
      "model__subsample": 0.85,
      "model__n_estimators": 100,
      "model__max_depth": 3,
      "model__learning_rate": 0.1
    },
    "search_budget_n_iter": 5,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.9122495755517827,
    "cv_std_balanced_accuracy": 0.050849729735158535,
    "cv_mean_f1_macro": 0.9009028598357343,
    "cv_std_f1_macro": 0.051890517905775944,
    "cv_fold_scores_balanced_accuracy": [
      0.9008064516129033,
      0.9656196943972835,
      0.8463497453310695,
      0.9758064516129032,
      0.8726655348047538
    ],
    "cv_fold_scores_f1_macro": [
      0.9008064516129033,
      0.9656196943972835,
      0.834016393442623,
      0.9510179399314654,
      0.8530538197943963
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.9122495755517827,
      "std": 0.050849729735158535,
      "standard_error": 0.022675406050200155,
      "ci_low": 0.87339558573854,
      "ci_high": 0.9587691001697793,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.9009028598357343,
      "std": 0.051890517905775944,
      "standard_error": 0.023013203843058008,
      "ci_low": 0.8612241880107462,
      "ci_high": 0.9468163440540802,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.9122495755517827,
        "std": 0.050849729735158535,
        "standard_error": 0.022675406050200155,
        "ci_low": 0.87339558573854,
        "ci_high": 0.9587691001697793,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.9009028598357343,
        "std": 0.051890517905775944,
        "standard_error": 0.023013203843058008,
        "ci_low": 0.8612241880107462,
        "ci_high": 0.9468163440540802,
        "degenerate": false
      }
    },
    "execution_status": "ok",
    "fallback_strategy": null,
    "minority_class": false,
    "majority_class": true,
    "minority_precision": 0.7916666666666666,
    "minority_recall": 0.7916666666666666,
    "minority_f1": 0.7916666666666666,
    "majority_precision": 0.9358974358974359,
    "majority_recall": 0.9358974358974359,
    "majority_f1": 0.9358974358974359,
    "false_positive_rate": 0.0641025641025641,
    "false_negative_rate": 0.20833333333333334,
    "false_positive_count": 5,
    "false_negative_count": 5,
    "binary_confusion_matrix_majority_first": [
      [
        73,
        5
      ],
      [
        5,
        19
      ]
    ],
    "selection_score": 0.8562852591960733,
    "selection_primary_balanced_accuracy": 0.9122495755517827,
    "selection_primary_f1_macro": 0.9009028598357343,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": true,
    "selection_penalty": 0.0
  }
]
~~~

## Reflection Payload
~~~json
{
  "status": "needs_attention",
  "best_model": "RandomForest",
  "issues": [
    "Class imbalance is substantial."
  ],
  "suggestions": [
    "Dataset is small; interpret perfect or near-perfect scores carefully and prefer simpler, more stable approaches.",
    "Because the dataset is small, watch for unstable results from a single train/test split.",
    "High-cardinality features were detected, and compact OHE mitigation was applied.",
    "Large pre-mitigation OHE risk was detected, but compact OHE was applied to control category expansion.",
    "Review constant or near-constant columns; they may add little predictive value.",
    "Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.",
    "The top two models are not clearly separated by paired statistical tests across CV folds.",
    "The minority class is substantially harder than the majority class.",
    "Minority-class precision is higher than recall, suggesting more false negatives.",
    "False positives exceed false negatives in the binary confusion matrix."
  ],
  "recommended_actions": [
    "enable_imbalance_controls",
    "switch_to_precision_aware_selection",
    "lower_decision_threshold",
    "focus_top_models"
  ],
  "replan_recommended": true,
  "statistical_tests": {
    "available": true,
    "best_model": "RandomForest",
    "runner_up_model": "GradientBoosting",
    "n_folds": 5,
    "paired_ttest": {
      "statistic": -0.8388767768888425,
      "pvalue": 0.4487453446540069
    },
    "wilcoxon": {
      "statistic": 2.0,
      "pvalue": 0.375
    },
    "bootstrap_ci_mean_difference_balanced_accuracy": {
      "low": -0.020950764006791123,
      "high": 0.006876061120543331,
      "mean_difference": -0.007037351443123896
    }
  },
  "per_class_diagnosis": {
    "available": true,
    "minority_class": "False",
    "majority_class": "True",
    "minority_precision": 0.9,
    "minority_recall": 0.75,
    "minority_f1": 0.8181818181818182,
    "majority_precision": 0.926829268292683,
    "majority_recall": 0.9743589743589743,
    "majority_f1": 0.95,
    "false_positive_rate": 0.25,
    "false_negative_rate": 0.02564102564102564,
    "false_positive_count": 6,
    "false_negative_count": 2,
    "notes": [
      "False positives exceed false negatives in the binary confusion matrix."
    ]
  },
  "improvement_from_previous_iter": {
    "balanced_accuracy": -0.001603,
    "minority_precision": 0.108333,
    "selection_score": -0.032742
  },
  "significant_improvement": false,
  "diminishing_returns": false
}
~~~
