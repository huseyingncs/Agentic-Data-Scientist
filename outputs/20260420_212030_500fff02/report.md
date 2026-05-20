# Agentic Data Scientist Report

**Run ID:** `20260420_212030_500fff02`  
**Started (UTC):** 2026-04-20T21:20:30Z  
**Dataset:** `data/global_corporate_ghg_emissions_cleaned.csv`  
**Target:** `third_party_verified`  
**Fingerprint:** `fp_a19eea707fd3`  

## Dataset Profile
- Rows: **508**
- Columns: **16**
- Classification: **True**
- Imbalance ratio: **3.233**

**Feature Types**
- Numeric (9): reporting_year, scope1_mt_co2e, scope2_location_mt_co2e, scope2_market_mt_co2e, scope3_total_mt_co2e, scope1_plus_scope2_location_mt, emissions_intensity_mt_per_musd, revenue_usd_millions, net_zero_target_year
- Categorical (6): country, region, sector, industry, reporting_standard, data_source

**Notes**
- Small dataset (<1000 rows): prefer simpler models / guard against overfitting.
- Overall missingness is notable (>10%): review imputation strategy carefully.
- High-cardinality categorical features detected: industry
- Estimated one-hot expansion is large (>100): watch memory usage and overfitting.
- Imbalance detected (ratio >= 3.0): prioritise macro metrics / balanced accuracy.
- Compact OHE mitigation applied: rare categories grouped and category expansion capped.
- Replan: adjusting strategy after reflection.

## Plan
- profile_dataset
- handle_missing_data
- watch_high_cardinality_categoricals
- watch_large_ohe_expansion
- build_preprocessor
- check_small_dataset_strategy
- select_models
- set_precision_guardrails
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
- replan_increase_search_budget
- replan_attempt

## Results (Best Model)
**Model:** `SVC_RBF`

- Accuracy: **0.912**
- Balanced accuracy: **0.856**
- Macro F1: **0.872**
- Macro Precision: **0.892**
- Macro Recall: **0.856**
- Threshold tuned: **True**
- Threshold used: **0.35**
- SMOTE used: **True**
- Hyperparameter tuning used: **True**

- Balanced Accuracy 95% Bootstrap CI: **[0.837, 0.932]** (SE=0.025)
- F1 Macro 95% Bootstrap CI: **[0.830, 0.908]** (SE=0.020)


## Reflection Summary
**Status:** `needs_attention`  
**Replan recommended:** `True`  
**Improvement from previous iteration:** `{'balanced_accuracy': -0.008013, 'minority_precision': 0.065476, 'selection_score': 0.003236}`  
**Diminishing returns:** `False`  

**Issues**
- Class imbalance is substantial.
- Model ranking may be unstable across folds.

**Suggestions**
- Dataset is small; interpret perfect or near-perfect scores carefully and prefer simpler, more stable approaches.
- Because the dataset is small, watch for unstable results from a single train/test split.
- High-cardinality features were detected, and compact OHE mitigation was applied.
- Large pre-mitigation OHE risk was detected, but compact OHE was applied to control category expansion.
- Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.
- The top two models are not clearly separated by paired statistical tests across CV folds.
- Bootstrap confidence interval for fold-wise balanced-accuracy difference is relatively wide, suggesting instability.
- The minority class is substantially harder than the majority class.
- Minority-class precision is higher than recall, suggesting more false negatives.
- False positives exceed false negatives in the binary confusion matrix.

## Classification Report
~~~text
              precision    recall  f1-score   support

       False       0.86      0.75      0.80        24
        True       0.93      0.96      0.94        78

    accuracy                           0.91       102
   macro avg       0.89      0.86      0.87       102
weighted avg       0.91      0.91      0.91       102

~~~

## All Candidate Metrics
~~~json
[
  {
    "model": "SVC_RBF",
    "accuracy": 0.9117647058823529,
    "balanced_accuracy": 0.8557692307692308,
    "f1_macro": 0.8716981132075472,
    "precision_macro": 0.8915343915343915,
    "recall_macro": 0.8557692307692308,
    "threshold_tuned": true,
    "threshold_used": 0.35,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": 0.8648127510021419,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.9051796157059315,
        "f1_macro": 0.9127473930623538,
        "minority_precision": 0.8888888888888888,
        "minority_recall": 0.8421052631578947,
        "false_positive_rate": 0.031746031746031744
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": true,
    "tuning_used": true,
    "tuning_best_score": 0.9056470936021906,
    "tuning_best_params": {
      "model__gamma": 0.01,
      "model__C": 1.0
    },
    "search_budget_n_iter": 8,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.884346349745331,
    "cv_std_balanced_accuracy": 0.05590323279314704,
    "cv_mean_f1_macro": 0.865722198293334,
    "cv_std_f1_macro": 0.04449399385225059,
    "cv_fold_scores_balanced_accuracy": [
      0.8016129032258064,
      0.949490662139219,
      0.8544142614601018,
      0.9435483870967742,
      0.8726655348047538
    ],
    "cv_fold_scores_f1_macro": [
      0.8016129032258064,
      0.9336065573770491,
      0.8480300187617261,
      0.8923076923076922,
      0.8530538197943963
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.884346349745331,
      "std": 0.05590323279314704,
      "standard_error": 0.02509056846201781,
      "ci_low": 0.836943972835314,
      "ci_high": 0.9317487266553479,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.865722198293334,
      "std": 0.04449399385225059,
      "standard_error": 0.01982762310707747,
      "ci_low": 0.8300400443559016,
      "ci_high": 0.9082314766401132,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.884346349745331,
        "std": 0.05590323279314704,
        "standard_error": 0.02509056846201781,
        "ci_low": 0.836943972835314,
        "ci_high": 0.9317487266553479,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.865722198293334,
        "std": 0.04449399385225059,
        "standard_error": 0.01982762310707747,
        "ci_low": 0.8300400443559016,
        "ci_high": 0.9082314766401132,
        "degenerate": false
      }
    },
    "execution_status": "ok",
    "fallback_strategy": null,
    "minority_class": false,
    "majority_class": true,
    "minority_precision": 0.8571428571428571,
    "minority_recall": 0.75,
    "minority_f1": 0.7999999999999999,
    "majority_precision": 0.9259259259259259,
    "majority_recall": 0.9615384615384616,
    "majority_f1": 0.9433962264150944,
    "false_positive_rate": 0.038461538461538464,
    "false_negative_rate": 0.25,
    "false_positive_count": 3,
    "false_negative_count": 6,
    "binary_confusion_matrix_majority_first": [
      [
        75,
        3
      ],
      [
        6,
        18
      ]
    ],
    "selection_score": 0.8532397267849896,
    "selection_primary_balanced_accuracy": 0.884346349745331,
    "selection_primary_f1_macro": 0.865722198293334,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": true,
    "selection_penalty": 0.0
  },
  {
    "model": "RandomForest",
    "accuracy": 0.9019607843137255,
    "balanced_accuracy": 0.8637820512820513,
    "f1_macro": 0.8637820512820513,
    "precision_macro": 0.8637820512820513,
    "recall_macro": 0.8637820512820513,
    "threshold_tuned": true,
    "threshold_used": 0.7,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": 0.852567448557245,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.899749373433584,
        "f1_macro": 0.8719750195160032,
        "minority_precision": 0.7391304347826086,
        "minority_recall": 0.8947368421052632,
        "false_positive_rate": 0.09523809523809523
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": true,
    "tuning_used": true,
    "tuning_best_score": 0.8905316467513069,
    "tuning_best_params": {
      "model__n_estimators": 500,
      "model__min_samples_split": 5,
      "model__min_samples_leaf": 2,
      "model__max_depth": null
    },
    "search_budget_n_iter": 8,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.897911714770798,
    "cv_std_balanced_accuracy": 0.05311765792251309,
    "cv_mean_f1_macro": 0.89725955134718,
    "cv_std_f1_macro": 0.04775552849588335,
    "cv_fold_scores_balanced_accuracy": [
      0.8838709677419355,
      0.9393039049235994,
      0.8280984719864176,
      0.9758064516129032,
      0.862478777589134
    ],
    "cv_fold_scores_f1_macro": [
      0.8972431077694235,
      0.9474594594594594,
      0.8280984719864176,
      0.9510179399314654,
      0.862478777589134
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.897911714770798,
      "std": 0.05311765792251309,
      "standard_error": 0.02380068955835282,
      "ci_low": 0.857283531409168,
      "ci_high": 0.9501188455008489,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.89725955134718,
      "std": 0.04775552849588335,
      "standard_error": 0.021291383238266688,
      "ci_low": 0.8588467306015692,
      "ci_high": 0.9388395813102546,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.897911714770798,
        "std": 0.05311765792251309,
        "standard_error": 0.02380068955835282,
        "ci_low": 0.857283531409168,
        "ci_high": 0.9501188455008489,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.89725955134718,
        "std": 0.04775552849588335,
        "standard_error": 0.021291383238266688,
        "ci_low": 0.8588467306015692,
        "ci_high": 0.9388395813102546,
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
    "selection_score": 0.8500036186103962,
    "selection_primary_balanced_accuracy": 0.897911714770798,
    "selection_primary_f1_macro": 0.89725955134718,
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
  "best_model": "SVC_RBF",
  "issues": [
    "Class imbalance is substantial.",
    "Model ranking may be unstable across folds."
  ],
  "suggestions": [
    "Dataset is small; interpret perfect or near-perfect scores carefully and prefer simpler, more stable approaches.",
    "Because the dataset is small, watch for unstable results from a single train/test split.",
    "High-cardinality features were detected, and compact OHE mitigation was applied.",
    "Large pre-mitigation OHE risk was detected, but compact OHE was applied to control category expansion.",
    "Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.",
    "The top two models are not clearly separated by paired statistical tests across CV folds.",
    "Bootstrap confidence interval for fold-wise balanced-accuracy difference is relatively wide, suggesting instability.",
    "The minority class is substantially harder than the majority class.",
    "Minority-class precision is higher than recall, suggesting more false negatives.",
    "False positives exceed false negatives in the binary confusion matrix."
  ],
  "recommended_actions": [
    "enable_imbalance_controls",
    "switch_to_precision_aware_selection",
    "focus_top_models",
    "increase_search_budget",
    "lower_decision_threshold"
  ],
  "replan_recommended": true,
  "statistical_tests": {
    "available": true,
    "best_model": "SVC_RBF",
    "runner_up_model": "RandomForest",
    "n_folds": 5,
    "paired_ttest": {
      "statistic": -0.6874848774947584,
      "pvalue": 0.5295656299030744
    },
    "wilcoxon": {
      "statistic": 6.0,
      "pvalue": 0.8125
    },
    "bootstrap_ci_mean_difference_balanced_accuracy": {
      "low": -0.053769100169779385,
      "high": 0.013412563667232646,
      "mean_difference": -0.013565365025466925
    }
  },
  "per_class_diagnosis": {
    "available": true,
    "minority_class": "False",
    "majority_class": "True",
    "minority_precision": 0.8571428571428571,
    "minority_recall": 0.75,
    "minority_f1": 0.8,
    "majority_precision": 0.9259259259259259,
    "majority_recall": 0.9615384615384616,
    "majority_f1": 0.9433962264150944,
    "false_positive_rate": 0.25,
    "false_negative_rate": 0.038461538461538464,
    "false_positive_count": 6,
    "false_negative_count": 3,
    "notes": [
      "False positives exceed false negatives in the binary confusion matrix."
    ]
  },
  "improvement_from_previous_iter": {
    "balanced_accuracy": -0.008013,
    "minority_precision": 0.065476,
    "selection_score": 0.003236
  },
  "significant_improvement": false,
  "diminishing_returns": false
}
~~~
