# Agentic Data Scientist Report

**Run ID:** `20260420_223553_cb72c797`  
**Started (UTC):** 2026-04-20T22:35:53Z  
**Dataset:** `data/loan_default_cases.csv`  
**Target:** `loan_default`  
**Fingerprint:** `fp_8941773b24f7`  

## Dataset Profile
- Rows: **1000**
- Columns: **14**
- Classification: **True**
- Imbalance ratio: **124.0**

**Feature Types**
- Numeric (8): age, monthly_income, loan_amount, credit_score, late_payments_12m, debt_to_income, years_employed, num_credit_cards
- Categorical (5): has_mortgage, employment_type, residence_type, loan_purpose, region

**Notes**
- Imbalance detected (ratio >= 3.0): prioritise macro metrics / balanced accuracy.
- Replan: adjusting strategy after reflection.

## Plan
- profile_dataset
- build_preprocessor
- select_models
- set_precision_guardrails
- consult_memory_hint
- consider_imbalance_strategy
- tune_hyperparameters
- train_models
- evaluate
- reflect
- write_report
- replan_enable_imbalance_controls
- replan_switch_selection_metric
- replan_attempt

## Results (Best Model)
**Model:** `DummyMostFrequent`

- Accuracy: **0.990**
- Balanced accuracy: **0.500**
- Macro F1: **0.497**
- Macro Precision: **0.495**
- Macro Recall: **0.500**
- Threshold tuned: **False**
- Threshold used: **0.5**
- SMOTE used: **False**
- Hyperparameter tuning used: **False**

- F1 Macro 95% Bootstrap CI: **[0.497, 0.498]** (SE=0.000)


## Reflection Summary
**Status:** `needs_attention`  
**Replan recommended:** `True`  
**Improvement from previous iteration:** `{'balanced_accuracy': 0.0, 'minority_precision': 0.0, 'selection_score': -0.05}`  
**Diminishing returns:** `True`  

**Issues**
- Best model only 0.000 better than baseline. Weak signal or pipeline issues.
- Macro F1 score is modest (<0.60).
- Class imbalance is substantial.
- Minority-class recall is weak.

**Suggestions**
- Check for target leakage, verify target quality, or improve feature engineering.
- Try different models, tune hyperparameters, or improve preprocessing.
- Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.
- The top model shows statistically supported superiority over the runner-up across CV folds.
- The minority class appears difficult; consider stronger imbalance handling or threshold adjustment.
- The minority class is substantially harder than the majority class.
- False negatives exceed false positives in the binary confusion matrix.
- Both hold-out and cross-validation balanced accuracy are low, suggesting possible underfitting.

## Classification Report
~~~text
              precision    recall  f1-score   support

           0       0.99      1.00      0.99       198
           1       0.00      0.00      0.00         2

    accuracy                           0.99       200
   macro avg       0.49      0.50      0.50       200
weighted avg       0.98      0.99      0.99       200

~~~

## All Candidate Metrics
~~~json
[
  {
    "model": "DummyMostFrequent",
    "accuracy": 0.99,
    "balanced_accuracy": 0.5,
    "f1_macro": 0.49748743718592964,
    "precision_macro": 0.495,
    "recall_macro": 0.5,
    "threshold_tuned": false,
    "threshold_used": 0.5,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": null,
      "best_threshold_metrics": {},
      "status": "disabled"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": false,
    "tuning_used": false,
    "tuning_best_score": null,
    "tuning_best_params": {},
    "search_budget_n_iter": 0,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.5,
    "cv_std_balanced_accuracy": 0.0,
    "cv_mean_f1_macro": 0.4981171506870921,
    "cv_std_f1_macro": 0.0006309023875712194,
    "cv_fold_scores_balanced_accuracy": [
      0.5,
      0.5,
      0.5,
      0.5,
      0.5
    ],
    "cv_fold_scores_f1_macro": [
      0.49843260188087773,
      0.49843260188087773,
      0.49843260188087773,
      0.49843260188087773,
      0.4968553459119497
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.5,
      "std": 0.0,
      "standard_error": 0.0,
      "ci_low": null,
      "ci_high": null,
      "degenerate": true
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.4981171506870921,
      "std": 0.0006309023875712194,
      "standard_error": 0.00027752835224281893,
      "ci_low": 0.4971707971057353,
      "ci_high": 0.4984326018808777,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.5,
        "std": 0.0,
        "standard_error": 0.0,
        "ci_low": null,
        "ci_high": null,
        "degenerate": true
      },
      "f1_macro": {
        "available": true,
        "mean": 0.4981171506870921,
        "std": 0.0006309023875712194,
        "standard_error": 0.00027752835224281893,
        "ci_low": 0.4971707971057353,
        "ci_high": 0.4984326018808777,
        "degenerate": false
      }
    },
    "execution_status": "ok",
    "fallback_strategy": null,
    "minority_class": 1,
    "majority_class": 0,
    "minority_precision": 0.0,
    "minority_recall": 0.0,
    "minority_f1": 0.0,
    "majority_precision": 0.99,
    "majority_recall": 1.0,
    "majority_f1": 0.9949748743718593,
    "false_positive_rate": 0.0,
    "false_negative_rate": 1.0,
    "false_positive_count": 0,
    "false_negative_count": 2,
    "binary_confusion_matrix_majority_first": [
      [
        198,
        0
      ],
      [
        2,
        0
      ]
    ],
    "selection_score": -0.12528242739693618,
    "selection_primary_balanced_accuracy": 0.5,
    "selection_primary_f1_macro": 0.4981171506870921,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": false,
    "selection_penalty": 0.4
  },
  {
    "model": "RandomForest",
    "accuracy": 0.99,
    "balanced_accuracy": 0.5,
    "f1_macro": 0.49748743718592964,
    "precision_macro": 0.495,
    "recall_macro": 0.5,
    "threshold_tuned": true,
    "threshold_used": 0.1,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": -1000.0,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.5,
        "f1_macro": 0.49843260188087773,
        "minority_precision": 0.0,
        "minority_recall": 0.0,
        "false_positive_rate": 0.0
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": false,
    "tuning_used": false,
    "tuning_best_score": null,
    "tuning_best_params": {},
    "search_budget_n_iter": 0,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.5,
    "cv_std_balanced_accuracy": 0.0,
    "cv_mean_f1_macro": 0.4981171506870921,
    "cv_std_f1_macro": 0.0006309023875712194,
    "cv_fold_scores_balanced_accuracy": [
      0.5,
      0.5,
      0.5,
      0.5,
      0.5
    ],
    "cv_fold_scores_f1_macro": [
      0.49843260188087773,
      0.49843260188087773,
      0.49843260188087773,
      0.49843260188087773,
      0.4968553459119497
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.5,
      "std": 0.0,
      "standard_error": 0.0,
      "ci_low": null,
      "ci_high": null,
      "degenerate": true
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.4981171506870921,
      "std": 0.0006309023875712194,
      "standard_error": 0.00027752835224281893,
      "ci_low": 0.4971707971057353,
      "ci_high": 0.4984326018808777,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.5,
        "std": 0.0,
        "standard_error": 0.0,
        "ci_low": null,
        "ci_high": null,
        "degenerate": true
      },
      "f1_macro": {
        "available": true,
        "mean": 0.4981171506870921,
        "std": 0.0006309023875712194,
        "standard_error": 0.00027752835224281893,
        "ci_low": 0.4971707971057353,
        "ci_high": 0.4984326018808777,
        "degenerate": false
      }
    },
    "execution_status": "degraded",
    "fallback_strategy": "no_smote_no_tuning",
    "minority_class": 1,
    "majority_class": 0,
    "minority_precision": 0.0,
    "minority_recall": 0.0,
    "minority_f1": 0.0,
    "majority_precision": 0.99,
    "majority_recall": 1.0,
    "majority_f1": 0.9949748743718593,
    "false_positive_rate": 0.0,
    "false_negative_rate": 1.0,
    "false_positive_count": 0,
    "false_negative_count": 2,
    "binary_confusion_matrix_majority_first": [
      [
        198,
        0
      ],
      [
        2,
        0
      ]
    ],
    "selection_score": -0.12528242739693618,
    "selection_primary_balanced_accuracy": 0.5,
    "selection_primary_f1_macro": 0.4981171506870921,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": false,
    "selection_penalty": 0.4,
    "attempt_errors": [
      {
        "attempt": "primary",
        "error_type": "ValueError",
        "error_message": "\nAll the 15 fits failed.\nIt is very likely that your model is misconfigured.\nYou can try to debug the error by setting error_score='raise'.\n\nBelow are more details about the failures:\n--------------------------------------------------------------------------------\n15 fits failed with the following error:\nTraceback (most recent call last):\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\model_selection\\_validation.py\", line 833, in _fit_and_score\n    estimator.fit(X_train, y_train, **fit_params)\n    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 514, in fit\n    Xt, yt = self._fit(X, y, routed_params, raw_params=params)\n             ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 436, in _fit\n    X, y, fitted_transformer = fit_resample_one_cached(\n                               ~~~~~~~~~~~~~~~~~~~~~~~^\n        cloned_transformer,\n        ^^^^^^^^^^^^^^^^^^^\n    ...<4 lines>...\n        params=routed_params[name],\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^\n    )\n    ^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\joblib\\memory.py\", line 326, in __call__\n    return self.func(*args, **kwargs)\n           ~~~~~~~~~^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 1332, in _fit_resample_one\n    X_res, y_res = sampler.fit_resample(X, y, **params.get(\"fit_resample\", {}))\n                   ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 204, in fit_resample\n    return super().fit_resample(X, y, **params)\n           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 107, in fit_resample\n    output = self._fit_resample(X, y, **params)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\over_sampling\\_smote\\base.py\", line 361, in _fit_resample\n    nns = self.nn_k_.kneighbors(X_class, return_distance=False)[:, 1:]\n          ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\neighbors\\_base.py\", line 847, in kneighbors\n    raise ValueError(\n    ...<3 lines>...\n    )\nValueError: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6, n_samples_fit = 4, n_samples = 4\n"
      }
    ]
  },
  {
    "model": "SVC_RBF",
    "accuracy": 0.99,
    "balanced_accuracy": 0.5,
    "f1_macro": 0.49748743718592964,
    "precision_macro": 0.495,
    "recall_macro": 0.5,
    "threshold_tuned": true,
    "threshold_used": 0.1,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": -1000.0,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.5,
        "f1_macro": 0.49843260188087773,
        "minority_precision": 0.0,
        "minority_recall": 0.0,
        "false_positive_rate": 0.0
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": false,
    "tuning_used": false,
    "tuning_best_score": null,
    "tuning_best_params": {},
    "search_budget_n_iter": 0,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.49936708860759493,
    "cv_std_balanced_accuracy": 0.0012658227848101333,
    "cv_mean_f1_macro": 0.49779970926495454,
    "cv_std_f1_macro": 0.0012657852318463726,
    "cv_fold_scores_balanced_accuracy": [
      0.5,
      0.5,
      0.5,
      0.5,
      0.49683544303797467
    ],
    "cv_fold_scores_f1_macro": [
      0.49843260188087773,
      0.49843260188087773,
      0.49843260188087773,
      0.49843260188087773,
      0.4952681388012618
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.49936708860759493,
      "std": 0.0012658227848101333,
      "standard_error": 0.000556824191222669,
      "ci_low": 0.49746835443037973,
      "ci_high": 0.5,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.49779970926495454,
      "std": 0.0012657852318463726,
      "standard_error": 0.0005568076720077054,
      "ci_low": 0.49590103141718495,
      "ci_high": 0.4984326018808777,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.49936708860759493,
        "std": 0.0012658227848101333,
        "standard_error": 0.000556824191222669,
        "ci_low": 0.49746835443037973,
        "ci_high": 0.5,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.49779970926495454,
        "std": 0.0012657852318463726,
        "standard_error": 0.0005568076720077054,
        "ci_low": 0.49590103141718495,
        "ci_high": 0.4984326018808777,
        "degenerate": false
      }
    },
    "execution_status": "degraded",
    "fallback_strategy": "no_smote_no_tuning",
    "minority_class": 1,
    "majority_class": 0,
    "minority_precision": 0.0,
    "minority_recall": 0.0,
    "minority_f1": 0.0,
    "majority_precision": 0.99,
    "majority_recall": 1.0,
    "majority_f1": 0.9949748743718593,
    "false_positive_rate": 0.0,
    "false_negative_rate": 1.0,
    "false_positive_count": 0,
    "false_negative_count": 2,
    "binary_confusion_matrix_majority_first": [
      [
        198,
        0
      ],
      [
        2,
        0
      ]
    ],
    "selection_score": -0.12558320816721885,
    "selection_primary_balanced_accuracy": 0.49936708860759493,
    "selection_primary_f1_macro": 0.49779970926495454,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": false,
    "selection_penalty": 0.4,
    "attempt_errors": [
      {
        "attempt": "primary",
        "error_type": "ValueError",
        "error_message": "\nAll the 15 fits failed.\nIt is very likely that your model is misconfigured.\nYou can try to debug the error by setting error_score='raise'.\n\nBelow are more details about the failures:\n--------------------------------------------------------------------------------\n15 fits failed with the following error:\nTraceback (most recent call last):\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\model_selection\\_validation.py\", line 833, in _fit_and_score\n    estimator.fit(X_train, y_train, **fit_params)\n    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 514, in fit\n    Xt, yt = self._fit(X, y, routed_params, raw_params=params)\n             ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 436, in _fit\n    X, y, fitted_transformer = fit_resample_one_cached(\n                               ~~~~~~~~~~~~~~~~~~~~~~~^\n        cloned_transformer,\n        ^^^^^^^^^^^^^^^^^^^\n    ...<4 lines>...\n        params=routed_params[name],\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^\n    )\n    ^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\joblib\\memory.py\", line 326, in __call__\n    return self.func(*args, **kwargs)\n           ~~~~~~~~~^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 1332, in _fit_resample_one\n    X_res, y_res = sampler.fit_resample(X, y, **params.get(\"fit_resample\", {}))\n                   ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 204, in fit_resample\n    return super().fit_resample(X, y, **params)\n           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 107, in fit_resample\n    output = self._fit_resample(X, y, **params)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\over_sampling\\_smote\\base.py\", line 361, in _fit_resample\n    nns = self.nn_k_.kneighbors(X_class, return_distance=False)[:, 1:]\n          ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\neighbors\\_base.py\", line 847, in kneighbors\n    raise ValueError(\n    ...<3 lines>...\n    )\nValueError: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6, n_samples_fit = 4, n_samples = 4\n"
      }
    ]
  },
  {
    "model": "GradientBoosting",
    "accuracy": 0.98,
    "balanced_accuracy": 0.494949494949495,
    "f1_macro": 0.494949494949495,
    "precision_macro": 0.494949494949495,
    "recall_macro": 0.494949494949495,
    "threshold_tuned": true,
    "threshold_used": 0.1,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": -1000.0,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.4968553459119497,
        "f1_macro": 0.4968553459119497,
        "minority_precision": 0.0,
        "minority_recall": 0.0,
        "false_positive_rate": 0.006289308176100629
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": false,
    "tuning_used": false,
    "tuning_best_score": null,
    "tuning_best_params": {},
    "search_budget_n_iter": 0,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.49811320754716987,
    "cv_std_balanced_accuracy": 0.002515723270440251,
    "cv_mean_f1_macro": 0.4971688068773833,
    "cv_std_f1_macro": 0.001183504145409177,
    "cv_fold_scores_balanced_accuracy": [
      0.4968553459119497,
      0.5,
      0.5,
      0.4937106918238994,
      0.5
    ],
    "cv_fold_scores_f1_macro": [
      0.4968553459119497,
      0.49843260188087773,
      0.49843260188087773,
      0.4952681388012618,
      0.4968553459119497
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.49811320754716987,
      "std": 0.002515723270440251,
      "standard_error": 0.0011243823257702007,
      "ci_low": 0.49559748427672956,
      "ci_high": 0.5,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.4971688068773833,
      "std": 0.001183504145409177,
      "standard_error": 0.000534014485726775,
      "ci_low": 0.49590302164553696,
      "ci_high": 0.4981171506870921,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.49811320754716987,
        "std": 0.002515723270440251,
        "standard_error": 0.0011243823257702007,
        "ci_low": 0.49559748427672956,
        "ci_high": 0.5,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.4971688068773833,
        "std": 0.001183504145409177,
        "standard_error": 0.000534014485726775,
        "ci_low": 0.49590302164553696,
        "ci_high": 0.4981171506870921,
        "degenerate": false
      }
    },
    "execution_status": "degraded",
    "fallback_strategy": "no_smote_no_tuning",
    "minority_class": 1,
    "majority_class": 0,
    "minority_precision": 0.0,
    "minority_recall": 0.0,
    "minority_f1": 0.0,
    "majority_precision": 0.98989898989899,
    "majority_recall": 0.98989898989899,
    "majority_f1": 0.98989898989899,
    "false_positive_rate": 0.010101010101010102,
    "false_negative_rate": 1.0,
    "false_positive_count": 2,
    "false_negative_count": 2,
    "binary_confusion_matrix_majority_first": [
      [
        196,
        2
      ],
      [
        2,
        0
      ]
    ],
    "selection_score": -0.12617939594952454,
    "selection_primary_balanced_accuracy": 0.49811320754716987,
    "selection_primary_f1_macro": 0.4971688068773833,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": false,
    "selection_penalty": 0.4,
    "attempt_errors": [
      {
        "attempt": "primary",
        "error_type": "ValueError",
        "error_message": "\nAll the 15 fits failed.\nIt is very likely that your model is misconfigured.\nYou can try to debug the error by setting error_score='raise'.\n\nBelow are more details about the failures:\n--------------------------------------------------------------------------------\n15 fits failed with the following error:\nTraceback (most recent call last):\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\model_selection\\_validation.py\", line 833, in _fit_and_score\n    estimator.fit(X_train, y_train, **fit_params)\n    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 514, in fit\n    Xt, yt = self._fit(X, y, routed_params, raw_params=params)\n             ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 436, in _fit\n    X, y, fitted_transformer = fit_resample_one_cached(\n                               ~~~~~~~~~~~~~~~~~~~~~~~^\n        cloned_transformer,\n        ^^^^^^^^^^^^^^^^^^^\n    ...<4 lines>...\n        params=routed_params[name],\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^\n    )\n    ^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\joblib\\memory.py\", line 326, in __call__\n    return self.func(*args, **kwargs)\n           ~~~~~~~~~^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 1332, in _fit_resample_one\n    X_res, y_res = sampler.fit_resample(X, y, **params.get(\"fit_resample\", {}))\n                   ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 204, in fit_resample\n    return super().fit_resample(X, y, **params)\n           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 107, in fit_resample\n    output = self._fit_resample(X, y, **params)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\over_sampling\\_smote\\base.py\", line 361, in _fit_resample\n    nns = self.nn_k_.kneighbors(X_class, return_distance=False)[:, 1:]\n          ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\neighbors\\_base.py\", line 847, in kneighbors\n    raise ValueError(\n    ...<3 lines>...\n    )\nValueError: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6, n_samples_fit = 4, n_samples = 4\n"
      }
    ]
  },
  {
    "model": "LogisticRegression",
    "accuracy": 0.835,
    "balanced_accuracy": 0.4217171717171717,
    "f1_macro": 0.4550408719346049,
    "precision_macro": 0.4940828402366864,
    "recall_macro": 0.4217171717171717,
    "threshold_tuned": true,
    "threshold_used": 0.1,
    "threshold_tuning_summary": {
      "objective": "minority_recall_priority",
      "grid_mode": "recall_focused",
      "minority_precision_floor": 0.35,
      "best_score": -1000.0,
      "best_threshold_metrics": {
        "balanced_accuracy": 0.4371069182389937,
        "f1_macro": 0.46488294314381273,
        "minority_precision": 0.0,
        "minority_recall": 0.0,
        "false_positive_rate": 0.12578616352201258
      },
      "status": "ok"
    },
    "threshold_objective": "minority_recall_priority",
    "threshold_grid_mode": "recall_focused",
    "threshold_minority_precision_floor": 0.35,
    "smote_used": false,
    "tuning_used": false,
    "tuning_best_score": null,
    "tuning_best_params": {},
    "search_budget_n_iter": 0,
    "use_cv": true,
    "cv_folds_used": 5,
    "cv_mean_balanced_accuracy": 0.47356500278640234,
    "cv_std_balanced_accuracy": 0.01116113990709009,
    "cv_mean_f1_macro": 0.4844740896390684,
    "cv_std_f1_macro": 0.005689317185105238,
    "cv_fold_scores_balanced_accuracy": [
      0.4528301886792453,
      0.4779874213836478,
      0.4811320754716981,
      0.4716981132075472,
      0.48417721518987344
    ],
    "cv_fold_scores_f1_macro": [
      0.47368421052631576,
      0.48717948717948717,
      0.48881789137380194,
      0.4838709677419355,
      0.48881789137380194
    ],
    "bootstrap_balanced_accuracy": {
      "available": true,
      "mean": 0.47356500278640234,
      "std": 0.01116113990709009,
      "standard_error": 0.004955124507215957,
      "ci_low": 0.46016295240495714,
      "ci_high": 0.4804633389061381,
      "degenerate": false
    },
    "bootstrap_f1_macro": {
      "available": true,
      "mean": 0.4844740896390684,
      "std": 0.005689317185105238,
      "standard_error": 0.0025357725221333647,
      "ci_low": 0.47671094669581293,
      "ci_high": 0.4878285066474287,
      "degenerate": false
    },
    "uncertainty_summary": {
      "balanced_accuracy": {
        "available": true,
        "mean": 0.47356500278640234,
        "std": 0.01116113990709009,
        "standard_error": 0.004955124507215957,
        "ci_low": 0.46016295240495714,
        "ci_high": 0.4804633389061381,
        "degenerate": false
      },
      "f1_macro": {
        "available": true,
        "mean": 0.4844740896390684,
        "std": 0.005689317185105238,
        "standard_error": 0.0025357725221333647,
        "ci_low": 0.47671094669581293,
        "ci_high": 0.4878285066474287,
        "degenerate": false
      }
    },
    "execution_status": "degraded",
    "fallback_strategy": "no_smote_no_tuning",
    "minority_class": 1,
    "majority_class": 0,
    "minority_precision": 0.0,
    "minority_recall": 0.0,
    "minority_f1": 0.0,
    "majority_precision": 0.9881656804733728,
    "majority_recall": 0.8434343434343434,
    "majority_f1": 0.9100817438692099,
    "false_positive_rate": 0.15656565656565657,
    "false_negative_rate": 1.0,
    "false_positive_count": 31,
    "false_negative_count": 2,
    "binary_confusion_matrix_majority_first": [
      [
        167,
        31
      ],
      [
        2,
        0
      ]
    ],
    "selection_score": -0.1379028854395788,
    "selection_primary_balanced_accuracy": 0.47356500278640234,
    "selection_primary_f1_macro": 0.4844740896390684,
    "selection_policy": "composite",
    "selection_minority_precision_floor": 0.4,
    "meets_minority_precision_floor": false,
    "selection_penalty": 0.4,
    "attempt_errors": [
      {
        "attempt": "primary",
        "error_type": "ValueError",
        "error_message": "\nAll the 15 fits failed.\nIt is very likely that your model is misconfigured.\nYou can try to debug the error by setting error_score='raise'.\n\nBelow are more details about the failures:\n--------------------------------------------------------------------------------\n15 fits failed with the following error:\nTraceback (most recent call last):\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\model_selection\\_validation.py\", line 833, in _fit_and_score\n    estimator.fit(X_train, y_train, **fit_params)\n    ~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 514, in fit\n    Xt, yt = self._fit(X, y, routed_params, raw_params=params)\n             ~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 436, in _fit\n    X, y, fitted_transformer = fit_resample_one_cached(\n                               ~~~~~~~~~~~~~~~~~~~~~~~^\n        cloned_transformer,\n        ^^^^^^^^^^^^^^^^^^^\n    ...<4 lines>...\n        params=routed_params[name],\n        ^^^^^^^^^^^^^^^^^^^^^^^^^^^\n    )\n    ^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\joblib\\memory.py\", line 326, in __call__\n    return self.func(*args, **kwargs)\n           ~~~~~~~~~^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\pipeline.py\", line 1332, in _fit_resample_one\n    X_res, y_res = sampler.fit_resample(X, y, **params.get(\"fit_resample\", {}))\n                   ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 204, in fit_resample\n    return super().fit_resample(X, y, **params)\n           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\base.py\", line 1336, in wrapper\n    return fit_method(estimator, *args, **kwargs)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\base.py\", line 107, in fit_resample\n    output = self._fit_resample(X, y, **params)\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\imblearn\\over_sampling\\_smote\\base.py\", line 361, in _fit_resample\n    nns = self.nn_k_.kneighbors(X_class, return_distance=False)[:, 1:]\n          ~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"C:\\Users\\h_gen\\AppData\\Local\\Programs\\Python\\Python313\\Lib\\site-packages\\sklearn\\neighbors\\_base.py\", line 847, in kneighbors\n    raise ValueError(\n    ...<3 lines>...\n    )\nValueError: Expected n_neighbors <= n_samples_fit, but n_neighbors = 6, n_samples_fit = 4, n_samples = 4\n"
      }
    ]
  }
]
~~~

## Reflection Payload
~~~json
{
  "status": "needs_attention",
  "best_model": "DummyMostFrequent",
  "issues": [
    "Best model only 0.000 better than baseline. Weak signal or pipeline issues.",
    "Macro F1 score is modest (<0.60).",
    "Class imbalance is substantial.",
    "Minority-class recall is weak."
  ],
  "suggestions": [
    "Check for target leakage, verify target quality, or improve feature engineering.",
    "Try different models, tune hyperparameters, or improve preprocessing.",
    "Consider class_weight, threshold tuning, SMOTE, or stronger minority-class evaluation.",
    "The top model shows statistically supported superiority over the runner-up across CV folds.",
    "The minority class appears difficult; consider stronger imbalance handling or threshold adjustment.",
    "The minority class is substantially harder than the majority class.",
    "False negatives exceed false positives in the binary confusion matrix.",
    "Both hold-out and cross-validation balanced accuracy are low, suggesting possible underfitting."
  ],
  "recommended_actions": [
    "enable_imbalance_controls",
    "switch_to_precision_aware_selection"
  ],
  "replan_recommended": true,
  "statistical_tests": {
    "available": true,
    "best_model": "DummyMostFrequent",
    "runner_up_model": "RandomForest",
    "n_folds": 5,
    "paired_ttest": {
      "statistic": null,
      "pvalue": null
    },
    "wilcoxon": {
      "statistic": 0.0,
      "pvalue": 1.0
    },
    "bootstrap_ci_mean_difference_balanced_accuracy": {
      "low": null,
      "high": null,
      "mean_difference": 0.0
    }
  },
  "per_class_diagnosis": {
    "available": true,
    "minority_class": "1",
    "majority_class": "0",
    "minority_precision": 0.0,
    "minority_recall": 0.0,
    "minority_f1": 0.0,
    "majority_precision": 0.99,
    "majority_recall": 1.0,
    "majority_f1": 0.9949748743718593,
    "false_positive_rate": 0.0,
    "false_negative_rate": 1.0,
    "false_positive_count": 0,
    "false_negative_count": 2,
    "notes": [
      "False negatives exceed false positives in the binary confusion matrix."
    ]
  },
  "improvement_from_previous_iter": {
    "balanced_accuracy": 0.0,
    "minority_precision": 0.0,
    "selection_score": -0.05
  },
  "significant_improvement": false,
  "diminishing_returns": true
}
~~~
