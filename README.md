# CE888 Offline Agentic Data Scientist

**Module:** CE888
**Programme:** MSc Data Science and Decision Making
**Academic Year:** 2025/2026
**Student:** Huseyin GENCASLAN
**Student Number:** PG2514995

---

## Overview

This repository contains my final CE888 project: an **Offline Agentic Data Scientist** for tabular classification.

The system is designed to go beyond a fixed “train–evaluate–report” pipeline. Instead, it follows an **agentic loop**:

1. **Profile** the dataset
2. **Plan** an execution strategy based on dataset signals and memory hints
3. **Train and evaluate** candidate models
4. **Reflect** on the results using diagnostics and statistical evidence
5. **Re-plan** if the evidence suggests that the current strategy is insufficient
6. **Remember** the run for future similar datasets

The project is fully **offline** and does **not** rely on LLM APIs. It uses rule-based reasoning, heuristics, classical machine learning, structured artefacts, and similarity-based memory.

---

## Main Contributions

Compared with the original student template, this project now includes:

* **Structured planning** rather than a fixed step list
* **Dataset-aware planning** based on missingness, imbalance, small data, high-cardinality categoricals, constant columns, and estimated one-hot size
* **Similarity-based memory retrieval** in addition to exact fingerprint lookup
* **Stable dataset fingerprinting** for reproducible memory reuse
* **Compact one-hot encoding** for high-cardinality categorical data
* **Threshold tuning** for binary classification using inner validation logic
* **Multiple threshold objectives**, including balanced-accuracy, precision-guarded, and minority-recall-priority strategies
* **Optional SMOTE support** for imbalance handling
* **Cross-validation-based model comparison**
* **Bootstrap uncertainty summaries** for key metrics
* **Statistical reflection** and model-ranking stability checks
* **Per-class reflective diagnostics** using the classification report and confusion matrix
* **Re-planning logic** with execution-setting updates
* **Composite model-selection logic** for imbalance-sensitive model choice
* **Reflection-driven candidate narrowing** during re-plan iterations
* **Graceful degradation / fallback modelling**
* **Step-level execution tracing**
* **Best-model persistence** with `best_model.joblib`
* **Comprehensive testing** with coverage above the required threshold

---

## Repository Structure

```text
ce888-agentic-data-scientist/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── SETUP_GUIDE.md
│
├── agentic_data_scientist.py      # Main orchestrator / executor
├── run_agent.py                   # CLI entry point
│
├── agents/
│   ├── __init__.py
│   ├── planner.py                 # Conditional planner
│   ├── reflector.py               # Reflection and re-planning logic
│   └── memory.py                  # JSON memory with similarity retrieval
│
├── tools/
│   ├── __init__.py
│   ├── data_profiler.py           # Dataset profiling and fingerprinting
│   ├── modelling.py               # Preprocessing, models, CV, tuning, fallback
│   └── evaluation.py              # Metrics, plots, markdown outputs
│
├── tests/
│   ├── sanity_check.py
│   ├── test_data_profiler.py
│   ├── test_evaluation.py
│   ├── test_graceful_degrade.py
│   ├── test_high_cardinality_strategy.py
│   ├── test_memory_extra.py
│   ├── test_memory_similarity.py
│   ├── test_modelling_cv_off.py
│   ├── test_modelling_extra.py
│   ├── test_orchestrator.py
│   ├── test_planner.py
│   ├── test_reflector.py
│   ├── test_reflector_extra.py
│   └── test_smoke_run.py
│
├── data/
│   ├── README.md
│   ├── demo.csv
│   ├── example_dataset.csv
│   ├── breast_cancer.csv
│   ├── global_corporate_ghg_emissions_2022_2023.csv
│   ├── global_corporate_ghg_emissions_cleaned.csv
│   └── imbalanced_synthetic.csv
│
├── outputs/
│   └── <run_id>/                  # Generated artefacts for each run
│
└── report/
    └── REPORT.md                  # Final technical report
```

---

## How the System Works

### 1. Dataset Profiling

The profiler extracts signals such as:

* row and column count
* numeric vs categorical feature counts
* number of classes
* per-column and overall missingness
* class imbalance ratio
* high-cardinality categorical columns
* constant columns
* estimated one-hot expansion size
* human-readable notes

It also creates a **stable dataset fingerprint** for reliable memory lookup.

### 2. Planning

The planner uses the dataset profile and memory context to generate a structured plan.

Examples of planner-driven step logic include:

* `check_small_dataset_strategy`
* `handle_missing_data`
* `watch_high_cardinality_categoricals`
* `watch_large_ohe_expansion`
* `review_constant_columns`
* `consider_imbalance_strategy`

The planner also returns **settings** such as:

* `threshold_tuning`
* `use_smote`
* `use_tuning`
* `cv_folds`
* `search_budget_n_iter`
* `encoding_mode`
* `selection_policy`
* `threshold_objective`
* `threshold_grid_mode`
* `focus_top_models_only`

### 3. Modelling

The modelling layer:

* builds preprocessing pipelines
* selects candidate models
* supports compact OHE for risky categorical structure
* supports threshold tuning for binary tasks
* supports optional SMOTE
* supports lightweight hyperparameter tuning
* compares models using cross-validation when enabled
* can switch to composite model-selection logic when imbalance-sensitive behaviour is required
* degrades gracefully if the primary configuration fails

### 4. Reflection and Re-Planning

The reflector analyses:

* best-model performance
* gap to baseline
* fold-level instability
* bootstrap uncertainty
* class-level weaknesses
* false positive vs false negative patterns
* encoding and imbalance risks

When needed, it recommends re-planning and updates execution settings. Typical reflective changes include:

* focusing only on top candidate models
* switching threshold objective
* enabling stronger imbalance controls
* increasing search budget
* using precision-guarded or recall-priority thresholding

### 5. Memory

The memory system stores:

* dataset fingerprint
* meta-feature vector
* target information
* dataset shape
* best model and metrics
* encoding strategy
* plan and effective execution settings
* notes and timestamps

It supports:

* exact fingerprint retrieval
* similarity-based retrieval for top-k similar prior datasets

---

## Installation

### 1. Create and activate a virtual environment

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Current dependencies:

* pandas
* numpy
* scikit-learn
* matplotlib
* pytest
* pytest-cov
* scipy
* imbalanced-learn
* joblib

---

## Running the Agent

### Basic example

```bash
python run_agent.py --data data/example_dataset.csv --target auto
```

### Real dataset example

```bash
python run_agent.py --data data/global_corporate_ghg_emissions_cleaned.csv --target third_party_verified
```

### Optional arguments

```bash
python run_agent.py \
    --data data/example_dataset.csv \
    --target auto \
    --output_root outputs \
    --seed 42 \
    --test_size 0.2 \
    --max_replans 1
```

Arguments:

* `--data`: path to a CSV dataset
* `--target`: target column name or `auto`
* `--output_root`: root folder for outputs
* `--seed`: random seed
* `--test_size`: test fraction
* `--max_replans`: maximum re-planning attempts
* `--quiet`: reduce terminal logging

---

## Expected Output Artefacts

Each run generates a timestamped folder under `outputs/`.

Typical artefacts include:

* `eda_summary.json` — dataset profile and notes
* `plan.json` — structured plan and effective execution settings
* `metrics.json` — model metrics, CV summaries, uncertainty outputs
* `reflection.json` — reflective diagnosis and suggestions
* `execution_trace.json` — step-level execution history
* `replan_history.json` — history of iterative planning snapshots
* `confusion_matrix.png` — confusion matrix figure
* `best_model.joblib` — serialized best pipeline
* `best_model_summary.txt` — readable model summary
* `report.md` — run-specific markdown summary
* `run.log` — timestamped execution log

---

## Datasets Used

The final project was evaluated on multiple tabular classification settings with different characteristics:

1. **Breast Cancer dataset**
   A clean, mostly numeric benchmark used to test the system under low preprocessing complexity and relatively stable class structure.

2. **Example dataset**
   A small benchmark-style dataset used mainly for smoke checks, quick validation, and lightweight pipeline verification.

3. **Global Corporate GHG Emissions (cleaned)**
   A mixed-type real-world-style dataset with missingness, imbalance, and categorical encoding challenges. This dataset is useful for demonstrating compact OHE and adaptive planning.

4. **Global Corporate GHG Emissions (2022–2023 raw)**
   A more demanding version with stronger one-hot expansion risk, multiple high-cardinality columns, and additional preprocessing challenges.

5. **Imbalanced Synthetic dataset**
   A controlled benchmark used to isolate imbalance-handling behaviour such as SMOTE, threshold tuning, and precision/recall trade-off adaptation.

See `data/README.md` for full dataset documentation.

---

## Representative Final Results

The final system produced different best models depending on the dataset, which supports the claim that the workflow is adaptive rather than fixed.

### Breast Cancer

* Best model: `LogisticRegression`
* Accuracy: `0.974`
* Balanced Accuracy: `0.969`
* Macro F1: `0.972`

### Global Corporate GHG Emissions (cleaned)

* Best model: `SVC_RBF`
* Accuracy: `0.912`
* Balanced Accuracy: `0.856`
* Macro F1: `0.872`
* Compact OHE applied: `Yes`

### Global Corporate GHG Emissions (2022–2023 raw)

* Best model: `RandomForest`
* Accuracy: `0.922`
* Balanced Accuracy: `0.862`
* Macro F1: `0.884`
* Compact OHE applied: `Yes`

### Imbalanced Synthetic

* Best model: `SVC_RBF`
* Accuracy: `0.976`
* Balanced Accuracy: `0.799`
* Macro F1: `0.860`
* Minority precision remained very strong, while minority recall stayed more difficult, which is exactly why threshold-aware and imbalance-aware behaviour matters.

These runs show that the system does not rely on one universal model. Instead, it adapts candidate ranking, threshold behaviour, and re-planning strategy according to dataset conditions.

---

## Testing

Run the basic sanity check:

```bash
python tests/sanity_check.py
```

Run the full test suite:

```bash
python -m pytest tests/ -v
```

Run with coverage:

```bash
python -m pytest --cov=. --cov-report=term-missing
```

The project includes dedicated tests for:

* profiling
* planning
* reflection
* advanced reflection logic
* modelling
* CV-disabled modelling
* memory retrieval
* high-cardinality handling
* graceful degradation
* smoke-run behaviour
* evaluation outputs
* orchestrator behaviour

### Final test status

Latest final test run:

* **46 tests passed**
* **0 tests failed**
* **total coverage: 84%**

This exceeds the required minimum threshold of 60%.

---

## Advanced Features Implemented

This project implements more than the minimum number of advanced features. Major ones include:

1. **Structured conditional planning**
2. **Similarity-based memory retrieval**
3. **Stable fingerprint-based memory reuse**
4. **Compact OHE for high-cardinality categoricals**
5. **Threshold tuning for binary classification**
6. **Multiple threshold objectives**
7. **Optional SMOTE handling**
8. **Cross-validation-based model comparison**
9. **Bootstrap uncertainty summaries**
10. **Per-class reflective diagnostics**
11. **Reflection-driven re-planning with updated execution settings**
12. **Composite model-selection logic**
13. **Reflection-driven candidate narrowing**
14. **Graceful degradation and fallback modelling**
15. **Execution trace logging**
16. **Best-model persistence**

---

## Engineering Quality

The final project satisfies the CE888 submission expectations in both modelling and software-engineering terms:

* all code runs without errors
* automated tests pass completely
* coverage is above the required threshold
* the repository is modular and organised
* multiple datasets are documented and used
* all core components were extended significantly
* multiple advanced features were implemented
* outputs are reproducible and inspectable through persisted artefacts

---

## Technical Report

The final technical report is located at:

```text
report/REPORT.md
```

The report covers:

* system motivation
* architecture
* dataset understanding
* planning logic
* modelling and evaluation
* reflection and re-planning
* memory and learning
* engineering quality and testing
* ethics and limitations
* conclusion and future work

---

## Final Note

This project should be seen not just as a classification script, but as an **offline, inspectable, and adaptive tabular machine-learning workflow**.

Its main strength is that it does not execute exactly the same pipeline for every dataset. Instead, it changes preprocessing, threshold strategy, candidate focus, and re-planning behaviour according to dataset signals and prior memory, while keeping all important decisions visible through structured artefacts.
