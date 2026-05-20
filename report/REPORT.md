# CE888 Offline Agentic Data Scientist

**Prepared for:** MSc Data Science and Decision Making  
**Module:** CE888  
**Topic:** Offline Agentic Data Scientist for Classification  
**Student Name:** Huseyin GENCASLAN  
**Student Number:** PG 2514995  

---

# Table of Contents

* [CE888 Offline Agentic Data Scientist](#ce888-offline-agentic-data-scientist)

  * [1. Introduction (goal, why agentic)](#1-introduction-goal-why-agentic)
  * [2. System architecture (agents/tools/data flow)](#2-system-architecture-agentstoolsdata-flow)
  * [3. Dataset understanding (signals, why they matter)](#3-dataset-understanding-signals-why-they-matter)
  * [4. Planning logic (conditional decisions)](#4-planning-logic-conditional-decisions)
  * [5. Tool use: modelling and evaluation (metrics, baselines)](#5-tool-use-modelling-and-evaluation-metrics-baselines)
  * [6. Reflection and re-planning (what triggers changes; what changes)](#6-reflection-and-re-planning-what-triggers-changes-what-changes)
  * [7. Memory & learning (what is stored; how it is used)](#7-memory--learning-what-is-stored-how-it-is-used)
  * [8. Ethics & limitations](#8-ethics--limitations)
  * [9. Conclusion & future work](#9-conclusion--future-work)

---

## 1. Introduction (goal, why agentic)

The main aim of this project is to develop an **offline agentic data scientist system** for tabular classification problems within the scope of CE888. In this context, *offline* means that the system operates without internet access, external APIs, or large language model calls during execution. The term *agentic* means that the system goes beyond a fixed training script: it inspects the dataset, generates a structured plan, executes that plan, evaluates results, reflects on weaknesses, and changes its behaviour when the evidence suggests that another strategy is more suitable.

This project therefore differs from a conventional train–test classification pipeline. A traditional script usually applies the same preprocessing, candidate models, and evaluation flow to every dataset. However, real tabular datasets differ substantially. Some are almost fully numeric and clean, while others contain strong class imbalance, missing values, high-cardinality categoricals, constant columns, or large one-hot expansion risk. Applying one identical workflow to every dataset is methodologically weak and ignores the actual structure of the data. The value of the agentic approach is that **dataset properties become decision signals**.

A second major objective of the project is to produce not only strong model performance, but also a **reproducible, testable, and inspectable software artefact**. Within CE888, it is not sufficient to report a final score only. It is also important to show how decisions are made, how those decisions are recorded, how runs can be reproduced, and whether the system is stable enough to be extended and evaluated systematically. For this reason, the final project persists structured artefacts such as `plan.json`, `metrics.json`, `reflection.json`, `execution_trace.json`, `replan_history.json`, `best_model.joblib`, and `report.md`.

The final version of the system extends the CE888 skeleton in several important directions. The planner was made conditional rather than mostly static. The reflector was expanded so that it can diagnose instability, minority-class behaviour, and the need for strategy changes. The memory system was improved to support exact dataset retrieval and similarity-based retrieval. The modelling layer was extended with safer threshold tuning, better support for imbalanced datasets, composite model selection under certain conditions, and graceful degrade mechanisms. The evaluation layer was improved with uncertainty summaries, confusion matrices, and run-level reporting. In addition, the codebase was strengthened through automated testing.

The most important contribution of the project is therefore not just that it trains classifiers, but that it converts the CE888 starting codebase into a **decision-aware, offline, inspectable tabular classification system**. The final system profiles data, plans actions, adapts execution, records reasoning artefacts, and learns from previous runs.

---

## 2. System architecture (agents/tools/data flow)

The final system uses a modular and layered architecture. Instead of placing all functionality inside one notebook or one monolithic script, responsibilities are divided across orchestration, agent modules, utility tools, tests, and persisted outputs. This makes the system easier to understand, easier to test, and easier to assess academically.

### 2.1. Layered structure

| Layer | Main files | Core responsibility |
|---|---|---|
| Orchestration | `agentic_data_scientist.py`, `run_agent.py` | Controls the full workflow from data loading to artefact persistence |
| Agents | `agents/planner.py`, `agents/reflector.py`, `agents/memory.py` | Encapsulate planning, reflection, and memory logic |
| Tools | `tools/data_profiler.py`, `tools/modelling.py`, `tools/evaluation.py` | Perform profiling, preprocessing, modelling, selection, and evaluation |
| Tests | `tests/*.py` | Verify unit logic, smoke behaviour, compatibility, and graceful degradation |
| Data | `data/*.csv`, `data/README.md` | Store benchmark and experimental datasets |
| Outputs | `outputs/...` | Persist structured evidence from runs |

This separation of concerns is important because it turns the project into an auditable workflow rather than a single-use modelling script.

### 2.2. Data flow

The general execution flow is as follows:

1. A CSV dataset is loaded.
2. The target is either provided explicitly or inferred automatically.
3. The profiler extracts structural signals such as shape, type distribution, missingness, imbalance, constant columns, high-cardinality columns, and estimated one-hot risk.
4. A stable dataset fingerprint is generated.
5. Memory is queried for an exact match and, where relevant, structurally similar previous datasets.
6. The planner uses the profile and memory context to produce a structured plan and execution settings.
7. These settings are passed into the modelling layer.
8. Preprocessing, candidate generation, tuning, threshold adaptation, training, and evaluation are executed.
9. The reflector diagnoses the outcome and may recommend re-planning.
10. Artefacts are saved and memory is updated.

The important architectural point is that **planning decisions actually control execution settings** rather than being merely descriptive.

### 2.3. Representative artefacts produced per run

Each run stores a folder inside `outputs/` containing file-based evidence. Typical artefacts include:

| Artefact | Purpose |
|---|---|
| `eda_summary.json` | Structured dataset profile |
| `plan.json` | Planned steps, settings, and effective execution decisions |
| `metrics.json` | Best model metrics, candidate metrics, confusion matrix, and report dictionary |
| `reflection.json` | Reflection diagnoses, issues, and recommended actions |
| `execution_trace.json` | Step-level status, timings, and retries |
| `replan_history.json` | Iteration-level planning and re-planning history |
| `confusion_matrix.png` | Saved confusion matrix image |
| `best_model.joblib` | Persisted trained best model |
| `best_model_summary.txt` | Human-readable model summary |
| `report.md` | Run-level auto-generated markdown summary |
| `run.log` | Timestamped execution log |

This artefact design is important because it makes the system **inspectable after execution**.

### 2.4. Final engineering status

By the end of development, the project satisfied a strong engineering standard:

- all automated tests passed,
- the total test coverage exceeded the required threshold,
- the repository structure was modular and organised,
- all core components were extended significantly,
- multiple advanced features were implemented.

In the final test run, **46 tests passed** and total coverage reached **84%**, which is comfortably above the required minimum.

### 2.5. Architectural assessment

The architecture is one of the strongest parts of the project. The planner decides, the modelling layer executes, the reflector interprets, and the memory layer retains useful historical context. This creates a workflow that is substantially stronger than a fixed CE888 baseline script. The final system is modular, evidence-preserving, and suitable for academic evaluation.

---

## 3. Dataset understanding (signals, why they matter)

Dataset understanding is not treated as a purely descriptive preliminary stage. In the final system, dataset understanding directly drives planning, preprocessing, model selection, reflection, and memory retrieval. This is one of the foundations of the system’s agentic behaviour.

### 3.1. Core signals extracted from the dataset

| Signal | Description | Why it matters |
|---|---|---|
| `shape.rows`, `shape.cols` | Number of rows and columns | Influences tuning budget, CV strategy, and small-dataset caution |
| `n_numeric`, `n_categorical` | Numeric/categorical structure | Determines preprocessing design |
| `total_missing_pct` | Overall missingness | Indicates how central imputation will be |
| `class_counts` | Samples per class | Reveals target distribution |
| `imbalance_ratio` | Majority/minority class ratio | Influences SMOTE, threshold tuning, and minority-class analysis |
| `high_cardinality_categoricals` | Categorical columns with many unique levels | Signals OHE expansion risk |
| `constant_columns` | Constant or near-constant features | Highlights low-information features |
| `estimated_ohe_dim` | Estimated one-hot dimensionality | Helps decide whether compact encoding is needed |
| `dataset_fingerprint` | Stable dataset identity | Enables exact memory retrieval |
| `meta_feature_vector` | Structural representation of the dataset | Enables similarity-based memory retrieval |

These signals are not only reported. They actively shape later behaviour.

### 3.2. Datasets used in the final experiments

The final experiments covered multiple datasets with different structural properties:

| Dataset | Main characteristics | Why it matters |
|---|---|---|
| `breast_cancer.csv` | Mostly numeric, clean, low missingness, small-to-medium size | Good benchmark for clean tabular classification |
| `example_dataset.csv` | Produced the same pattern and results as `breast_cancer.csv` | Useful for smoke validation, but redundant as a separate headline experiment |
| `global_corporate_ghg_emissions_cleaned.csv` | Mixed types, some missingness, moderate imbalance, one high-cardinality risk | Good real-world-style mixed-feature dataset |
| `global_corporate_ghg_emissions_2022_2023.csv` | More complex raw GHG structure, multiple high-cardinality columns, stronger OHE risk, constant-column warning | Strong showcase for adaptive preprocessing |
| `imbalanced_synthetic.csv` | Large, strongly imbalanced, mostly numeric | Strong showcase for imbalance-aware planning and threshold adaptation |

A key observation from the final runs is that the system did not produce one universal winner across all datasets. Different data conditions favoured different models and planning choices.

### 3.3. Representative dataset-specific behaviour

The final runs clearly showed that the system reacts differently to different data profiles:

- On **Breast Cancer**, the dataset was clean and numeric, and the system converged to a simple but strong modelling strategy with excellent performance.
- On **GHG Cleaned**, the system identified a mixed-type setting with imbalance and high-cardinality categorical risk, and compact OHE mitigation became relevant.
- On **GHG 2022_2023**, the system detected even more severe categorical expansion risk (`estimated_ohe_dim_before = 1809`) and multiple high-cardinality fields.
- On **Imbalanced Synthetic**, the system strongly shifted toward threshold-aware and precision-sensitive behaviour because overall accuracy alone would have been misleading.

### 3.4. Stable fingerprint and memory readiness

A stable fingerprinting strategy is essential for meaningful memory use. Without stable identity, the system would not know whether it had seen a dataset before. In the final version, dataset fingerprinting and memory representation were made robust enough to support repeated runs, exact reuse, and similarity-based context retrieval.

### 3.5. Agentic importance of dataset understanding

The agentic nature of the project depends heavily on this layer. The profiler is not just summarising the dataset. It provides the actual evidence that later controls:

- whether to use compact OHE,
- whether to enable imbalance handling,
- whether small-dataset caution should be triggered,
- whether memory hints should be used,
- whether reflection should interpret instability differently.

This means dataset understanding acts as the bridge between raw data and adaptive behaviour.

---

## 4. Planning logic (conditional decisions)

The planning layer is one of the clearest areas where the project moves beyond the original CE888 skeleton. In the final system, planning is not a static checklist. It is conditional, evidence-based, and connected to downstream execution.

### 4.1. Conditional planning signals

The planner inspects the dataset profile and appends steps according to what the data requires.

| Detected condition | Planner decision | Practical impact |
|---|---|---|
| Small dataset | `check_small_dataset_strategy` | Adds caution around overfitting and stability |
| Missingness | `handle_missing_data` | Signals that imputation matters |
| High-cardinality categoricals | `watch_high_cardinality_categoricals` | Draws attention to encoding risk |
| Large estimated OHE dimensionality | `watch_large_ohe_expansion` | May trigger compact OHE |
| Constant columns | `review_constant_columns` | Flags low-information features |
| Significant imbalance | `consider_imbalance_strategy` | Supports SMOTE, threshold adaptation, and minority-class analysis |
| Useful memory context | `prioritize_model:<model_name>` | Gives soft historical guidance to planning |

### 4.2. Plans include settings, not just steps

A major strength of the final planner is that it produces not only an ordered step list but also execution settings such as:

- `threshold_tuning`
- `use_smote`
- `use_tuning`
- `cv_folds`
- `search_budget_n_iter`
- `encoding_mode`
- `selection_policy`
- `selection_minority_precision_floor`
- `threshold_objective`
- `threshold_grid_mode`
- `focus_top_models_only`

This is crucial because the plan genuinely influences the execution policy.

### 4.3. Representative differences across datasets

The final runs showed meaningful plan variation.

For **Breast Cancer**, the plan was relatively simple:
- profiling,
- small dataset strategy,
- model selection,
- tuning,
- evaluation,
- reflection.

For **GHG 2022_2023**, the plan became more cautious:
- handle missing data,
- watch high-cardinality categoricals,
- watch large OHE expansion,
- review constant columns,
- compact OHE,
- imbalance strategy,
- tuning,
- reflection and re-planning.

For **Imbalanced Synthetic**, the initial plan was already imbalance-aware and later re-planning pushed the execution toward:
- composite selection,
- precision-aware thresholding,
- focus on top models only.

### 4.4. Re-planning changes the plan itself

Re-planning does not merely repeat the same workflow. In the final system it can add new steps such as:

- `replan_enable_imbalance_controls`
- `replan_switch_selection_metric`
- `replan_focus_top_models`
- `replan_increase_search_budget`
- `replan_raise_decision_threshold`
- `replan_lower_decision_threshold`
- `replan_attempt`

The exact additions depend on what reflection reports.

### 4.5. Planning assessment

The planning layer is now one of the strongest “agentic” components of the project. It transforms profiling signals and memory context into operational decisions that affect modelling, threshold behaviour, and candidate filtering. This is substantially stronger than a fixed modelling template.

---

## 5. Tool use: modelling and evaluation (metrics, baselines)

The modelling and evaluation layer is where the project’s methodological quality becomes most visible. The final version includes richer preprocessing control, multiple candidate models, bounded tuning, cross-validation, threshold adaptation, composite selection for some imbalanced cases, and uncertainty summaries.

### 5.1. Preprocessing strategy

The preprocessing pipeline separates numeric and categorical columns:

- numeric columns: median imputation + scaling,
- categorical columns: most-frequent imputation + one-hot encoding.

However, the final project extends this by adding **compact OHE** for risky categorical situations. This was important especially on the GHG datasets.

### 5.2. High-cardinality mitigation in the GHG runs

The GHG datasets provided strong evidence that adaptive preprocessing mattered.

For `global_corporate_ghg_emissions_cleaned.csv`:
- `compact_ohe_applied = true`
- high-cardinality column included `industry`
- `estimated_ohe_dim_before = 234`

For `global_corporate_ghg_emissions_2022_2023.csv`:
- `compact_ohe_applied = true`
- high-cardinality columns included:
  - `company_id`
  - `company_name`
  - `industry`
  - `notes`
  - `ticker`
- `estimated_ohe_dim_before = 1809`

This is one of the strongest experimental indicators that the planner and preprocessing logic were meaningfully adapted to the dataset.

### 5.3. Candidate models and baseline

The system evaluates multiple candidate models instead of assuming a single algorithm is always best:

| Model | Purpose |
|---|---|
| `DummyMostFrequent` | Trivial baseline |
| `LogisticRegression` | Strong linear baseline |
| `RandomForest` | Nonlinear ensemble baseline |
| `GradientBoosting` | Boosting-based alternative |
| `SVC_RBF` | Strong nonlinear kernel model for tabular data |

Including the dummy model is important because it proves whether the system is learning more than majority-class guessing.

### 5.4. Final experimental outcomes

The final experiments gave the following representative results.

#### Breast Cancer
- **Selected best model:** LogisticRegression
- Accuracy: **0.974**
- Balanced Accuracy: **0.969**
- Macro F1: **0.972**
- CV Mean Balanced Accuracy: **0.978**
- Minority precision: **0.976**
- Minority recall: **0.952**

This run showed that on a clean, largely numeric dataset, the system can settle on a simple and statistically stable model.

#### Example Dataset
The `example_dataset.csv` run produced essentially the same outcome pattern as `breast_cancer.csv`, including the same best model and almost identical metrics. Because of that, it is best treated as a **redundant validation copy or smoke-run-style dataset**, not as a separate headline experiment.

#### GHG Cleaned
- **Selected best model:** SVC_RBF
- Accuracy: **0.912**
- Balanced Accuracy: **0.856**
- Macro F1: **0.872**
- Minority precision: **0.857**
- Minority recall: **0.750**
- Compact OHE applied: **Yes**

This run shows the value of mixed-type preprocessing and threshold-aware selection in a more realistic tabular setting.

#### GHG 2022_2023
- **Selected best model:** RandomForest
- Accuracy: **0.922**
- Balanced Accuracy: **0.862**
- Macro F1: **0.884**
- Minority precision: **0.900**
- Minority recall: **0.750**
- Compact OHE applied: **Yes**
- Estimated OHE before mitigation: **1809**

This dataset is arguably the strongest showcase of the project’s preprocessing and planning logic because it combines categorical complexity, imbalance, and feature-space explosion risk.

#### Imbalanced Synthetic
- **Selected best model:** SVC_RBF
- Accuracy: **0.976**
- Balanced Accuracy: **0.799**
- Macro F1: **0.860**
- Minority precision: **0.943**
- Minority recall: **0.600**
- Threshold used after re-planning: **0.95**

This result is especially important because it shows that accuracy alone can be misleading. The dataset is highly imbalanced, and the system explicitly moved toward a precision-guarded strategy.

### 5.5. Why balanced accuracy and minority metrics matter

One of the clearest lessons from the final experiments is that **accuracy is not enough**, especially under imbalance. On `imbalanced_synthetic.csv`, the accuracy was very high (`0.976`), but the minority recall remained only `0.600`. This means the system correctly recognised that high accuracy could hide a more difficult minority-class problem. This is exactly why balanced accuracy, macro F1, minority precision, and minority recall are central to the project.

### 5.6. Threshold tuning improvement

A major methodological improvement in the final project is that threshold tuning was moved away from the test data and into a safer validation-based procedure. This makes threshold-sensitive model behaviour more defensible. It is especially useful in imbalanced datasets where the choice of threshold changes the precision–recall trade-off substantially.

### 5.7. Cross-validation and uncertainty

The final project also reports:
- CV means,
- CV standard deviations,
- fold-level scores,
- bootstrap confidence intervals.

This is important because it prevents the project from relying on one split only. It also supports later reflection about model-ranking instability.

### 5.8. Graceful degrade and robustness

Another strong engineering feature is graceful degradation. If a richer attempt fails, the system can move to simpler fallback attempts rather than crashing immediately. This increases robustness and makes the pipeline more deliverable as a software system, not just a modelling experiment.

---

## 6. Reflection and re-planning (what triggers changes; what changes)

The reflection layer is one of the main reasons the system can fairly be described as agentic. The final project does not stop at training and evaluation. It interprets the outcome and decides whether a different strategy is justified.

### 6.1. Role of the reflector

The reflector analyses:
- overall performance,
- minority-class behaviour,
- candidate separation,
- cross-validation instability,
- confusion-matrix asymmetry,
- whether re-planning is worth trying.

This means reflection is not a decorative text generator. It is a decision layer.

### 6.2. Typical triggers for re-planning

The final runs showed that re-planning can be triggered by:

| Trigger | Meaning |
|---|---|
| Class imbalance remains substantial | Standard metrics may not be sufficient |
| Top two models are not clearly separated | Ranking may be unstable |
| Minority precision/recall trade-off is undesirable | Threshold or selection policy may need revision |
| Feature-space risk is high | Preprocessing or candidate strategy may need adjustment |
| Some gains appear too small or unstable | More cautious stopping or alternative focus is needed |

### 6.3. What changed after reflection in the final runs?

The final experiments showed several concrete reflective changes:

- switching from simple balanced-accuracy-driven selection to **composite selection**,
- introducing **minority precision floors**,
- changing threshold objectives to:
  - `precision_guarded`
  - `minority_recall_priority`,
- changing threshold grid modes to:
  - `precision_focused`
  - `recall_focused`,
- narrowing candidate sets to the top models only,
- increasing search budget in some scenarios.

These are real behavioural changes, not cosmetic ones.

### 6.4. Breast Cancer reflection outcome

For Breast Cancer, reflection reported `status = ok`.  
There were no critical issues, but it still noted:
- the dataset is small,
- the top two models were not statistically separated,
- false positives slightly exceeded false negatives.

The recommended action was light:
- `focus_top_models`

This is reasonable. The system did not radically change strategy because the dataset was already performing very well.

### 6.5. GHG reflection outcome

For the GHG datasets, reflection was more demanding. It repeatedly identified:
- class imbalance,
- model-ranking instability,
- minority-class difficulty,
- remaining false positive / false negative trade-offs.

This caused the planner to move toward:
- composite selection,
- precision-aware or recall-aware thresholding,
- top-model filtering,
- sometimes increased search budget.

This is strong evidence of adaptive behaviour.

### 6.6. Imbalanced Synthetic reflection outcome

The imbalanced synthetic dataset gave one of the clearest reflection stories. Reflection recognised that the minority class remained substantially harder, and that false negatives were an important concern. The second iteration then moved to a precision-focused policy with a very high threshold (`0.95`), resulting in extremely high minority precision but weaker minority recall. This is a valid trade-off to discuss in the report: **the system became stricter about positive predictions**.

### 6.7. Replan history as evidence

A strong design decision is that reflective changes are persisted in `replan_history.json`. This file records:
- iteration number,
- plan summary,
- settings,
- best model,
- performance changes,
- issues,
- recommendations.

This makes re-planning auditable rather than hidden.

### 6.8. Reflection assessment

The reflection and re-planning layer is one of the strongest contributions of the project. It gives the pipeline the ability to diagnose its own results and revise execution strategy. That is far more agentic than simply looping through models once.

---

## 7. Memory & learning (what is stored; how it is used)

The memory layer is implemented as an explicit JSON-based store. It is transparent, file-based, and inspectable, which makes it suitable for coursework evaluation and auditing.

### 7.1. Two forms of retrieval

The final memory system supports:

1. **Exact retrieval** through a stable fingerprint.
2. **Similarity-based retrieval** through structural meta-features.

This means the system can benefit both from exact repeated datasets and from datasets with similar structure.

### 7.2. What is stored in memory?

The memory store preserves information such as:
- fingerprint,
- shape,
- feature counts,
- missingness,
- imbalance ratio,
- estimated OHE size,
- best model,
- best metrics,
- plan and plan settings,
- effective execution settings,
- timestamps,
- run notes.

This makes memory useful not only for “what worked before?” but also for “under what conditions did it work?”

### 7.3. Memory effects seen in final runs

The final experiments showed both exact and similarity-based usage:

- On repeated runs of Breast Cancer / Example Dataset, memory recognised previous successful structure and prioritised models accordingly.
- On repeated runs of the imbalanced synthetic dataset, memory produced exact hits and supported prioritisation of `SVC_RBF`.
- On the GHG datasets, memory was able to retrieve structurally similar previous runs and use them as soft hints.

Importantly, the memory influence is **soft prioritisation**, not blind reuse. Candidate ordering can change, but the modelling stage still evaluates performance empirically.

### 7.4. Memory confidence

The similarity outputs also exposed an important limitation: some retrieved similar datasets had **very low confidence**. This is useful because it shows the system does not claim that weak similarity is strong evidence. In the report, this can be framed as a positive transparency feature: memory gives hints, but those hints are not treated as ground truth.

### 7.5. Engineering improvements in memory

During development, the memory layer was strengthened by:
- stabilising dataset fingerprints,
- making feature vectors backward-compatible,
- improving compatibility with tests,
- refining similarity output format,
- making the storage structure more consistent.

These changes were important for both robustness and reproducibility.

### 7.6. Memory assessment

The memory layer is appropriate in scope for CE888. It is not an opaque meta-learning system, but it still gives the pipeline a meaningful notion of prior experience. This strengthens the system’s agentic character while preserving transparency.

---

## 8. Ethics & limitations

This project should be understood as an **offline decision-support prototype**, not as a production-grade autonomous system. For that reason, it is important to state both its strengths and its limitations honestly.

### 8.1. Benchmark strength vs real-world realism

The project uses both classic benchmarks and more realistic mixed-type datasets.  
However:
- Breast Cancer is clean and relatively easy,
- the synthetic imbalanced dataset is intentionally artificial,
- the GHG datasets are more realistic but still limited and simplified compared with actual industrial decision environments.

Therefore, strong performance on these datasets should not be interpreted as proof of universal real-world readiness.

### 8.2. Predictions are not authoritative decisions

The GHG-related predictions should not be interpreted as authoritative decisions about corporate sustainability verification. The system performs statistical classification over the provided CSV features only. Its outputs are useful for experimentation and decision support, not as a substitute for expert or regulatory judgment.

### 8.3. Statistical separation is sometimes weak

Several final runs showed that the top two models were **not clearly separated by paired statistical tests**. This is important to acknowledge. It means that in some cases, the selected best model should be interpreted as a reasonable winner rather than an indisputable one.

### 8.4. Small datasets can look deceptively strong

On datasets such as Breast Cancer, the scores are excellent. However, the system itself correctly notes that small datasets should be interpreted carefully. Very strong scores on a small benchmark do not automatically imply equal robustness on more complex real-world data.

### 8.5. Imbalanced datasets still remain difficult

The imbalanced synthetic run is a good example. The system achieved very high accuracy and strong minority precision, but minority recall remained harder. This shows that even after adaptive re-planning, minority-class performance remains a genuine challenge.

### 8.6. Memory is helpful but not perfect

Similarity-based memory is still heuristic. It can produce low-confidence suggestions, and these should not be over-interpreted. This is a limitation, but also a reason why the memory system remains appropriately cautious.

### 8.7. Limited model family and scope

The model family is good for coursework scope, but still limited. The project does not include:
- stacking or blending,
- neural tabular architectures,
- fairness auditing,
- cost-sensitive loss modelling,
- multiclass extensions,
- richer calibration techniques.

These are valid future improvements.

### 8.8. Visual EDA remains limited

The final system is stronger in structured profiling than in rich visual exploratory analysis. It persists confusion matrices and profile summaries, but it does not yet produce a full automatic set of visual EDA plots such as correlation heatmaps, histograms, violin plots, or feature-importance dashboards.

### 8.9. Ethical assessment

Overall, the project is ethically stronger than a black-box modelling script because:
- it is transparent,
- it saves reasoning artefacts,
- it exposes limitations,
- it does not pretend to be a human decision-maker,
- and it keeps memory explicit and inspectable.

---

## 9. Conclusion & future work

This project successfully transforms the CE888 starting skeleton into a substantially more capable **offline agentic data scientist** for tabular classification. The final system can:

- inspect a dataset structurally,
- generate a conditional execution plan,
- adapt preprocessing and modelling strategy,
- evaluate multiple candidates,
- interpret results through reflection,
- re-plan when needed,
- and retain useful experience through memory.

This transformation is visible not only in the code, but also in the artefacts and tests. The project now produces structured outputs such as `plan.json`, `metrics.json`, `reflection.json`, `execution_trace.json`, and `replan_history.json`, making its behaviour auditable after execution. In addition, the repository achieved strong testing status, with **46 passing tests** and **84% total coverage**.

The final experiments showed that the system adapts across different dataset conditions:

- On a clean benchmark such as Breast Cancer, it selected a stable linear model and achieved excellent results.
- On GHG datasets, it activated compact OHE and more cautious planning due to mixed types, imbalance, and categorical expansion risk.
- On a heavily imbalanced synthetic dataset, it shifted toward precision-guarded threshold behaviour and exposed the trade-off between high accuracy and minority recall.

These experiments show that the system is not simply a fixed classification pipeline. It is a workflow that changes strategy when the data suggests it should.

### Future work

There are several meaningful directions for future improvement:

- adding richer automatic EDA visualisations,
- integrating more advanced calibration methods,
- extending the model family,
- supporting multiclass classification,
- improving memory similarity with richer historical evidence,
- adding fairness and subgroup analysis,
- supporting stronger nested evaluation strategies,
- and extending reflection so that it can make even more targeted corrective decisions.

Overall, the final system aligns well with the goals of CE888. It is modular, tested, inspectable, and genuinely adaptive. It should therefore be viewed not merely as a classifier runner, but as an **offline agentic data science system** whose behaviour is driven by dataset evidence, preserved through artefacts, and strengthened through iterative engineering.