# Orchestrator for an "agentic" offline data scientist pipeline.
# Handles dataset loading, profiling, planning, training, evaluation, reflection,
# and optional re-planning cycles. Designed primarily for classification tasks.

import inspect
import os
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import pandas as pd

from agents.memory import JSONMemory
from agents.planner import create_plan
from agents.reflector import (
    apply_replan_strategy,
    derive_replan_settings,
    reflect,
    should_replan,
)
from tools.data_profiler import dataset_fingerprint, infer_target_column, profile_dataset
from tools.evaluation import evaluate_best, save_json, write_markdown_report
from tools.modelling import (
    build_preprocessor,
    get_encoding_strategy,
    select_models,
    train_models,
)


@dataclass
class RunContext:
    run_id: str
    started_at: str
    data_path: str
    target: str
    output_dir: str
    seed: int
    test_size: float
    max_replans: int


def now_iso() -> str:
    """Return current UTC time in ISO 8601 format (no microseconds) with Z suffix."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class AgenticDataScientist:
    """
    Offline Agentic Data Scientist (classification-focused).

    Responsibilities:
    - load and profile datasets
    - create a plan (via planner)
    - build preprocessors and select candidate models
    - train and evaluate models
    - reflect on results and optionally re-plan
    - persist artefacts and update memory
    """

    CORE_STEPS = [
        "profile_dataset",
        "build_preprocessor",
        "select_models",
        "train_models",
        "evaluate",
        "reflect",
        "write_report",
    ]

    def __init__(self, memory_path: str = "agent_memory.json", verbose: bool = True):
        self.verbose = verbose
        self.memory = JSONMemory(memory_path)

        self.ctx: Optional[RunContext] = None
        self.state: Dict[str, Any] = {}
        self.log_file: Optional[str] = None
        self.execution_trace: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Logging / trace
    # -------------------------------------------------------------------------

    def log(self, msg: str) -> None:
        stamped = f"[{now_iso()}] [AgenticDataScientist] {msg}"
        if self.verbose:
            print(stamped)

        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(stamped + "\n")

    def _save_execution_trace(self) -> None:
        if not self.ctx:
            return
        save_json(
            os.path.join(self.ctx.output_dir, "execution_trace.json"),
            {"steps": self.execution_trace},
        )

    def _execute_step(
        self,
        name: str,
        fn: Callable[[], Any],
        enabled: bool = True,
        retries: int = 0,
        artifact_getter: Optional[Callable[[Any], List[str]]] = None,
    ) -> Any:
        if not enabled:
            entry = {
                "step": name,
                "status": "skip",
                "attempts": 0,
                "duration_sec": 0.0,
                "artifacts": [],
                "error": None,
                "timestamp": now_iso(),
                "iteration": self.state.get("replan_count", 0),
            }
            self.execution_trace.append(entry)
            self._save_execution_trace()
            self.log(f"Step {name} skipped.")
            return None

        last_error = None

        for attempt in range(1, retries + 2):
            start = time.perf_counter()
            try:
                result = fn()
                duration = round(time.perf_counter() - start, 3)

                artifacts: List[str] = []
                if artifact_getter:
                    try:
                        artifacts = artifact_getter(result) or []
                    except Exception:
                        artifacts = []

                artifacts = [
                    a for a in artifacts
                    if isinstance(a, str) and os.path.exists(a)
                ]

                entry = {
                    "step": name,
                    "status": "ok",
                    "attempts": attempt,
                    "duration_sec": duration,
                    "artifacts": artifacts,
                    "error": None,
                    "timestamp": now_iso(),
                    "iteration": self.state.get("replan_count", 0),
                }
                self.execution_trace.append(entry)
                self._save_execution_trace()
                self.log(f"Step {name} ok in {duration:.3f}s.")
                return result

            except Exception as e:
                duration = round(time.perf_counter() - start, 3)
                last_error = {
                    "type": type(e).__name__,
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                }

                if attempt <= retries:
                    self.log(f"Step {name} failed on attempt {attempt}; retrying...")
                    continue

                entry = {
                    "step": name,
                    "status": "fail",
                    "attempts": attempt,
                    "duration_sec": duration,
                    "artifacts": [],
                    "error": last_error,
                    "timestamp": now_iso(),
                    "iteration": self.state.get("replan_count", 0),
                }
                self.execution_trace.append(entry)
                self._save_execution_trace()
                self.log(f"Step {name} failed after {attempt} attempt(s).")
                raise

        raise RuntimeError(f"Unexpected execution state in step {name}: {last_error}")

    # -------------------------------------------------------------------------
    # Data / validation helpers
    # -------------------------------------------------------------------------

    def load_data(self, path: str) -> pd.DataFrame:
        self.log(f"Loading dataset: {path}")
        df = pd.read_csv(path)
        self.log(f"Loaded {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    @staticmethod
    def _dedupe_preserve_order(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for item in items:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out

    @staticmethod
    def _safe_float(x: Any, default: float = 0.0) -> float:
        try:
            if x is None:
                return default
            return float(x)
        except Exception:
            return default

    def _normalize_step(self, step: Any) -> Dict[str, Any]:
        if isinstance(step, str):
            return {
                "name": step,
                "reason": "",
                "enabled": True,
            }

        if isinstance(step, dict):
            name = str(step.get("name", "")).strip()
            if not name:
                raise ValueError(f"Planner returned an invalid step: {step}")

            return {
                "name": name,
                "reason": str(step.get("reason", "")),
                "enabled": bool(step.get("enabled", True)),
            }

        raise TypeError(f"Unsupported step type from planner: {type(step).__name__}")

    def _ensure_core_steps(self, structured_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        names = [s["name"] for s in structured_steps]

        for core_step in self.CORE_STEPS:
            if core_step not in names:
                structured_steps.append(
                    {
                        "name": core_step,
                        "reason": "Injected by orchestrator to keep the pipeline executable.",
                        "enabled": True,
                    }
                )

        return structured_steps

    def _normalize_plan_payload(self, plan_payload: Any) -> Dict[str, Any]:
        if isinstance(plan_payload, list):
            structured_steps = [self._normalize_step(s) for s in plan_payload]
            settings: Dict[str, Any] = {}
        elif isinstance(plan_payload, dict):
            raw_steps = plan_payload.get("steps")
            if raw_steps is None:
                raw_steps = plan_payload.get("summary", [])
            structured_steps = [self._normalize_step(s) for s in raw_steps]
            settings = dict(plan_payload.get("settings", {}))
        else:
            raise TypeError(
                f"Planner returned unsupported payload type: {type(plan_payload).__name__}"
            )

        structured_steps = self._ensure_core_steps(structured_steps)
        summary = [s["name"] for s in structured_steps if s.get("enabled", True)]
        summary = self._dedupe_preserve_order(summary)

        return {
            "steps": structured_steps,
            "settings": settings,
            "summary": summary,
        }

    def _merge_replanned_structured_steps(
        self,
        old_structured_steps: List[Dict[str, Any]],
        new_plan_steps: List[str],
    ) -> List[Dict[str, Any]]:
        old_map = {s["name"]: dict(s) for s in old_structured_steps}
        merged: List[Dict[str, Any]] = []

        for step_name in self._dedupe_preserve_order(new_plan_steps):
            if step_name in old_map:
                merged.append(old_map[step_name])
            else:
                merged.append(
                    {
                        "name": step_name,
                        "reason": "Added after reflection-driven replanning.",
                        "enabled": True,
                    }
                )

        merged = self._ensure_core_steps(merged)
        return merged

    @staticmethod
    def _validate_train_results(results: Any) -> None:
        if not isinstance(results, dict):
            raise TypeError("train_models must return a dict.")

        if "best" not in results:
            raise ValueError("Training results do not contain a 'best' entry.")

    @staticmethod
    def _validate_eval_payload(eval_payload: Any) -> None:
        if not isinstance(eval_payload, dict):
            raise TypeError("evaluate_best must return a dict.")

        if "best_metrics" not in eval_payload:
            raise ValueError("Evaluation payload is missing 'best_metrics'.")

        if "all_metrics" not in eval_payload:
            raise ValueError("Evaluation payload is missing 'all_metrics'.")

    def _call_create_plan(
        self,
        dataset_profile: Dict[str, Any],
        memory_context: Dict[str, Any],
    ) -> Any:
        sig = inspect.signature(create_plan)
        kwargs: Dict[str, Any] = {"dataset_profile": dataset_profile}

        if "memory_hint" in sig.parameters:
            kwargs["memory_hint"] = memory_context

        return create_plan(**kwargs)

    def _call_reflect(
        self,
        dataset_profile: Dict[str, Any],
        eval_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        sig = inspect.signature(reflect)
        kwargs: Dict[str, Any] = {
            "dataset_profile": dataset_profile,
            "evaluation": eval_payload["best_metrics"],
            "all_metrics": eval_payload["all_metrics"],
        }

        if "classification_report_dict" in sig.parameters:
            kwargs["classification_report_dict"] = eval_payload.get("classification_report_dict")

        if "confusion_matrix" in sig.parameters:
            kwargs["confusion_matrix"] = eval_payload.get("confusion_matrix")

        return reflect(**kwargs)

    def _call_train_models(
        self,
        *,
        df: pd.DataFrame,
        target: str,
        preprocessor: Any,
        candidates: List[Tuple[str, Any]],
        seed: int,
        test_size: float,
        output_dir: str,
        verbose: bool,
        threshold_tuning: bool,
        use_smote: bool,
        use_tuning: bool,
        use_cv: bool,
        cv_folds: int,
        search_budget_n_iter: int,
        encoding_mode: Optional[str],
        threshold_objective: str,
        threshold_grid_mode: str,
        threshold_minority_precision_floor: Optional[float],
        selection_policy: str,
        selection_minority_precision_floor: Optional[float],
        selection_score_weights: Dict[str, float],
    ) -> Dict[str, Any]:
        sig = inspect.signature(train_models)
        kwargs: Dict[str, Any] = {
            "df": df,
            "target": target,
            "preprocessor": preprocessor,
            "candidates": candidates,
            "seed": seed,
            "test_size": test_size,
            "output_dir": output_dir,
            "verbose": verbose,
            "threshold_tuning": threshold_tuning,
            "use_smote": use_smote,
            "use_tuning": use_tuning,
            "use_cv": use_cv,
            "cv_folds": cv_folds,
            "search_budget_n_iter": search_budget_n_iter,
            "encoding_mode": encoding_mode,
        }

        optional_args = {
            "threshold_objective": threshold_objective,
            "threshold_grid_mode": threshold_grid_mode,
            "threshold_minority_precision_floor": threshold_minority_precision_floor,
            "selection_policy": selection_policy,
            "selection_minority_precision_floor": selection_minority_precision_floor,
            "selection_score_weights": selection_score_weights,
        }

        for k, v in optional_args.items():
            if k in sig.parameters:
                kwargs[k] = v

        return train_models(**kwargs)

    def _build_current_plan_payload(
        self,
        structured_steps: List[Dict[str, Any]],
        plan_settings: Dict[str, Any],
        plan_steps: List[str],
        effective_execution: Dict[str, Any],
        prev: Optional[Dict[str, Any]],
        similar_datasets: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return {
            "steps": structured_steps,
            "settings": plan_settings,
            "summary": plan_steps,
            "effective_execution": effective_execution,
            "memory_context": {
                "exact_match_found": bool(prev),
                "similar_datasets": similar_datasets,
            },
            "replan_history_length": len(self.state.get("replan_history", [])),
        }

    def _extract_prioritized_model(self, plan_steps: List[str]) -> Optional[str]:
        for step in plan_steps:
            if step.startswith("prioritize_model:"):
                return step.split(":", 1)[1].strip() or None
        return None

    def _soft_prioritize_candidates_by_memory(
        self,
        candidates: List[Tuple[str, Any]],
        prioritized_model_name: Optional[str],
    ) -> List[Tuple[str, Any]]:
        if not prioritized_model_name:
            return candidates

        front: List[Tuple[str, Any]] = []
        rest: List[Tuple[str, Any]] = []

        for name, model in candidates:
            if name == prioritized_model_name:
                front.append((name, model))
            else:
                rest.append((name, model))

        if front:
            self.log(f"Soft-prioritized candidate order using memory hint: {prioritized_model_name}")
            return front + rest

        return candidates

    def _focus_candidates_after_reflection(
        self,
        candidates: List[Tuple[str, Any]],
        focus_top_models_only: bool,
    ) -> List[Tuple[str, Any]]:
        if not focus_top_models_only:
            return candidates

        last_all_metrics = self.state.get("last_all_metrics")
        if not last_all_metrics:
            return candidates

        ranked = sorted(
            last_all_metrics,
            key=lambda m: (
                self._safe_float(m.get("selection_score"), -1.0),
                self._safe_float(m.get("cv_mean_balanced_accuracy"), -1.0),
                self._safe_float(m.get("cv_mean_f1_macro"), -1.0),
                self._safe_float(m.get("balanced_accuracy"), -1.0),
            ),
            reverse=True,
        )
        top_names = {m.get("model") for m in ranked[:2] if m.get("model")}
        if not top_names:
            return candidates

        filtered = [(name, model) for name, model in candidates if name in top_names]
        if filtered:
            self.log(f"Reflection narrowed replan candidate set to {len(filtered)} model(s).")
            return filtered

        return candidates

    # -------------------------------------------------------------------------
    # Main run
    # -------------------------------------------------------------------------

    def run(
        self,
        data_path: str,
        target: str,
        output_root: str = "outputs",
        seed: int = 42,
        test_size: float = 0.2,
        max_replans: int = 1,
        threshold_tuning: Optional[bool] = None,
        use_smote: Optional[bool] = None,
        use_tuning: Optional[bool] = None,
        use_memory: bool = True,
        use_cv: bool = True,
    ) -> str:
        run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:8]
        output_dir = os.path.join(output_root, run_id)
        os.makedirs(output_dir, exist_ok=True)

        self.log_file = os.path.join(output_dir, "run.log")
        self.log("Run started.")
        self.log(f"User threshold_tuning override: {threshold_tuning}")
        self.log(f"User SMOTE override: {use_smote}")
        self.log(f"User tuning override: {use_tuning}")
        self.log(f"Memory enabled: {use_memory}")
        self.log(f"CV enabled: {use_cv}")
        self.log("USING STRONGEST ORCHESTRATOR VERSION")

        self.ctx = RunContext(
            run_id=run_id,
            started_at=now_iso(),
            data_path=data_path,
            target=target,
            output_dir=output_dir,
            seed=seed,
            test_size=test_size,
            max_replans=max_replans,
        )

        self.state = {
            "replan_count": 0,
            "last_best_balanced_accuracy": None,
            "last_best_minority_precision": None,
            "last_best_selection_score": None,
            "last_all_metrics": None,
            "replan_history": [],
        }
        self.execution_trace = []

        df = self._execute_step(
            "load_data",
            lambda: self.load_data(data_path),
            enabled=True,
            retries=1,
        )

        if target.strip().lower() == "auto":
            inferred = self._execute_step(
                "infer_target_column",
                lambda: infer_target_column(df),
                enabled=True,
                retries=0,
            )
            if not inferred:
                raise ValueError("Could not infer target column. Please provide --target <name>.")
            self.ctx.target = inferred
            self.log(f"Inferred target: {inferred}")

        profile = self._execute_step(
            "profile_dataset",
            lambda: profile_dataset(df, self.ctx.target),
            enabled=True,
            retries=0,
        )

        profile.setdefault("notes", [])

        profile["encoding_strategy"] = get_encoding_strategy(profile)
        if profile["encoding_strategy"].get("compact_ohe_applied"):
            note = "Compact OHE mitigation applied: rare categories grouped and category expansion capped."
            if note not in profile["notes"]:
                profile["notes"].append(note)

        fp = self._execute_step(
            "dataset_fingerprint",
            lambda: dataset_fingerprint(df, self.ctx.target),
            enabled=True,
            retries=0,
        )

        prev = self._execute_step(
            "memory_lookup",
            lambda: self.memory.get_dataset_record(fp),
            enabled=use_memory,
            retries=0,
        )

        similar_datasets = []
        prev = self._execute_step(
            "memory_lookup",
            lambda: self.memory.get_dataset_record(fp),
            enabled=use_memory,
            retries=0,
        )

        similar_datasets = self._execute_step(
            "memory_similarity_lookup",
            lambda: self.memory.find_similar_datasets(
                current_profile=profile,
                exclude_fingerprint=fp,
                top_k=3,
            ),
            enabled=use_memory,
            retries=0,
        )

        if not use_memory:
            prev = None
            similar_datasets = []
            self.log("Memory disabled; exact and similarity retrieval skipped.")
        elif similar_datasets:
            self.log(f"Top similar datasets: {similar_datasets}")
        else:
            self.log("No similar datasets found.")

        if prev:
            self.log(
                f"Memory hit: previously best={prev.get('best_model')} | "
                f"rows={prev.get('shape', {}).get('rows')} | "
                f"n_numeric={prev.get('n_numeric')} | "
                f"n_categorical={prev.get('n_categorical')} | "
                f"imbalance={prev.get('imbalance_ratio')}"
            )
        else:
            self.log("No memory hit for this dataset fingerprint.")

        memory_context = {
            "exact_match": prev,
            "similar_datasets": similar_datasets or [],
        }

        raw_plan_payload = self._execute_step(
            "create_plan",
            lambda: self._call_create_plan(profile, memory_context),
            enabled=True,
            retries=0,
        )

        normalized_plan = self._normalize_plan_payload(raw_plan_payload)
        structured_steps = normalized_plan["steps"]
        plan_settings = normalized_plan["settings"]
        plan_steps = normalized_plan["summary"]

        self.log(f"Plan steps: {plan_steps}")
        self.log(f"Plan settings: {plan_settings}")

        while True:
            effective_threshold_tuning = (
                plan_settings.get("threshold_tuning", True)
                if threshold_tuning is None
                else threshold_tuning
            )
            effective_use_smote = (
                plan_settings.get("use_smote", False)
                if use_smote is None
                else use_smote
            )
            effective_use_tuning = (
                plan_settings.get("use_tuning", False)
                if use_tuning is None
                else use_tuning
            )
            effective_cv_folds = int(plan_settings.get("cv_folds", 5))
            effective_search_budget_n_iter = int(plan_settings.get("search_budget_n_iter", 5))
            effective_encoding_mode = plan_settings.get("encoding_mode", None)

            effective_threshold_objective = str(plan_settings.get("threshold_objective", "balanced_accuracy"))
            effective_threshold_grid_mode = str(plan_settings.get("threshold_grid_mode", "standard"))
            effective_threshold_minority_precision_floor = plan_settings.get("threshold_minority_precision_floor", None)

            effective_selection_policy = str(plan_settings.get("selection_policy", "balanced_accuracy"))
            effective_selection_minority_precision_floor = plan_settings.get("selection_minority_precision_floor", None)
            effective_selection_score_weights = dict(plan_settings.get("selection_score_weights", {}))
            effective_focus_top_models_only = bool(plan_settings.get("focus_top_models_only", False))

            profile["encoding_strategy"] = get_encoding_strategy(
                profile,
                encoding_mode=effective_encoding_mode,
            )

            effective_execution = {
                "threshold_tuning": effective_threshold_tuning,
                "threshold_objective": effective_threshold_objective,
                "threshold_grid_mode": effective_threshold_grid_mode,
                "threshold_minority_precision_floor": effective_threshold_minority_precision_floor,
                "use_smote": effective_use_smote,
                "use_tuning": effective_use_tuning,
                "cv_folds": effective_cv_folds,
                "search_budget_n_iter": effective_search_budget_n_iter,
                "encoding_mode": effective_encoding_mode,
                "selection_policy": effective_selection_policy,
                "selection_minority_precision_floor": effective_selection_minority_precision_floor,
                "selection_score_weights": effective_selection_score_weights,
                "focus_top_models_only": effective_focus_top_models_only,
                "use_memory": use_memory,
                "use_cv": use_cv,
            }

            self.log(
                "Effective execution flags: "
                f"threshold_tuning={effective_threshold_tuning}, "
                f"threshold_objective={effective_threshold_objective}, "
                f"threshold_grid_mode={effective_threshold_grid_mode}, "
                f"threshold_minority_precision_floor={effective_threshold_minority_precision_floor}, "
                f"use_smote={effective_use_smote}, "
                f"use_tuning={effective_use_tuning}, "
                f"cv_folds={effective_cv_folds}, "
                f"search_budget_n_iter={effective_search_budget_n_iter}, "
                f"encoding_mode={effective_encoding_mode}, "
                f"selection_policy={effective_selection_policy}, "
                f"selection_minority_precision_floor={effective_selection_minority_precision_floor}, "
                f"focus_top_models_only={effective_focus_top_models_only}, "
                f"use_memory={use_memory}, "
                f"use_cv={use_cv}"
            )

            preprocessor = self._execute_step(
                "build_preprocessor",
                lambda: build_preprocessor(profile, encoding_mode=effective_encoding_mode),
                enabled="build_preprocessor" in plan_steps,
                retries=1,
            )

            candidates = self._execute_step(
                "select_models",
                lambda: select_models(profile, seed=self.ctx.seed),
                enabled="select_models" in plan_steps,
                retries=1,
            )

            if candidates is None:
                raise ValueError("No candidate models available because select_models was skipped.")

            prioritized_model = self._extract_prioritized_model(plan_steps)
            candidates = self._soft_prioritize_candidates_by_memory(candidates, prioritized_model)
            candidates = self._focus_candidates_after_reflection(
                candidates=candidates,
                focus_top_models_only=effective_focus_top_models_only,
            )

            self.log(f"Candidate models: {[n for n, _ in candidates]}")

            results = self._execute_step(
                "train_models",
                lambda: self._call_train_models(
                    df=df,
                    target=self.ctx.target,
                    preprocessor=preprocessor,
                    candidates=candidates,
                    seed=self.ctx.seed,
                    test_size=self.ctx.test_size,
                    output_dir=self.ctx.output_dir,
                    verbose=self.verbose,
                    threshold_tuning=effective_threshold_tuning,
                    use_smote=effective_use_smote,
                    use_tuning=effective_use_tuning,
                    use_cv=use_cv,
                    cv_folds=effective_cv_folds,
                    search_budget_n_iter=effective_search_budget_n_iter,
                    encoding_mode=effective_encoding_mode,
                    threshold_objective=effective_threshold_objective,
                    threshold_grid_mode=effective_threshold_grid_mode,
                    threshold_minority_precision_floor=effective_threshold_minority_precision_floor,
                    selection_policy=effective_selection_policy,
                    selection_minority_precision_floor=effective_selection_minority_precision_floor,
                    selection_score_weights=effective_selection_score_weights,
                ),
                enabled="train_models" in plan_steps,
                retries=1,
            )

            self._validate_train_results(results)

            if results.get("failed_models"):
                self.log(
                    f"Graceful degrade activated: {len(results['failed_models'])} "
                    "model(s) failed or required fallback."
                )

            eval_payload = self._execute_step(
                "evaluate",
                lambda: evaluate_best(results, output_dir=self.ctx.output_dir),
                enabled="evaluate" in plan_steps,
                retries=1,
                artifact_getter=lambda r: [r.get("confusion_matrix_path")] if isinstance(r, dict) else [],
            )

            self._validate_eval_payload(eval_payload)

            eval_payload["failed_models"] = results.get("failed_models", [])
            eval_payload["preprocessing_strategy"] = profile.get("encoding_strategy", {})

            best_model_path = os.path.join(self.ctx.output_dir, "best_model.joblib")
            best_model_summary_path = os.path.join(self.ctx.output_dir, "best_model_summary.txt")

            eval_payload["best_model_artifact"] = best_model_path
            eval_payload["best_model_summary_path"] = best_model_summary_path

            reflection = self._execute_step(
                "reflect",
                lambda: self._call_reflect(profile, eval_payload),
                enabled="reflect" in plan_steps,
                retries=0,
            )

            if reflection is None:
                reflection = {
                    "status": "ok",
                    "best_model": eval_payload["best_metrics"]["model"],
                    "issues": [],
                    "suggestions": ["Reflection step was disabled by the plan."],
                    "recommended_actions": [],
                    "replan_recommended": False,
                }

            current_bal_acc = float(eval_payload["best_metrics"].get("balanced_accuracy", 0.0))
            current_minority_precision = float(eval_payload["best_metrics"].get("minority_precision", 0.0))
            current_selection_score = float(eval_payload["best_metrics"].get("selection_score", 0.0))

            previous_bal_acc = self.state.get("last_best_balanced_accuracy")
            previous_minority_precision = self.state.get("last_best_minority_precision")
            previous_selection_score = self.state.get("last_best_selection_score")

            if previous_bal_acc is None:
                reflection["improvement_from_previous_iter"] = None
                reflection["significant_improvement"] = False
                reflection["diminishing_returns"] = False
            else:
                delta_bal_acc = current_bal_acc - float(previous_bal_acc)
                delta_min_prec = current_minority_precision - float(previous_minority_precision or 0.0)
                delta_selection_score = current_selection_score - float(previous_selection_score or 0.0)

                reflection["improvement_from_previous_iter"] = {
                    "balanced_accuracy": round(delta_bal_acc, 6),
                    "minority_precision": round(delta_min_prec, 6),
                    "selection_score": round(delta_selection_score, 6),
                }

                significant_improvement = False

                if delta_selection_score >= 0.01:
                    significant_improvement = True
                elif delta_selection_score >= 0.0 and delta_bal_acc >= 0.005 and delta_min_prec >= 0.02:
                    significant_improvement = True
                elif delta_selection_score >= 0.0 and delta_bal_acc >= 0.015 and delta_min_prec >= -0.01:
                    significant_improvement = True

                reflection["significant_improvement"] = bool(significant_improvement)

                reflection["diminishing_returns"] = bool(
                    delta_selection_score < 0.005
                    and delta_bal_acc < 0.005
                    and delta_min_prec < 0.02
                )

            self.state["last_best_balanced_accuracy"] = current_bal_acc
            self.state["last_best_minority_precision"] = current_minority_precision
            self.state["last_best_selection_score"] = current_selection_score
            self.state["last_all_metrics"] = eval_payload.get("all_metrics", [])

            iteration_snapshot = {
                "iteration": self.state["replan_count"],
                "plan_summary": list(plan_steps),
                "plan_settings": dict(plan_settings),
                "effective_execution": dict(effective_execution),
                "best_model": eval_payload["best_metrics"]["model"],
                "balanced_accuracy": eval_payload["best_metrics"].get("balanced_accuracy"),
                "minority_precision": eval_payload["best_metrics"].get("minority_precision"),
                "selection_score": eval_payload["best_metrics"].get("selection_score"),
                "issues": list(reflection.get("issues", [])),
                "suggestions": list(reflection.get("suggestions", [])),
                "recommended_actions": list(reflection.get("recommended_actions", [])),
                "replan_recommended": bool(reflection.get("replan_recommended", False)),
                "improvement_from_previous_iter": reflection.get("improvement_from_previous_iter"),
                "significant_improvement": bool(reflection.get("significant_improvement", False)),
            }
            self.state["replan_history"].append(iteration_snapshot)

            current_plan_payload = self._build_current_plan_payload(
                structured_steps=structured_steps,
                plan_settings=plan_settings,
                plan_steps=plan_steps,
                effective_execution=effective_execution,
                prev=prev,
                similar_datasets=similar_datasets or [],
            )

            artefact_paths = [
                os.path.join(self.ctx.output_dir, "eda_summary.json"),
                os.path.join(self.ctx.output_dir, "plan.json"),
                os.path.join(self.ctx.output_dir, "metrics.json"),
                os.path.join(self.ctx.output_dir, "reflection.json"),
                os.path.join(self.ctx.output_dir, "replan_history.json"),
                os.path.join(self.ctx.output_dir, "best_model.joblib"),
                os.path.join(self.ctx.output_dir, "best_model_summary.txt"),
            ]

            def _save_core_artefacts() -> List[str]:
                eda_path = os.path.join(self.ctx.output_dir, "eda_summary.json")
                plan_path = os.path.join(self.ctx.output_dir, "plan.json")
                metrics_path = os.path.join(self.ctx.output_dir, "metrics.json")
                reflection_path = os.path.join(self.ctx.output_dir, "reflection.json")
                replan_history_path = os.path.join(self.ctx.output_dir, "replan_history.json")
                model_summary_path = os.path.join(self.ctx.output_dir, "best_model_summary.txt")

                save_json(eda_path, profile)
                save_json(plan_path, current_plan_payload)
                save_json(metrics_path, eval_payload)
                save_json(reflection_path, reflection)
                save_json(replan_history_path, self.state["replan_history"])

                best_pipeline = results.get("best", {}).get("pipeline")
                if best_pipeline is None:
                    raise ValueError(
                        "Best pipeline not found in training results; cannot save best_model.joblib."
                    )

                joblib.dump(best_pipeline, best_model_path)

                with open(model_summary_path, "w", encoding="utf-8") as f:
                    f.write("BEST MODEL SUMMARY\n")
                    f.write("=" * 60 + "\n")
                    f.write(f"Best model name: {eval_payload['best_metrics'].get('model')}\n")
                    f.write(f"Balanced accuracy: {eval_payload['best_metrics'].get('balanced_accuracy')}\n")
                    f.write(f"Minority precision: {eval_payload['best_metrics'].get('minority_precision')}\n")
                    f.write(f"Selection score: {eval_payload['best_metrics'].get('selection_score')}\n")
                    f.write(f"F1 macro: {eval_payload['best_metrics'].get('f1_macro')}\n\n")
                    f.write("Pipeline object:\n")
                    f.write(str(best_pipeline))
                    f.write("\n\n")

                    if hasattr(best_pipeline, "named_steps"):
                        f.write("Named steps:\n")
                        for step_name, step_obj in best_pipeline.named_steps.items():
                            f.write(f"- {step_name}: {step_obj}\n")

                return artefact_paths

            self._execute_step(
                "save_artefacts",
                _save_core_artefacts,
                enabled=True,
                retries=1,
                artifact_getter=lambda r: r if isinstance(r, list) else [],
            )

            report_path = os.path.join(self.ctx.output_dir, "report.md")
            self._execute_step(
                "write_report",
                lambda: write_markdown_report(
                    out_path=report_path,
                    ctx=self.ctx,
                    fingerprint=fp,
                    dataset_profile=profile,
                    plan=plan_steps,
                    eval_payload=eval_payload,
                    reflection=reflection,
                ),
                enabled="write_report" in plan_steps,
                retries=1,
                artifact_getter=lambda _: [report_path],
            )

            def _update_memory() -> str:
                self.memory.upsert_dataset_record(
                    fp,
                    {
                        "meta_feature_vector": self.memory.build_meta_feature_vector(profile),
                        "last_seen": now_iso(),
                        "target": self.ctx.target,
                        "shape": profile["shape"],
                        "is_classification": profile.get("is_classification", True),
                        "n_numeric": profile.get("n_numeric"),
                        "n_categorical": profile.get("n_categorical"),
                        "n_classes": profile.get("n_classes"),
                        "imbalance_ratio": profile.get("imbalance_ratio"),
                        "total_missing_pct": profile.get("total_missing_pct"),
                        "estimated_ohe_dim": profile.get("estimated_ohe_dim"),
                        "notes": profile.get("notes", []),
                        "encoding_strategy": profile.get("encoding_strategy", {}),
                        "best_model": eval_payload["best_metrics"]["model"],
                        "best_metrics": eval_payload["best_metrics"],
                        "best_model_artifact": eval_payload.get("best_model_artifact"),
                        "best_model_summary_path": eval_payload.get("best_model_summary_path"),
                        "replan_history_length": len(self.state["replan_history"]),
                        "plan": current_plan_payload,
                        "plan_settings": plan_settings,
                        "effective_execution": effective_execution,
                    },
                )

                self.memory.add_note(
                    f"Run {self.ctx.run_id}: best_model={eval_payload['best_metrics']['model']} "
                    f"for target={self.ctx.target} with rows={profile['shape']['rows']}"
                )
                return "memory_updated"

            self._execute_step(
                "update_memory",
                _update_memory,
                enabled=use_memory,
                retries=1,
            )

            self.log("Checking whether replanning is needed...")

            if reflection.get("diminishing_returns", False):
                self.log("Diminishing returns detected; stopping replanning.")
                break

            if not should_replan(reflection):
                self.log("No replanning needed.")
                break

            if self.state["replan_count"] >= self.ctx.max_replans:
                self.log("Replan suggested, but max_replans reached. Stopping.")
                break

            self.state["replan_count"] += 1
            self.log(f"Replanning attempt #{self.state['replan_count']}...")

            new_plan_settings = derive_replan_settings(reflection, plan_settings, profile)
            if new_plan_settings != plan_settings:
                self.log(f"Plan settings updated after reflection: {new_plan_settings}")
            plan_settings = new_plan_settings

            new_plan_steps, profile = apply_replan_strategy(plan_steps, profile, reflection)
            plan_steps = self._dedupe_preserve_order(new_plan_steps)
            structured_steps = self._merge_replanned_structured_steps(structured_steps, plan_steps)

            self.log(f"Updated plan after replanning: {plan_steps}")
            self.log(f"Updated execution settings after replanning: {plan_settings}")

        self.log(f"Done. Outputs saved to: {self.ctx.output_dir}")
        return self.ctx.output_dir