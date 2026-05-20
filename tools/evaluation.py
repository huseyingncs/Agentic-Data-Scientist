import os
import json
import math
from typing import Any, Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_json_safe(v) for v in sorted(obj, key=str)]
    if hasattr(obj, "item"):
        try:
            return _json_safe(obj.item())
        except Exception:
            pass
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    return obj


def save_json(path: str, payload: Any) -> None:
    safe_payload = _json_safe(payload)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(safe_payload, f, indent=2, ensure_ascii=False, allow_nan=False)


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], out_path: str, title: str) -> None:
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=45, ha="right")
    plt.yticks(ticks, labels)

    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()


def evaluate_best(training_payload: Dict[str, Any], output_dir: str) -> Dict[str, Any]:
    best = training_payload["best"]
    all_metrics = training_payload["all_metrics"]

    y_test = best["y_test"]
    y_pred = best["y_pred"]

    labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, [str(l) for l in labels], cm_path, title="Confusion Matrix")

    report_text = classification_report(y_test, y_pred, zero_division=0)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return {
        "best_metrics": _json_safe(best["metrics"]),
        "all_metrics": _json_safe(all_metrics),
        "confusion_matrix_path": cm_path,
        "confusion_matrix": _json_safe(cm.tolist()),
        "classification_report": report_text,
        "classification_report_dict": _json_safe(report_dict),
    }


def write_markdown_report(
    out_path: str,
    ctx: Any,
    fingerprint: str,
    dataset_profile: Dict[str, Any],
    plan: List[str],
    eval_payload: Dict[str, Any],
    reflection: Dict[str, Any],
) -> None:
    safe_profile = _json_safe(dataset_profile)
    safe_eval_payload = _json_safe(eval_payload)
    safe_reflection = _json_safe(reflection)

    best = safe_eval_payload["best_metrics"]

    def short_list(xs: List[str], n: int = 12) -> str:
        xs = [str(x) for x in xs]
        return ", ".join(xs[:n]) + (" ..." if len(xs) > n else "")

    run_id = getattr(ctx, "run_id", "N/A")
    started_at = getattr(ctx, "started_at", "N/A")
    data_path = getattr(ctx, "data_path", "N/A")
    target = getattr(ctx, "target", "N/A")

    numeric = safe_profile.get("feature_types", {}).get("numeric", [])
    categorical = safe_profile.get("feature_types", {}).get("categorical", [])
    notes = safe_profile.get("notes", [])

    ba_boot = best.get("bootstrap_balanced_accuracy", {}) or {}
    f1_boot = best.get("bootstrap_f1_macro", {}) or {}

    ba_boot_md = ""
    if ba_boot.get("available") and ba_boot.get("ci_low") is not None and ba_boot.get("ci_high") is not None:
        ba_boot_md = (
            f"- Balanced Accuracy 95% Bootstrap CI: "
            f"**[{ba_boot['ci_low']:.3f}, {ba_boot['ci_high']:.3f}]** "
            f"(SE={ba_boot.get('standard_error', 0.0):.3f})\n"
        )

    f1_boot_md = ""
    if f1_boot.get("available") and f1_boot.get("ci_low") is not None and f1_boot.get("ci_high") is not None:
        f1_boot_md = (
            f"- F1 Macro 95% Bootstrap CI: "
            f"**[{f1_boot['ci_low']:.3f}, {f1_boot['ci_high']:.3f}]** "
            f"(SE={f1_boot.get('standard_error', 0.0):.3f})\n"
        )

    plan_lines = "\n".join([f"- {str(t)}" for t in plan]) if plan else "- (none)"
    note_lines = "\n".join([f"- {str(n)}" for n in notes]) if notes else "- (none)"
    issue_lines = "\n".join([f"- {str(x)}" for x in safe_reflection.get("issues", [])]) or "- (none)"
    suggestion_lines = "\n".join([f"- {str(x)}" for x in safe_reflection.get("suggestions", [])]) or "- (none)"

    all_metrics_json = json.dumps(
        safe_eval_payload.get("all_metrics", []),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    reflection_json = json.dumps(
        safe_reflection,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    classification_report_text = safe_eval_payload.get("classification_report", "")

    md = f"""# Agentic Data Scientist Report

**Run ID:** `{run_id}`  
**Started (UTC):** {started_at}  
**Dataset:** `{data_path}`  
**Target:** `{target}`  
**Fingerprint:** `{fingerprint}`  

## Dataset Profile
- Rows: **{safe_profile["shape"]["rows"]}**
- Columns: **{safe_profile["shape"]["cols"]}**
- Classification: **{safe_profile.get("is_classification")}**
- Imbalance ratio: **{safe_profile.get("imbalance_ratio")}**

**Feature Types**
- Numeric ({len(numeric)}): {short_list(numeric)}
- Categorical ({len(categorical)}): {short_list(categorical)}

**Notes**
{note_lines}

## Plan
{plan_lines}

## Results (Best Model)
**Model:** `{best.get("model")}`

- Accuracy: **{float(best.get("accuracy", 0.0)):.3f}**
- Balanced accuracy: **{float(best.get("balanced_accuracy", 0.0)):.3f}**
- Macro F1: **{float(best.get("f1_macro", 0.0)):.3f}**
- Macro Precision: **{float(best.get("precision_macro", 0.0)):.3f}**
- Macro Recall: **{float(best.get("recall_macro", 0.0)):.3f}**
- Threshold tuned: **{best.get("threshold_tuned")}**
- Threshold used: **{best.get("threshold_used")}**
- SMOTE used: **{best.get("smote_used")}**
- Hyperparameter tuning used: **{best.get("tuning_used")}**

{ba_boot_md}{f1_boot_md}

## Reflection Summary
**Status:** `{safe_reflection.get("status", "unknown")}`  
**Replan recommended:** `{safe_reflection.get("replan_recommended")}`  
**Improvement from previous iteration:** `{safe_reflection.get("improvement_from_previous_iter")}`  
**Diminishing returns:** `{safe_reflection.get("diminishing_returns")}`  

**Issues**
{issue_lines}

**Suggestions**
{suggestion_lines}

## Classification Report
~~~text
{classification_report_text}
~~~

## All Candidate Metrics
~~~json
{all_metrics_json}
~~~

## Reflection Payload
~~~json
{reflection_json}
~~~
"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)