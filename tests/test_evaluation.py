from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

from tools.evaluation import evaluate_best, write_markdown_report


def test_evaluate_best_returns_report_and_confusion_matrix(tmp_path):
    y_test = pd.Series([0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])

    training_payload = {
        "best": {
            "metrics": {
                "model": "LogisticRegression",
                "accuracy": 0.8,
                "balanced_accuracy": 0.8,
                "f1_macro": 0.8,
                "precision_macro": 0.8,
                "recall_macro": 0.8,
            },
            "y_test": y_test,
            "y_pred": y_pred,
        },
        "all_metrics": [
            {
                "model": "LogisticRegression",
                "accuracy": 0.8,
                "balanced_accuracy": 0.8,
                "f1_macro": 0.8,
                "precision_macro": 0.8,
                "recall_macro": 0.8,
            }
        ],
    }

    result = evaluate_best(training_payload, output_dir=str(tmp_path))

    assert "best_metrics" in result
    assert "all_metrics" in result
    assert "classification_report" in result
    assert "classification_report_dict" in result
    assert "confusion_matrix" in result
    assert "confusion_matrix_path" in result

    assert isinstance(result["classification_report_dict"], dict)
    assert isinstance(result["confusion_matrix"], list)
    assert Path(result["confusion_matrix_path"]).exists()


def test_write_markdown_report_creates_file_and_includes_bootstrap(tmp_path):
    out_path = tmp_path / "report.md"

    ctx = SimpleNamespace(
        run_id="run_001",
        started_at="2026-04-17T00:00:00Z",
        data_path="data/example.csv",
        target="label",
    )

    dataset_profile = {
        "shape": {"rows": 100, "cols": 5},
        "is_classification": True,
        "imbalance_ratio": 2.0,
        "feature_types": {
            "numeric": ["x1", "x2"],
            "categorical": ["cat1"],
        },
        "notes": ["Example note"],
    }

    plan = [
        "profile_dataset",
        "build_preprocessor",
        "train_models",
        "evaluate",
        "reflect",
        "write_report",
    ]

    eval_payload = {
        "best_metrics": {
            "model": "RandomForest",
            "accuracy": 0.91,
            "balanced_accuracy": 0.89,
            "f1_macro": 0.88,
            "precision_macro": 0.87,
            "recall_macro": 0.89,
            "bootstrap_balanced_accuracy": {
                "available": True,
                "mean": 0.89,
                "std": 0.03,
                "standard_error": 0.01,
                "ci_low": 0.85,
                "ci_high": 0.93,
            },
            "bootstrap_f1_macro": {
                "available": True,
                "mean": 0.88,
                "std": 0.02,
                "standard_error": 0.01,
                "ci_low": 0.84,
                "ci_high": 0.91,
            },
        },
        "all_metrics": [
            {
                "model": "RandomForest",
                "accuracy": 0.91,
                "balanced_accuracy": 0.89,
                "f1_macro": 0.88,
            }
        ],
        "confusion_matrix_path": str(tmp_path / "confusion_matrix.png"),
    }

    reflection = {
        "suggestions": [
            "The top model is stable.",
            "No major issues were found.",
        ]
    }

    Path(eval_payload["confusion_matrix_path"]).write_text("dummy", encoding="utf-8")

    write_markdown_report(
        out_path=str(out_path),
        ctx=ctx,
        fingerprint="fp_test_123",
        dataset_profile=dataset_profile,
        plan=plan,
        eval_payload=eval_payload,
        reflection=reflection,
    )

    assert out_path.exists()

    text = out_path.read_text(encoding="utf-8")

    assert "Agentic Data Scientist Report" in text
    assert "RandomForest" in text
    assert "Balanced Accuracy 95% Bootstrap CI" in text
    assert "F1 Macro 95% Bootstrap CI" in text
    assert "Example note" in text