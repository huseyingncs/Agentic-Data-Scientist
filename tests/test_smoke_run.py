import json
import os

from agentic_data_scientist import AgenticDataScientist


def test_smoke_run_generates_expected_outputs(tmp_path):
    data_path = "data/example_dataset.csv"

    agent = AgenticDataScientist(verbose=False)
    out_dir = agent.run(
        data_path=data_path,
        target="auto",
        output_root=str(tmp_path),
        max_replans=1,
        use_memory=False,
        use_cv=False,
    )

    expected = [
        "eda_summary.json",
        "plan.json",
        "metrics.json",
        "reflection.json",
        "execution_trace.json",
        "replan_history.json",
        "report.md",
        "run.log",
        "best_model.joblib",
        "best_model_summary.txt",
        "confusion_matrix.png",
    ]

    missing = [f for f in expected if not os.path.exists(os.path.join(out_dir, f))]
    assert missing == []


def test_smoke_run_writes_replan_history_with_expected_structure(tmp_path):
    data_path = "data/example_dataset.csv"

    agent = AgenticDataScientist(verbose=False)
    out_dir = agent.run(
        data_path=data_path,
        target="auto",
        output_root=str(tmp_path),
        max_replans=1,
        use_memory=False,
        use_cv=False,
    )

    history_path = os.path.join(out_dir, "replan_history.json")
    assert os.path.exists(history_path)

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    assert isinstance(history, list)
    assert len(history) >= 1

    first = history[0]
    assert "iteration" in first
    assert "plan_summary" in first
    assert "plan_settings" in first
    assert "effective_execution" in first
    assert "best_model" in first
    assert "balanced_accuracy" in first
    assert "issues" in first
    assert "suggestions" in first
    assert "replan_recommended" in first


def test_smoke_run_execution_trace_contains_core_steps(tmp_path):
    data_path = "data/example_dataset.csv"

    agent = AgenticDataScientist(verbose=False)
    out_dir = agent.run(
        data_path=data_path,
        target="auto",
        output_root=str(tmp_path),
        max_replans=1,
        use_memory=False,
        use_cv=False,
    )

    trace_path = os.path.join(out_dir, "execution_trace.json")
    assert os.path.exists(trace_path)

    with open(trace_path, "r", encoding="utf-8") as f:
        trace = json.load(f)

    assert "steps" in trace
    assert isinstance(trace["steps"], list)
    assert len(trace["steps"]) > 0

    step_names = [entry["step"] for entry in trace["steps"]]

    assert "load_data" in step_names
    assert "profile_dataset" in step_names
    assert "create_plan" in step_names
    assert "train_models" in step_names
    assert "evaluate" in step_names
    assert "save_artefacts" in step_names