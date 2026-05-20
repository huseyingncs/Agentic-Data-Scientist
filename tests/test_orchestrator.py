import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentic_data_scientist import AgenticDataScientist

def test_normalize_plan_payload_with_structured_steps():
    agent = AgenticDataScientist(verbose=False)

    raw_plan = {
        "steps": [
            {"name": "profile_dataset", "reason": "always first", "enabled": True},
            {"name": "build_preprocessor", "reason": "prepare features", "enabled": True},
            {"name": "select_models", "reason": "choose candidates", "enabled": True},
            {"name": "train_models", "reason": "fit models", "enabled": True},
            {"name": "evaluate", "reason": "score results", "enabled": True},
            {"name": "reflect", "reason": "analyze outcomes", "enabled": True},
            {"name": "write_report", "reason": "save summary", "enabled": True},
        ],
        "settings": {
            "use_smote": True,
            "threshold_tuning": True,
            "cv_folds": 5,
        },
    }

    plan = agent._normalize_plan_payload(raw_plan)

    assert isinstance(plan, dict)
    assert "steps" in plan
    assert "settings" in plan
    assert "summary" in plan

    assert plan["settings"]["use_smote"] is True
    assert "profile_dataset" in plan["summary"]
    assert "train_models" in plan["summary"]
    assert "write_report" in plan["summary"]


def test_normalize_plan_payload_injects_missing_core_steps():
    agent = AgenticDataScientist(verbose=False)

    raw_plan = {
        "steps": [
            {"name": "profile_dataset", "reason": "start", "enabled": True},
            {"name": "select_models", "reason": "choose", "enabled": True},
        ],
        "settings": {},
    }

    plan = agent._normalize_plan_payload(raw_plan)

    summary = plan["summary"]

    assert "profile_dataset" in summary
    assert "build_preprocessor" in summary
    assert "select_models" in summary
    assert "train_models" in summary
    assert "evaluate" in summary
    assert "reflect" in summary
    assert "write_report" in summary


def test_merge_replanned_structured_steps_preserves_existing_reasons():
    agent = AgenticDataScientist(verbose=False)

    old_structured_steps = [
        {"name": "profile_dataset", "reason": "always first", "enabled": True},
        {"name": "build_preprocessor", "reason": "prepare features", "enabled": True},
        {"name": "select_models", "reason": "choose candidates", "enabled": True},
        {"name": "train_models", "reason": "fit models", "enabled": True},
        {"name": "evaluate", "reason": "score results", "enabled": True},
        {"name": "reflect", "reason": "analyze outcomes", "enabled": True},
        {"name": "write_report", "reason": "save summary", "enabled": True},
    ]

    new_plan_steps = [
        "profile_dataset",
        "build_preprocessor",
        "select_models",
        "replan_enable_imbalance_controls",
        "train_models",
        "evaluate",
        "reflect",
        "write_report",
    ]

    merged = agent._merge_replanned_structured_steps(old_structured_steps, new_plan_steps)

    merged_map = {step["name"]: step for step in merged}

    assert merged_map["profile_dataset"]["reason"] == "always first"
    assert merged_map["train_models"]["reason"] == "fit models"
    assert merged_map["replan_enable_imbalance_controls"]["enabled"] is True
    assert merged_map["replan_enable_imbalance_controls"]["reason"] == "Added after reflection-driven replanning."