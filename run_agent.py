import argparse
from agentic_data_scientist import AgenticDataScientist


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline Agentic Data Scientist.")

    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    parser.add_argument("--target", required=True, help="Target column name or 'auto'")
    parser.add_argument("--output_root", default="outputs", help="Outputs folder")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split fraction")
    parser.add_argument("--max_replans", type=int, default=1, help="Max replans (simple loop)")
    parser.add_argument("--quiet", action="store_true", help="Reduce logs")

    # Default behavior:
    # None for threshold/smote/tuning means "let planner decide"
    # True for memory/CV means enabled unless explicitly disabled
    parser.set_defaults(
        threshold_tuning=None,
        use_smote=None,
        use_tuning=None,
        use_memory=True,
        use_cv=True,
    )

    # Threshold tuning flags
    parser.add_argument(
        "--enable_threshold_tuning",
        dest="threshold_tuning",
        action="store_true",
        help="Force-enable threshold tuning",
    )
    parser.add_argument(
        "--disable_threshold_tuning",
        dest="threshold_tuning",
        action="store_false",
        help="Force-disable threshold tuning",
    )

    # SMOTE flags
    parser.add_argument(
        "--enable_smote",
        dest="use_smote",
        action="store_true",
        help="Force-enable SMOTE",
    )
    parser.add_argument(
        "--disable_smote",
        dest="use_smote",
        action="store_false",
        help="Force-disable SMOTE",
    )

    # Hyperparameter tuning flags
    parser.add_argument(
        "--enable_tuning",
        dest="use_tuning",
        action="store_true",
        help="Force-enable lightweight hyperparameter tuning",
    )
    parser.add_argument(
        "--disable_tuning",
        dest="use_tuning",
        action="store_false",
        help="Force-disable lightweight hyperparameter tuning",
    )

    # Memory flags
    parser.add_argument(
        "--enable_memory",
        dest="use_memory",
        action="store_true",
        help="Enable memory lookup and memory updates",
    )
    parser.add_argument(
        "--disable_memory",
        dest="use_memory",
        action="store_false",
        help="Disable memory lookup and memory updates",
    )

    # CV flags
    parser.add_argument(
        "--enable_cv",
        dest="use_cv",
        action="store_true",
        help="Enable cross-validation",
    )
    parser.add_argument(
        "--disable_cv",
        dest="use_cv",
        action="store_false",
        help="Disable cross-validation",
    )

    args = parser.parse_args()

    agent = AgenticDataScientist(verbose=not args.quiet)
    out_dir = agent.run(
        data_path=args.data,
        target=args.target,
        output_root=args.output_root,
        seed=args.seed,
        test_size=args.test_size,
        max_replans=args.max_replans,
        threshold_tuning=args.threshold_tuning,
        use_smote=args.use_smote,
        use_tuning=args.use_tuning,
        use_memory=args.use_memory,
        use_cv=args.use_cv,
    )
    print(out_dir)


if __name__ == "__main__":
    main()