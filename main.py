import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiment import METRICS, ExperimentConfig, run_experiment
from models import MODEL_FACTORIES


def save_report(report: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(report + "\n")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description="Run an Iris classification experiment.")
    parser.add_argument("--model", choices=MODEL_FACTORIES, default=defaults.model)
    parser.add_argument("--metric", choices=METRICS, default=defaults.metric)
    parser.add_argument("--test-size", type=float, default=defaults.test_size)
    parser.add_argument("--random-state", type=int, default=defaults.random_state)
    parser.add_argument("--output", type=Path, default=Path("artifacts/result.json"))
    args = parser.parse_args(argv)
    try:
        config = ExperimentConfig(
            model=args.model,
            metric=args.metric,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        result = run_experiment(config)
        report = json.dumps(asdict(result), indent=2, allow_nan=False)
        save_report(report, args.output)
    except (ValueError, OSError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1

    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
