"""Run the pinned TinyBERT/SST-2 trained-model benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lutc.trained_benchmark import BenchmarkSpec, run_accuracy_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/measurements/tinybert-sst2-accuracy.json"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--calibration-examples", type=int, default=128)
    arguments = parser.parse_args()
    spec = BenchmarkSpec(
        batch_size=arguments.batch_size,
        calibration_examples=arguments.calibration_examples,
    )
    result = run_accuracy_benchmark(spec)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
