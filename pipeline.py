"""End-to-end pipeline orchestrator.

    ingest -> validate -> transform -> train -> report

Run it:
    python pipeline.py --input data/sample_records.json --epochs 5
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from etl import ingest_path, validate, fit_transform
from ml import train


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def run(input_path: str, epochs: int, fail_under: float) -> dict:
    raw = ingest_path(input_path)

    report = validate(raw)
    if report.pass_rate < fail_under:
        raise SystemExit(
            f"Validation pass rate {report.pass_rate:.1%} below "
            f"threshold {fail_under:.1%}. Aborting.\n"
            + "\n".join(f"  - {e}" for e in report.errors[:10])
        )

    X, y, transform = fit_transform(report.clean)
    _, metrics = train(X, y, epochs=epochs)

    result = {
        "records_ingested": report.total,
        "records_clean": len(report.clean),
        "records_rejected": len(report.rejected),
        "validation_pass_rate": round(report.pass_rate, 4),
        "feature_names": transform.feature_names(),
        **metrics,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scalable ETL & ML pipeline")
    parser.add_argument("--input", default="data/sample_records.json",
                        help="JSON / JSONL file or directory of records")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fail-under", type=float, default=0.5,
                        help="Minimum validation pass rate to proceed (0-1)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)

    if not Path(args.input).exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 2

    result = run(args.input, args.epochs, args.fail_under)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
