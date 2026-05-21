"""Validation layer: catch malformed data, missing fields, and bad types
before they reach transformation or the model.

Every record is checked against a small schema. The result is a
``ValidationReport`` that separates clean records from rejected ones and
records *why* each rejection happened — this is what makes defects easy to
isolate and the pipeline reproducible.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Minimal schema for an example "research sample" record.
# field_name -> expected python type(s)
SCHEMA: dict[str, tuple[type, ...]] = {
    "id": (str, int),
    "feature_a": (int, float),
    "feature_b": (int, float),
    "category": (str,),
    "label": (int,),
}

REQUIRED_FIELDS = set(SCHEMA.keys())


@dataclass
class ValidationReport:
    clean: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.clean) + len(self.rejected)

    @property
    def pass_rate(self) -> float:
        return len(self.clean) / self.total if self.total else 0.0

    def summary(self) -> str:
        return (
            f"{len(self.clean)}/{self.total} records passed "
            f"({self.pass_rate:.1%}); {len(self.rejected)} rejected"
        )


def _check_record(record: dict, index: int) -> list[str]:
    """Return a list of human-readable problems for one record (empty == clean)."""
    problems: list[str] = []

    if not isinstance(record, dict):
        return [f"record #{index} is not an object"]

    missing = REQUIRED_FIELDS - record.keys()
    if missing:
        problems.append(f"record #{index} missing fields: {sorted(missing)}")

    for field_name, expected_types in SCHEMA.items():
        if field_name not in record:
            continue
        value = record[field_name]
        if value is None:
            problems.append(f"record #{index} field '{field_name}' is null")
        elif not isinstance(value, expected_types):
            problems.append(
                f"record #{index} field '{field_name}' has type "
                f"{type(value).__name__}, expected {expected_types[0].__name__}"
            )
    return problems


def validate(records: list[dict]) -> ValidationReport:
    report = ValidationReport()
    for i, record in enumerate(records):
        problems = _check_record(record, i)
        if problems:
            report.rejected.append(record if isinstance(record, dict) else {"raw": record})
            report.errors.extend(problems)
        else:
            report.clean.append(record)

    logger.info("Validation complete: %s", report.summary())
    for err in report.errors:
        logger.debug("validation error: %s", err)
    return report
