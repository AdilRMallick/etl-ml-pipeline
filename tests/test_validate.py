"""Tests for the validation layer — malformed data, missing fields, bad types."""
from etl.validate import validate


def _good(**overrides):
    base = {"id": "x", "feature_a": 1.0, "feature_b": 2.0,
            "category": "alpha", "label": 0}
    base.update(overrides)
    return base


def test_all_clean_records_pass():
    report = validate([_good(id="a"), _good(id="b", label=1)])
    assert len(report.clean) == 2
    assert report.rejected == []
    assert report.pass_rate == 1.0


def test_missing_field_is_rejected():
    bad = _good()
    del bad["feature_a"]
    report = validate([bad])
    assert len(report.rejected) == 1
    assert any("missing fields" in e for e in report.errors)


def test_wrong_type_is_rejected():
    report = validate([_good(feature_a="not-a-number")])
    assert len(report.rejected) == 1
    assert any("expected int" in e for e in report.errors)


def test_null_value_is_rejected():
    report = validate([_good(label=None)])
    assert len(report.rejected) == 1
    assert any("is null" in e for e in report.errors)


def test_non_object_record_is_rejected():
    report = validate([_good(), "i am not an object"])
    assert len(report.clean) == 1
    assert len(report.rejected) == 1


def test_summary_and_pass_rate_mixed():
    report = validate([_good(), _good(feature_b=None)])
    assert report.total == 2
    assert report.pass_rate == 0.5
    assert "1/2" in report.summary()
