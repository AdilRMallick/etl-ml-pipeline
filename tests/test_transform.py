"""Tests for transformation reproducibility and the end-to-end run."""
from etl.transform import fit, apply, fit_transform
from pipeline import run


RECORDS = [
    {"id": 1, "feature_a": 1.0, "feature_b": 10.0, "category": "a", "label": 0},
    {"id": 2, "feature_a": 3.0, "feature_b": 30.0, "category": "b", "label": 1},
    {"id": 3, "feature_a": 5.0, "feature_b": 50.0, "category": "a", "label": 1},
]


def test_one_hot_encoding_width():
    X, y, t = fit_transform(RECORDS)
    # 2 numeric features + 2 categories
    assert len(X[0]) == 4
    assert t.feature_names() == ["feature_a", "feature_b", "category=a", "category=b"]
    assert y == [0, 1, 1]


def test_transform_is_reproducible():
    t = fit(RECORDS)
    X1, _ = apply(RECORDS, t)
    X2, _ = apply(RECORDS, t)
    assert X1 == X2  # same fitted params -> identical output


def test_scaling_centers_features():
    X, _, _ = fit_transform(RECORDS)
    col0 = [row[0] for row in X]
    assert abs(sum(col0)) < 1e-9  # standardized -> mean ~ 0


def test_end_to_end_run_on_sample(tmp_path):
    import json
    p = tmp_path / "recs.json"
    p.write_text(json.dumps(RECORDS * 4))
    result = run(str(p), epochs=2, fail_under=0.5)
    assert result["records_clean"] == 12
    assert "train_accuracy" in result
    assert result["validation_pass_rate"] == 1.0
