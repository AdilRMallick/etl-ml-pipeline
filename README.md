# Scalable ETL & Machine Learning Pipeline

A small but production-shaped data pipeline that ingests raw JSON records,
validates them, transforms them into structured training features, and trains
a prototype machine-learning model. Built to let a researcher go from raw data
to a model signal quickly, with reproducibility and defect isolation baked in.

**Stack:** Python · TensorFlow · JSON · Docker · Git

## What it does

```
ingest  ->  validate  ->  transform  ->  train  ->  report
(JSON)      (schema      (scale +       (Keras /
            checks)      one-hot)       baseline)
```

- **Ingest** (`etl/ingest.py`) — reads a JSON array file, a `.jsonl` file, or a
  directory of them. Malformed JSONL lines are skipped and logged, not fatal.
- **Validate** (`etl/validate.py`) — checks every record against a schema for
  **missing fields, null values, and wrong types**, then returns a report that
  separates clean from rejected records and lists *why* each was rejected.
- **Transform** (`etl/transform.py`) — standard-scales numeric features and
  one-hot encodes categoricals. The fitted parameters are returned so the exact
  transform can be replayed → reproducible.
- **Train** (`ml/model.py`) — trains a small Keras model when TensorFlow is
  installed, and falls back to a dependency-free baseline otherwise (keeps CI
  fast and the project runnable anywhere). Runs a model-input consistency check
  first (shape, width, numeric values).

## Quick start

```bash
# 1. (optional) create a virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt        # installs TensorFlow + pytest
# or just `pip install pytest` to run with the baseline model

# 3. run the pipeline on the bundled sample data
python pipeline.py --input data/sample_records.json --epochs 5
```

Example output (the sample data ships with 2 deliberately broken records so you
can see validation working):

```json
{
  "records_ingested": 12,
  "records_clean": 10,
  "records_rejected": 2,
  "validation_pass_rate": 0.8333,
  "backend": "tensorflow",
  "train_accuracy": 0.95
}
```

### CLI options

| Flag           | Default                     | Meaning                                   |
| -------------- | --------------------------- | ----------------------------------------- |
| `--input`      | `data/sample_records.json`  | JSON/JSONL file or directory of records   |
| `--epochs`     | `5`                         | Training epochs                           |
| `--fail-under` | `0.5`                       | Abort if validation pass rate is below it |
| `--verbose`    | off                         | Debug-level logs                          |

## Tests

```bash
pytest -q
```

Covers validation (missing/null/wrong-type/non-object), transform
reproducibility and scaling, and an end-to-end pipeline run.

## Docker

```bash
docker build -t etl-ml-pipeline .
docker run --rm etl-ml-pipeline                       # uses sample data
docker run --rm -v "$PWD/data:/app/data" etl-ml-pipeline --input data/sample_records.json
# or:
docker compose up --build
```

## CI/CD

`.github/workflows/ci.yml` runs the test suite on Python 3.10/3.11, smoke-tests
the pipeline end to end, and builds the Docker image on every push and PR.

## Project layout

```
etl-ml-pipeline/
├── etl/                # ingest, validate, transform
├── ml/                 # prototype model
├── tests/              # pytest suite
├── data/               # sample_records.json
├── pipeline.py         # orchestrator CLI
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .github/workflows/ci.yml
```

## Bring your own data

Records must be JSON objects with these fields:

```json
{"id": "r1", "feature_a": 1.2, "feature_b": 3.4, "category": "alpha", "label": 0}
```

Edit `SCHEMA` in `etl/validate.py` and `NUMERIC_FEATURES` in
`etl/transform.py` to match your own dataset.
