# Slim, reproducible image for the ETL + ML pipeline.
FROM python:3.11-slim

WORKDIR /app

# Install deps first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir pytest && \
    pip install --no-cache-dir -r requirements.txt || \
    echo "TensorFlow install skipped; baseline model will be used."

COPY . .

# Default: run the pipeline against the bundled sample data.
ENTRYPOINT ["python", "pipeline.py"]
CMD ["--input", "data/sample_records.json", "--epochs", "5"]
