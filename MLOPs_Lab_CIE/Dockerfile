FROM python:3.12-slim

WORKDIR /app

# Upgrade pip first
RUN python -m pip install --upgrade pip

# Install dependencies
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY data/    ./data/
COPY models/  ./models/
COPY src/     ./src/
COPY results/ ./results/

# CLI entry point
ENTRYPOINT ["python", "src/predict_cli.py"]
