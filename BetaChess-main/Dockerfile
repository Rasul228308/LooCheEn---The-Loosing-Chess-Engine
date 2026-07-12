FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e ".[onnx]"

COPY . .

# Download Fairy-Stockfish engine (optional — provide via volume mount if preferred)
# RUN python tools/download_engine.py

VOLUME ["/app/datasets", "/app/model_data", "/app/eval_pgns"]

CMD ["python", "pipeline.py"]
