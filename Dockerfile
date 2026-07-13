FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first to keep the image small and offline-friendly.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY . /app
RUN pip install --no-cache-dir -e ".[dev]"

CMD ["segunet", "--epochs", "12", "--overlay", "/app/overlay.png"]
