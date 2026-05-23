FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies for OpenCV and general build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model weights
COPY main.py .
COPY best_model_weights.h5 .

# Hugging Face Spaces requires port 7860
EXPOSE 7860

# Run the FastAPI app with uvicorn on port 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
