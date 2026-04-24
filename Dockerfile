FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for pdf2image + Pillow
RUN apt-get update && apt-get install -y \
    poppler-utils \
    libsm6 \
    libxext6 \
    libxrender1 \
    libjpeg62-turbo \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app.py modal_worker.py .env.example README.md ./

# Default command: run the MCP server
CMD ["python", "app.py"]
