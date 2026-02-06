FROM python:3.11-slim

# ===============================
# Environment
# ===============================
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app  

WORKDIR /app

# ===============================
# System dependencies
# ===============================
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
        build-essential \
        wget \
    && rm -rf /var/lib/apt/lists/*

# ===============================
# Python dependencies
# ===============================
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ===============================
# Copy application (encrypted)
# ===============================
COPY . .

# (runtime already included in project root)
# /app/pyarmor_runtime_000000 ✔

# ===============================
# Create output dirs
# ===============================
RUN mkdir -p \
    ./lnpr_outputs/cropped_plates \
    ./lnpr_outputs/cropped_vehicles

# ===============================
# Start app
# ===============================
CMD ["python", "main.py"]
