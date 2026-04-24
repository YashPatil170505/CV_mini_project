# ─── Base image ──────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ─── Working directory ────────────────────────────────────────────────────────
WORKDIR /app

# ─── System dependencies (OpenCV needs libGL) ─────────────────────────────────
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# ─── Python dependencies ──────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Copy application code ───────────────────────────────────────────────────
COPY . .

# ─── Expose Flask port ────────────────────────────────────────────────────────
EXPOSE 5000

# ─── Run with Gunicorn (production WSGI server) ───────────────────────────────
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "run:app"]
