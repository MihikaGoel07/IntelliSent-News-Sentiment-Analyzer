# Base Image
FROM python:3.12-slim

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

# Copy complete project
COPY . .

# Create required folders
RUN mkdir -p logs models

# Train model during image build (creates model.pkl & vectorizer.pkl)
RUN python train_model.py

# Expose Flask port
EXPOSE 8000

# Start Flask application
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "main:app"]