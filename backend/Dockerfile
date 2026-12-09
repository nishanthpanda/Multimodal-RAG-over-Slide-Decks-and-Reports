FROM python:3.13-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils libmagic1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-staging.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements-staging.txt -c constraints.txt
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/data /home/appuser/.cache && chown -R appuser:appuser /app/data /home/appuser/.cache
COPY app ./app
USER appuser
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
