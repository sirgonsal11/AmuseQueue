# One image for the web app and the retraining job.
FROM python:3.14-slim

# LightGBM needs this system library.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so editing code does not reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/amusequeue ./src/amusequeue
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1

# Do not run as root.
RUN useradd --create-home --uid 1000 app \
    && mkdir /data \
    && chown app /data
USER app

EXPOSE 8000
CMD ["uvicorn", "amusequeue.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
