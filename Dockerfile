# API image (CPU). Build: docker build -t text2sql-api .
# Run:  docker run -p 8000:8000 -v /path/to/models:/models -e MODEL_PATH=/models/model.gguf text2sql-api
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements/serve.txt requirements.txt
RUN grep -v '^gradio' requirements.txt > api.txt && pip install --no-cache-dir -r api.txt
COPY src ./src

RUN useradd --create-home --uid 10001 app
USER app
ENV PYTHONPATH=/srv/src PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "text2sql.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
