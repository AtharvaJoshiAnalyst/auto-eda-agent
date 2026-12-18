FROM python:3.12-slim

# Smaller, more predictable Python: no .pyc files, logs appear immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# A pinned uv, so the image builds the same way every time
RUN pip install --no-cache-dir uv==0.11.32

# Hugging Face Spaces run the container as user ID 1000; create that user explicitly
# so the image behaves the same everywhere (on your Mac too) and never runs as root
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# Dependencies first (cached between builds), installed as root and read-only for the app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache

# The application code, also owned by root: the running app cannot modify itself
COPY app ./app
COPY core ./core
COPY agent ./agent
COPY .streamlit ./.streamlit

ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/home/appuser

# Everything from here on runs as the unprivileged user
USER appuser

EXPOSE 7860

# Lets Docker (and anyone running the image) see whether the app is actually responding
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health', timeout=4)"

CMD ["python", "-m", "streamlit", "run", "app/main.py", "--server.port=7860", "--server.address=0.0.0.0"]
