# Enhanced IDS - FastAPI + frontend in one container (port 7860)
FROM python:3.11-slim

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    IDS_ARTIFACTS=/home/user/app/artifacts \
    IDS_ALLOWED_ORIGINS="" \
    IDS_MAX_CONCURRENT=2

WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN python -m pip install --user --no-cache-dir --upgrade pip && \
    python -m pip install --user --no-cache-dir --default-timeout=1000 --retries 10 -r requirements.txt

# If your artifacts folder is backend/artifacts, change the line below to:
#   COPY --chown=user backend/artifacts ./artifacts
COPY --chown=user artifacts ./artifacts
COPY --chown=user backend ./backend
COPY --chown=user frontend ./frontend

WORKDIR $HOME/app/backend
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
