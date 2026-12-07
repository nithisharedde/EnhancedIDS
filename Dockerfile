
FROM python:3.11-slim

RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    IDS_ARTIFACTS=/home/user/app/ids_artifacts \
    IDS_ALLOWED_ORIGINS="" \
    IDS_MAX_CONCURRENT=2

WORKDIR /home/user/app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=user ids_artifacts ./ids_artifacts
COPY --chown=user backend ./backend
COPY --chown=user frontend ./frontend

RUN chown user:user /home/user/app

USER user

WORKDIR /home/user/app/backend

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
