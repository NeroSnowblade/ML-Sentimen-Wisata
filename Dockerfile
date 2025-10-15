# syntax=docker/dockerfile:1
FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

# expose a default port; most hosts provide $PORT at runtime (Railway, Fly.io, etc.)
ENV PORT=8000
EXPOSE ${PORT}

# Use sh -lc so $PORT is expanded and signals are forwarded correctly.
# The command runs via exec to keep PID 1 behavior for proper signal handling.
CMD ["sh", "-lc", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
