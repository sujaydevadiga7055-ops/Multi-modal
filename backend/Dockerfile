FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-image-fusion.txt ./
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export PIP_CERT=/run/secrets/build_ca; fi; \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1 \
    && pip install --no-cache-dir -r requirements.txt -r requirements-image-fusion.txt
COPY --chown=10001:10001 backend backend
COPY --chown=10001:10001 ml ml
COPY --chown=10001:10001 image_predictor.py audio_predictor.py ./
ENV OMP_NUM_THREADS=2 HF_HOME=/app/cache/huggingface
RUN useradd --create-home --uid 10001 deepshield \
    && mkdir -p /app/var /app/cache/huggingface \
    && chown deepshield /app/var /app/cache/huggingface
USER deepshield
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8010"]
