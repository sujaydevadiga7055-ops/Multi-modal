FROM node:24-bookworm-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/build_ca; fi; \
    npm ci
COPY frontend/ ./
ENV DEEPSHIELD_API=http://127.0.0.1:8010 NEXT_TELEMETRY_DISABLED=1
RUN npm run build && npm prune --omit=dev

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV DEEPSHIELD_API=http://127.0.0.1:8010 \
    DEEPSHIELD_IMAGE_MODEL=clip-binary \
    DEEPSHIELD_VIDEO_MODEL=dinov2 \
    DEEPSHIELD_AUDIO_MODEL=lfcc \
    HF_HOME=/app/cache/huggingface \
    OMP_NUM_THREADS=2 \
    NEXT_TELEMETRY_DISABLED=1 \
    NODE_ENV=production

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-image-fusion.txt ./
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export PIP_CERT=/run/secrets/build_ca; fi; \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1 \
    && pip install --no-cache-dir -r requirements.txt -r requirements-image-fusion.txt
COPY backend/ backend/
COPY ml/ ml/
COPY image_predictor.py audio_predictor.py ./
COPY scripts/start.mjs scripts/install_audio_lfcc.py scripts/install_video_dinov2.py scripts/install_image_binary.py scripts/
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export SSL_CERT_FILE=/run/secrets/build_ca; fi; \
    python scripts/install_image_binary.py \
    && python scripts/install_video_dinov2.py \
    && python scripts/install_audio_lfcc.py \
    && python -c "import torch; from huggingface_hub import snapshot_download; state = torch.load('models/video_dinov2/final.pth', map_location='cpu', weights_only=True); snapshot_download(state['encoder'], revision=state.get('encoder_revision'), allow_patterns=['config.json', 'model.safetensors'], local_dir='models/video_dinov2/encoder')" \
    && useradd --create-home --uid 10001 deepshield \
    && mkdir -p /app/var "$HF_HOME" \
    && chown -R deepshield /app/var /app/cache

COPY --from=frontend-build /usr/local/bin/node /usr/local/bin/node
COPY --from=frontend-build /app/frontend /app/frontend
USER deepshield
EXPOSE 10000
CMD ["node", "scripts/start.mjs", "--production"]
