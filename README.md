# DeepShield

DeepShield is a local media-forensics workspace with a Next.js frontend and a FastAPI backend. It processes uploads on the machine running the API and keeps result metadata in SQLite. Scores are probabilistic evidence and may be inconclusive.

## Current model coverage

| Modality | Checkpoint | Status in this revision |
| --- | --- | --- |
| Image | Three-class ResNet18 | Inference and training code are present. The original trained checkpoint is missing, so image analysis stays disabled until one is installed. |
| Audio | AASIST and the official ASVspoof5 AASIST variant | Both upstream speech checkpoints ran on CPU. Accuracy was 50% for each in a ten-clip WaveFake pilot. |
| Video | DeepfakeBench MesoInception4 | The published face-forgery model ran on CPU through the API. Video without usable frontal faces returns inconclusive. General synthetic video remains unvalidated. |

The project has **no verified 90% accuracy result** for any modality. Changes in generator, speaker, face visibility, or encoding can change scores substantially. See the [audit, model cards and performance report](docs/forensics.md).

## Run locally

The one-command launcher enables local email and password accounts with private history. For optional Google sign-in or SMS verification, see [account setup](docs/authentication.md).

Install Python 3.12, Node.js 24, and FFmpeg with both `ffmpeg` and `ffprobe` on PATH. Linux users can get FFmpeg from their system package manager. Windows users can install FFmpeg with `winget install Gyan.FFmpeg`, then open a new shell.

Linux shells

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements-dev.txt
python scripts/download_models.py --include-asvspoof5 --accept-video-noncommercial
```

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe scripts/download_models.py --include-asvspoof5 --accept-video-noncommercial
```

Use `--audio-only` if you prefer to omit the noncommercial video checkpoint. Install the frontend dependencies once with `npm --prefix frontend ci`.

Start both services from the project root with one command:

```bash
node scripts/start.mjs
```

Open `http://localhost:3000` when the launcher reports that DeepShield is ready. Press Ctrl+C to stop both services. API documentation is at `http://127.0.0.1:8010/docs`. The launcher uses the existing model settings and synchronizes the backend account settings with the frontend's Next.js environment. The old Streamlit source is retained as a local reference and is outside the v2 install.

### Install or select models

`scripts/download_models.py` downloads from pinned upstream sources, checks SHA-256 before use, and leaves checkpoints out of Git. The video package accepts the DeepfakeBench noncommercial terms. PyTorch checkpoints are loaded as data-only state dictionaries. Restart the API after model changes to refresh its model cache.

- **Image** Put an authorized, trained three-class state dict at `models/image_model_3class_v2.pth`. The expected class order is AI-generated, edited, real. Use the training pipeline below if the original checkpoint is unavailable.
- **Audio** Install the tuned LFCC checkpoint with `python scripts/install_audio_lfcc.py` once the release asset is available, or pass `--file` with a local copy. The app selects it automatically when installed. The fallback is `AASIST.pth`. Set `DEEPSHIELD_AUDIO_MODEL=asvspoof5` to use `AASIST-ASVspoof5.pth`, or `legacy-onnx` for the original `best_model.onnx` contract.
- **Video** The default is `meso4Incep_best.pth`. For a trained full-frame temporal model from this repository, install `video_resnet_gru.pth` and set `DEEPSHIELD_VIDEO_MODEL=resnet-gru`.

### Docker

Install the checkpoints on the host first, then run `docker compose up --build` and open port 3000 on loopback. The backend is internal to the Compose network. The encoder cache is persisted across container replacements. Uploaded media stays transient. Before opening access beyond loopback, configure authentication and verify sign-in, image uploads, and video uploads against that deployment. Its container user (UID 10001) needs read access to mounted checkpoint and report directories. If your build uses an HTTPS proxy, supply the trusted CA bundle with a Compose build secret named `build_ca` for both services. It is mounted during dependency installation only.

## Deploy on Render

Create one Docker Web Service from `feature/deepshield-ai-v2` with the root directory blank, Dockerfile path `./Dockerfile`, and build context `.`. Leave Docker Command blank to use the image startup command. The image runs Next.js on Render's public port and FastAPI on private loopback. It installs the released epoch-10 CLIP image model, DINOv2 video model, and tuned LFCC audio model during the build.

Use a paid instance sized for CPU inference. Start with at least 4 GB RAM and verify image, Grad-CAM, audio, and video requests under real usage before opening access. Mount a persistent disk at `/app/var`, writable by UID 10001, to retain signup accounts and analysis history across deploys. The default uses email and password accounts. When using a custom domain, set `DEEPSHIELD_AUTH_ORIGIN` to the public HTTPS origin without a trailing slash.

## API

| Method and path | Response |
| --- | --- |
| `GET /health` | Server status and installed checkpoint count |
| `GET /api/models` | Active checkpoint names, availability and limitations |
| `POST /api/analyze/{image\|audio\|video}` | Multipart `file` upload and analysis result |
| `GET /api/analysis/{id}` | Stored result by UUID |
| `GET /api/history?limit=25` | Most recent entries, up to 100 |
| `GET /api/metrics` | Installed evaluation JSON or unavailable status |
| `GET /api/reports/{id}` | Downloadable JSON result |

```bash
curl -F "file=@sample.wav;type=audio/wav" http://127.0.0.1:8010/api/analyze/audio
```

Requests can return 413 for size limits, 415 for unsupported MIME types, 422 for invalid media, 429 when both analysis slots are busy, and 503 for unavailable checkpoints or processing failures. The original filename is never used as a filesystem path. Uploads are deleted after each request. SQLite retains scores, model information, findings, and analysis IDs until the database is removed. Defaults limit each upload to 50 MiB and decoded audio or video to three minutes.

This setup is for a single trusted local user. The API has no account or per-user authorization. Keep the service on loopback. A shared service would need an authenticated gateway, ownership checks for result history, and isolated media decoding before exposure. See [.env.example](.env.example) for local settings.

## Train, calibrate, and evaluate

For the GenD, VideoMAE, EfficientNet-B7 and R3D video comparison, see the [video foundation guide](docs/video-foundation.md).

For Kaggle inputs, GPU settings and checkpoint handoffs, see the [Kaggle execution guide](docs/kaggle.md). For CLIP/DINOv2/PSCC-Net selection and export, see the [image fusion guide](docs/image-fusion.md). See the [Phase 2 model and evaluation guide](docs/phase2.md) for the frozen image and video candidates and separate modality notebooks.

Use [the GPU notebook](notebooks/deepshield_gpu.ipynb) in Colab or Kaggle, or run these commands with an authorized local dataset. The same commands detect CUDA and use mixed precision when available.

```bash
python -m ml.train image datasets/manifest.csv --root datasets --output models --batch-size 4 --accumulate 4
python -m ml.calibration image datasets/manifest.csv models/image_model_3class_v2.pth --root datasets --output models/image_model_3class_v2.pth.calibration.json
python -m ml.evaluate image datasets/manifest.csv --root datasets --checkpoint models/image_model_3class_v2.pth --calibration models/image_model_3class_v2.pth.calibration.json --output reports/local
```

The evaluation command scores test examples only and writes JSON, per-file CSV, and a confusion matrix PNG. The app recognizes a checkpoint-matched calibration sidecar at startup. Calibration is fitted on validation examples. Timeline scores remain uncalibrated. Use separate output directories when retaining results for multiple datasets or models, then set `DEEPSHIELD_METRICS` to the report you want to display.

See the [data and evaluation protocol](docs/forensics.md) for the manifest format, holdout requirements, candidate datasets, and reproduced pilot commands.

## Tests

```bash
python -m pytest -q
cd frontend
npm run build
```

With the backend and frontend running and the audio checkpoint installed, run `npm run test:e2e` in `frontend` with `DEEPSHIELD_E2E_AUDIO` set to the path of a speech WAV. Set `CHROMIUM_PATH` if Chromium is installed somewhere other than `/usr/bin/chromium`. These are software checks. Accuracy is measured only by evaluation against labeled data.
