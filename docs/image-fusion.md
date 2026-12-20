# Kaggle image fusion

Open [image_training.ipynb](../notebooks/image_training.ipynb) on Kaggle. Select **GPU T4 x2** and enable **Internet** in Session options. The notebook uses one GPU, freezes both vision encoders, extracts CUDA FP16 features, and trains small class-balanced probes and a fusion head with mixed precision. PSCC-Net scores full-frame manipulation evidence. ResNet-18 is trained on the same manifest as a baseline.

## Inputs

| Purpose | Source | Expected layout |
| --- | --- | --- |
| Development | [CIFAKE on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | Published `train/REAL`, `train/FAKE`, `test/REAL`, and `test/FAKE` folders. The generated training examples are from Stable Diffusion 1.4. |
| Development | [CASIA mirror on Kaggle](https://www.kaggle.com/datasets/sophatvathana/casia-dataset) | An explicitly named `CASIA2` (or `CASIA2.0` / `CASIA v2`) directory containing both `Au` and `Tp`. CASIA1 is rejected. Keep original filenames so the notebook can group each edited image with its recoverable parent sources. |
| External holdout | [GenImage](https://github.com/GenImage-Dataset/GenImage) | Attach an authorized copy as a private Kaggle input. Use one or more named ADM, BigGAN, GLIDE, Midjourney or VQDM `val/ai` and `val/nature` folders. Corresponding `val/1_fake` and `val/0_real` mirrors are supported. |
| External holdout | [COVERAGE](https://github.com/wenbihan/coverage) | Attach an authorized copy containing `image/N.tif` and `image/Nt.tif` pairs, representing originals and copy-move manipulations. |

Set both `GENIMAGE` and `COVERAGE` in the notebook to use the external holdout. Otherwise it uses the CIFAKE published test split and a CASIA2 source-grouped test fold. That default test is within-corpus. External sources replace these test folds and never enter training or validation. Exact content matches and cross-split perceptual near-duplicates are filtered. The difference hash cannot establish complete lineage. ImageNet and other encoder pretraining corpora may overlap with public benchmark images. COVERAGE also appeared in upstream PSCC-Net evaluations. Treat this as independent of **local classifier fitting**, with those provenance limits.

## Models and selection

- [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) provides pretrained visual features. [DINOv2 Base](https://huggingface.co/facebook/dinov2-base) provides independent self-supervised visual features. Both receive three-class probes learned on the local labels.
- [PSCC-Net](https://github.com/proteus1991/PSCC-Net/tree/53e5ff77d8dc5feddda060cd085f9b765761f816) uses verified MIT-licensed manipulation detection weights. Its log-odds are one input to the fusion head. The existing research-only FSD route can still run separately.
- The fused MLP learns a classifier over standardized CLIP, DINOv2 and PSCC-Net features. The feature statistics come from training rows. Head selection uses validation balanced accuracy. The validation comparison records every candidate on the **same** split. The final test scores the selected model and ResNet-18 with validation-only calibration. Set `EVALUATE_ALL_CANDIDATES=True` to score every frozen candidate after the winner has been selected. This costs additional GPU time. The image class called `edited` in the API is the manipulated-image class.

The notebook stores its best weights and latest optimizer/precision state for every candidate and the baseline. It caches features locally and records resolved encoder revisions and file hashes. Save short completed Kaggle versions and attach their output directories for resume. Set `EPOCHS_PER_VERSION=0` and `FINAL_EVALUATION=True` when the comparison is locked. Retuning after reading the results requires another untouched holdout.

An accuracy above 90% on one small or within-corpus holdout is insufficient for generalization. Report per-class recall, class support, and abstention coverage. Source or format cues can separate datasets more easily than actual forensic artifacts. Expect tougher performance on new generators, benign edits, novel cameras and manipulated images from unrelated sources.

## Deploy the validation winner

The export contains weights, their calibration sidecar, the comparison, and holdout reports. A ResNet winner uses `image_model_3class_v2.pth` with the original adapter. An encoder or fusion winner uses `image_foundation.pth`. Install `requirements-image-fusion.txt` in the backend Python environment, extract `image_fusion_assets/` beside the checkpoint, set `DEEPSHIELD_IMAGE_MODEL=vision-fusion`, and restart FastAPI. It verifies the artifact hashes before scoring. The JSON response and frontend contract are unchanged.

## Verification limits

The available PSCC-Net model comes from a verified upstream release. Cloud blocked requests to the public OpenAI CLIP and DINOv2 checkpoint hosts and has no T4, so local smoke results are software-only. Use the full foundation checkpoints on Kaggle to obtain a measured common-split comparison. No 90% result or validated winner has been published from fixture runs.

## Install the binary image release on Windows

The release asset `finalimagemodelepoch10.zip` contains the epoch 10 checkpoint. It includes the updated vision block, the Real/AI-generated head, and the notebook's preprocessing settings. The training export omits the exact encoder revision, so the installation below pins the OpenAI CLIP revision used for the workspace smoke test.

Run these commands from the root of the updated Git checkout in PowerShell:

```powershell
$zip = Join-Path $env:TEMP 'finalimagemodelepoch10.zip'
curl.exe --fail --location 'https://github.com/sujaydevadiga7055-ops/Multi-modal/releases/download/image-model-v1/finalimagemodelepoch10.zip' --output $zip
if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne '64f5cfb9a0ce80bb005603c6ab8323dc7735864b854226027dee87c07c3865b6') { throw 'Unexpected binary image ZIP hash.' }
Expand-Archive -LiteralPath $zip -DestinationPath '.\models\image_binary' -ErrorAction Stop
.\.venv\Scripts\python.exe -m pip install -r requirements-image-fusion.txt
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('openai/clip-vit-large-patch14', revision='32bd64288804d66eefd0ccbe215aa642df71cc41', allow_patterns=['config.json','model.safetensors'], local_dir='models/image_binary/clip')"
$env:DEEPSHIELD_MODEL_DIR = (Resolve-Path '.\models').Path
$env:DEEPSHIELD_IMAGE_MODEL = 'clip-binary'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

If the trained ZIP is already downloaded, point `$zip` at that file and skip the curl command. The base encoder download is about 1.7 GB. If `models/image_fusion_assets/clip` already contains the compatible encoder, the adapter can reuse it and you can skip the snapshot download. Stop the old backend before starting this one. The image analysis page returns the higher-scoring class using the notebook's 50% decision rule. The scores are uncalibrated. Set `DEEPSHIELD_IMAGE_MODEL=vision-fusion` to select the previous detector when its files are installed.

### Install the uploaded image-model-v1 release on Windows

From the feature branch repository root in PowerShell, run the following commands. The release contains the fitted CLIP ViT-L/14 head, its local encoder weights and validation calibration. The default backend selects the installed foundation checkpoint automatically. An explicit image adapter setting takes priority.

```powershell
$bundle = Join-Path $env:TEMP 'deepshield-image-export.zip'
Invoke-WebRequest 'https://github.com/sujaydevadiga7055-ops/Multi-modal/releases/download/image-model-v1/deepshield-image-export.zip' -OutFile $bundle
if ((Get-FileHash $bundle).Hash -ne '8260b13548815f2df85ef5fd9a3c40a93736d358f4cde6dd5f2459358966a8be') { throw 'Unexpected release ZIP hash' }
Expand-Archive -LiteralPath $bundle -DestinationPath .\models -Force
docker compose up --build
```

If you already downloaded the release ZIP, point `$bundle` to that local file and skip the download. Open http://localhost:3000/#image after startup. For a native FastAPI installation, install `requirements-image-fusion.txt` in the backend environment and restart the server.
