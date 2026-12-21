# Forensic model audit and evaluation

## Original repository

The original ResNet18 image predictor uses 224×224 RGB ImageNet normalization and a three-class head. Its checkpoint is absent. The original ONNX speech predictor uses 16 kHz mono, 48,000-sample windows, and a median synthetic score. Its checkpoint is also absent. Both originally initialized at import and blocked the entire Streamlit app when either file was missing. The frontend included hardcoded demo authentication and the video page displayed an upload preview only.

Git LFS retrieved and verified one video checkpoint and two scaler assets. The commit contains no corresponding Hybrid LSTM architecture, feature extractor, input ordering, normalization contract, training splits, or benchmark. Restoring it requires upstream reproducibility information. Loading serialized scalers from the checkout cannot establish those contracts. The application uses the published DeepfakeBench model instead.

## Model cards

| Model | Provenance and license | Architecture and limits |
| --- | --- | --- |
| ResNet18 image | Repository model contract. Training initializes from torchvision ResNet18 ImageNet weights. | RGB image classification into real, AI-generated, and edited. ImageNet supplies visual features and is not a forensic test result. Image-specific training and independent evaluation are required. |
| AASIST | [NAVER AASIST](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1), MIT. | Integrated spectro-temporal graph attention for speech spoofing. Inputs are mono 16 kHz, repeated or cropped to 64,600 samples. Application additions include overlapping inference windows, an energy floor, and median aggregation. |
| AASIST ASVspoof5 | [ASVspoof5 official baseline](https://github.com/asvspoof-challenge/asvspoof5/tree/fe23d3053a0889b305d98c9e4cadf418c213d972/Baseline-AASIST). | Same backbone contract and a separate checkpoint. Speaker, synthesis method, partial edits, and codecs need independent coverage. Score is uncalibrated until a matching validation sidecar is supplied. |
| MesoInception4 | [DeepfakeBench v1.0.1](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1), CC BY-NC 4.0. | Face crops are resized and normalized to the upstream model's input contract. FFmpeg samples up to 32 frames and OpenCV finds frontal faces. The face detector, crop margin, and aggregation differ from the benchmark pipeline. Video scores require independent re-evaluation. |
| Full-frame ResNet18 + GRU | New transfer-learning architecture. | Samples 16 frames and pools temporal predictions. Provides an option for training on video that includes no faces. Requires a trained checkpoint and is disabled by default. |

### Candidate assessment

- **Image** IAPL and AIDE target generated-image generalization. UniversalFakeDetect uses CLIP features and its published head is reachable on GitHub, while the upstream CLIP ViT-L/14 weight host is blocked here. AIDE's published weights are hosted on Google Drive. TruFor addresses spatial manipulation and could complement a generation detector. Its author-hosted assets are blocked here. Pairing binary scores into three classes requires labeled validation of overlap and disagreement, including benign editing controls.
- **Audio** AASIST and ASVspoof5 baseline weights were reachable, CPU-compatible, and reproducible from pinned upstream code. XLS-R, Wav2Vec 2.0, and WavLM need task-specific anti-spoofing checkpoints. Model family or ASR quality alone does not establish detection performance.
- **Video** The published GenConViT weights resolve through Hugging Face, while LipForensics uses Google Drive. Both hosts were blocked during setup. The accessible DeepfakeBench MesoInception4 checkpoint is small and CPU-compatible. AltFreezing's public DeepfakeBench I3D download is a training backbone. Its presence cannot establish forensic inference readiness. Fully synthetic video coverage requires a separately validated model and dataset such as GenVideo.

## Data and independent evaluation protocol

Use a UTF-8 CSV with a row for each media file.

```csv
path,modality,label,split,group,source,generator,dataset
media/train_01.jpg,image,real,train,capture_group_1,source_1,,train_dataset
media/val_02.jpg,image,AI-generated,validation,prompt_group_2,source_2,generator_2,val_dataset
media/test_03.jpg,image,edited,test,capture_group_3,source_3,splicing,test_dataset
```

Use globally consistent `group` IDs for speakers, identities, capture sessions, or related image prompts. Use `source` for the original media or content lineage shared by all derived media. Preserve exact generator configuration in metadata and use stable generator IDs across datasets. Task labels are `real`, `AI-generated`, and `edited` for image, and `real` and `manipulated` for audio and video. `inconclusive` is a decision outcome.

The loader checks resolved paths, exact duplicate content, group and source overlap, held-out generator overlap, and cross-split image difference hashes. Audio/video near-duplicate fingerprinting and metadata curation remain separate requirements. Group related items **before** assigning splits, keep all classes represented, and reserve source and generator families for the independent test. Image difference hashes can produce false matches on low-detail files, which warrant manual review. Keep train and validation partitions separate from any final cross-dataset benchmark. Run evaluation against each named dataset or generator group and examine per-class recall and coverage alongside accuracy. Abstentions and decoding errors count against accuracy.

Candidate datasets require their own licenses and access procedures.

| Media | Training or validation candidates | Independent evaluation candidates |
| --- | --- | --- |
| Image | GenImage, CIFAKE, CASIA v2, COCO with licensed edit annotations | Synthbuster, IMD2020, Columbia Splicing and held-out generators. Include benign resizing and color edits. |
| Audio | ASVspoof 2019 or ASVspoof5 train/dev | WaveFake, In-the-Wild, FoR and partial-edit corpora with speakers and methods absent from training. |
| Video | FaceForensics++ and licensed source-disjoint synthetic examples | Celeb-DF v2, DFDC, WildDeepfake and a no-face synthetic benchmark such as GenVideo. |

## Measured results

**Audio pilot only.** The WaveFake repository provides five paired original and generated WAV examples from one LJSpeech speaker. The data source is outside the ASVspoof training distribution. The pilot is too small and too narrow for a generalization claim, calibration, or model selection. Both detectors were evaluated at the same fixed 0.65 decision threshold. Original AASIST labeled all clips manipulated. ASVspoof5 AASIST labeled all clips real. The latter had stronger score ranking on these ten clips, while its deployed threshold still missed every manipulated clip.

| Checkpoint | Samples | Accuracy | Macro F1 | Manipulated ROC-AUC | Approximate EER |
| --- | ---: | ---: | ---: | ---: | ---: |
| NAVER AASIST | 10 | 50% | 0.333 | 0.48 | 0.40 |
| ASVspoof5 AASIST | 10 | 50% | 0.333 | 0.96 | 0.20 |

- [Original AASIST metrics](../reports/wavefake-pilot/original/metrics.json), [predictions](../reports/wavefake-pilot/original/predictions.csv), [confusion matrix](../reports/wavefake-pilot/original/confusion.png)
- [ASVspoof5 AASIST metrics](../reports/wavefake-pilot/asvspoof5/metrics.json), [predictions](../reports/wavefake-pilot/asvspoof5/predictions.csv), [confusion matrix](../reports/wavefake-pilot/asvspoof5/confusion.png)

```bash
python scripts/download_models.py --audio-only --include-asvspoof5
python scripts/download_wavefake_pilot.py
python -m ml.evaluate audio datasets/wavefake-pilot/manifest.csv --root datasets/wavefake-pilot --dataset "WaveFake repository pilot" --scope pilot --output reports/wavefake-pilot/original
python -m ml.evaluate audio datasets/wavefake-pilot/manifest.csv --root datasets/wavefake-pilot --dataset "WaveFake repository pilot" --scope pilot --checkpoint models/AASIST-ASVspoof5.pth --output reports/wavefake-pilot/asvspoof5
```

There is no representative image or video accuracy result. The video smoke check passed a decoded face clip through the actual checkpoint and separately verified abstention on a no-face clip. Obtain the authorized labeled benchmarks and record codec-shift, no-face, and unseen-generator scores before making broader claims.

## Architecture

```mermaid
flowchart LR
  B[Local browser] --> F[Next.js interface]
  F --> A[FastAPI]
  A --> V[Bounded validation and temporary media]
  V --> I[Image, speech or video adapter]
  I --> M[Cached checkpoint]
  I --> R[Scoring and abstention]
  R --> S[(SQLite result metadata)]
  R --> F
  D[Grouped dataset manifest] --> T[Train and calibrate]
  T --> M
  D --> E[Independent evaluation]
  E --> J[JSON, CSV and chart]
  J --> A
```

Use the same fixed independent split for stress runs. Add `--stress compression` to resize and JPEG-encode images, compress speech to 32 kbps MP3, or downscale and re-encode video. Add `--stress noise` for audio with deterministic white noise. Write these runs to separate report directories to preserve the clean baseline.
