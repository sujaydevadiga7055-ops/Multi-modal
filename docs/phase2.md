# Phase 2 · pretrained forensic detectors

The existing application has opt-in model adapters for all three modalities. Use the pretrained forensic candidates first. The general-purpose initializations in the GPU notebooks are fallbacks for coverage gaps. No benchmark here establishes 90% independent accuracy.

## Candidate sources and access

| Candidate | Available evidence |
| --- | --- |
| Image-Adaptive Prompt Learning | The official [IAPL](https://github.com/liyih/IAPL) artifact is on ModelScope, which this Cloud instance denies. Upstream reports 95.61% on UniversalFakeDetect and 60.70% on Chameleon for the ProGAN setup. Its Stable Diffusion setup reports 96.7% on GenImage and 75.09% on Chameleon. Those are upstream binary results. |
| AIDE, UniversalFakeDetect and TruFor | [AIDE](https://github.com/shilinyan99/AIDE) publishes weights through Google Drive. [UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) needs the full ViT-L/14 encoder in addition to its linear head. The official CLIP checkpoint host was denied here. [TruFor](https://github.com/grip-unina/TruFor) hosts weights and CocoGlide on its university domain, which was also denied. Their model scopes differ. |
| FSD and PSCC-Net | [FSD v1.2.0](https://github.com/ductai199x/Forensic-Self-Descriptions-CVPR25/releases/tag/v1.2.0) and [PSCC-Net](https://github.com/proteus1991/PSCC-Net/tree/53e5ff77d8dc5feddda060cd085f9b765761f816) supplied reachable trained weights. FSD measures evidence of generation and PSCC-Net measures evidence of editing. FSD is CC BY-NC-SA 4.0. PSCC-Net is MIT. |
| AASIST, ASVspoof5 AASIST and XLS-R | Two AASIST checkpoints are trained forensic models. The official [XLS-R anti-spoofing model](https://github.com/TakHemlata/SSL_Anti-spoofing) publishes its trained detectors through Google Drive, which was denied here. PyTorch's XLS-R 300M backbone was reachable and ran on CPU. Its base weights need a forensic head. |
| MesoInception4, Xception and GenConViT | Both DeepfakeBench checkpoints have trained face-forgery heads. Xception weights and architecture loaded and ran on CPU. [GenConViT](https://github.com/erprogs/GenConViT) checkpoints are on Hugging Face, which was denied. R3D-18 Kinetics weights ran on CPU and need forensic fine-tuning for full-frame coverage. |

The wider ASVspoof LA and WaveFake corpora were inaccessible through their official host routes in this instance. Dataset downloads remain subject to their licenses and registration requirements.

## Three-class image

Download the two frozen models and test them before spending GPU time. The installer pins the upstream source archives and all used checkpoint files by SHA-256. FSD uses an explicit 384-pixel analysis scale for bounded CPU inference. PSCC-Net sees images limited to 640 pixels on the long side, padded to a multiple of 32. This differs from both authors' original evaluation code and is the protocol attached to exported heads.

```bash
python -m pip install yacs
python -m scripts.download_image_forensics --accept-fsd-noncommercial
python -m scripts.download_public_pilots image --directory datasets/phase2-image-pilot
python -m scripts.image_candidate_pilot --root datasets/phase2-image-pilot --output reports/phase2-image-pilot
```

The three-class demo rule uses the published FSD and PSCC operating points and abstains when both detectors flag the image. It is a diagnostic. The app adapter instead requires an explicitly fitted three-class head. Fit only on approved train data and select regularization on validation. The head export stores the protocol, artifact fingerprints, and class order. Broader validation should contain native photographs, common editing operations, and multiple known and held-out generators. Source labels must accurately distinguish altered photographs from generated images.

```bash
python -m ml.prepare image --root datasets/images --inventory datasets/images/inventory.csv --output datasets/images/manifest.csv
python -m ml.image_ensemble datasets/images/manifest.csv --root datasets/images
python -m ml.calibration image datasets/images/manifest.csv models/image_fsd_pscc.json --root datasets/images --output models/image_fsd_pscc.json.calibration.json
python -m ml.evaluate image datasets/images/manifest.csv --root datasets/images --checkpoint models/image_fsd_pscc.json --calibration models/image_fsd_pscc.json.calibration.json --output reports/local/image
```

For an exported head that passes independent validation, place `image_fsd_pscc.json`, its optional calibration sidecar, and the verified `image_forensics/` artifacts under the models directory. Install the optional `yacs` dependency, set `DEEPSHIELD_IMAGE_MODEL=fsd-pscc`, and restart the existing API. The notebook can instead export the existing ResNet18 checkpoint format if the frozen candidates underperform.

## Audio

Upstream audio code uses index 0 for spoof and index 1 for bona fide. DeepShield now retains both sides of the score in float64 and uses the same FFmpeg decode path during training and deployment. Overlapping windows and the minimum duration and energy gate are application decisions.

A temperature adjustment preserves argmax and could not fix a detector that assigned all ten clips on the previous WaveFake pilot to one class. The new calibration sidecar fits a binary log-odds boundary on validation, then measures coverage and chooses an abstention threshold. It needs scored cases from at least three speaker groups and both labels. The prior WaveFake pilot stays out of fitting.

The FSDD diagnostic used 120 genuine short digits from six speakers. NAVER AASIST accepted 2 as genuine, flagged 29, and abstained on 89. ASVspoof5 AASIST accepted 30, flagged 0, and abstained on 90. This measures genuine-content behavior only. It cannot resolve the ASVspoof5 checkpoint's missed spoof detections in the WaveFake pilot.

```bash
python scripts/download_models.py --audio-only --include-asvspoof5
python -m ml.prepare audio --root datasets/LA --asvspoof2019 --output datasets/la-manifest.csv
python -m ml.calibration audio datasets/la-manifest.csv models/AASIST-ASVspoof5.pth --root datasets/LA --output models/AASIST-ASVspoof5.pth.calibration.json
python -m ml.evaluate audio datasets/la-manifest.csv --root datasets/LA --checkpoint models/AASIST-ASVspoof5.pth --calibration models/AASIST-ASVspoof5.pth.calibration.json --output reports/local/audio
```

For the original AASIST trained on ASVspoof 2019 LA, use external speaker-disjoint validation and test for a generalization benchmark. For the ASVspoof5 checkpoint, ASVspoof 2019 is a separate corpus. Verify provenance and speaker overlap before calling a third-party benchmark independent. For the optional XLS-R export, install a matching torchaudio build and set `DEEPSHIELD_AUDIO_MODEL=xlsr`.

## Video

The pretrained Xception and MesoInception4 comparison uses a fixed threshold of 0.65, full-video scoring through the current face adapter, and a small five-video public demo set. It includes two face deepfakes explicitly named by the GenConViT authors, two genuine Intel face videos, and one genuine factory video without faces. This source-imbalanced pilot is useful for failure analysis. It cannot establish performance across many identities, generators, or no-face synthetic video.

```bash
python scripts/download_models.py --asset video --asset video-xception --accept-video-noncommercial
python -m scripts.download_public_pilots video --directory datasets/phase2-video-pilot
python -m ml.evaluate video datasets/phase2-video-pilot/manifest.csv --root datasets/phase2-video-pilot --scope pilot --checkpoint models/xception_best.pth --output reports/phase2-video-pilot/xception
```

Use `DEEPSHIELD_VIDEO_MODEL=xception` for the pretrained face candidate. Use `DEEPSHIELD_VIDEO_MODEL=r3d` after the full-frame notebook produces `video_r3d18.pth`. The full-frame adapter samples three contiguous temporal clips across the video and applies a 3-D convolutional model to each. Train it with both face-based and no-face generated video, together with genuine footage from matched sources. The Kinetics backbone alone produces action scores and cannot be deployed as a forensic model.

## GPU notebooks

- [image_training.ipynb](../notebooks/image_training.ipynb)
- [audio_training.ipynb](../notebooks/audio_training.ipynb)
- [video_training.ipynb](../notebooks/video_training.ipynb)

All three install their dependencies, verify downloads, prepare and check grouped splits, run mixed-precision fine-tuning with checkpoint/resume, fit calibration from validation only, evaluate the held-out test split, show a confusion matrix, and export an integration bundle. Use a small per-class subset for a dry run. Keep the untouched held-out datasets fixed until model choices are locked.

For dataset inventories, see the [CSV schema](forensics.md#data-and-independent-evaluation-protocol). Provide explicit partition labels, or leave split blank and supply `--test-dataset` for each entire held-out corpus. Remaining sources and identities are grouped together before creating train and validation splits. The strict manifest validator checks known groups, source lineage, and generator leakage. It cannot infer missing metadata from raw pixels or waveforms.

The notebook code compiles in Cloud. Actual GPU fitting and a representative independent evaluation need an authorized dataset and a GPU session where appropriate. Media and large weights live under ignored directories.

## Pilot measurements

| Evaluation | Accuracy or diagnostic outcome | Interpretation |
| --- | --- | --- |
| FSD + PSCC-Net fixed three-class rule | 4/12 correct (33.3%), two abstentions. Recall was 0/4 generated, 2/4 edited, and 2/4 genuine. | The frozen thresholds under the bounded CPU protocol are insufficient. Do not promote this rule. |
| FSD binary generation detection | 5/12 correct (41.7%) at the upstream threshold under the bounded CPU protocol. | Separate representative validation is required before choosing a generation boundary. |
| PSCC-Net binary edit detection | 7/12 correct (58.3%) | Generated images sometimes trigger the edit model, so priority-based composition needs validation. |
| AASIST genuine short speech | NAVER AASIST flagged 29/120 genuine clips. ASVspoof5 AASIST flagged 0/120, with 90/120 abstentions. | Neither metric measures attack recall. Each checkpoint scored 50% in the earlier two-class WaveFake pilot. |
| MesoInception4 face-video pilot | 2/5 correct (40%), one abstention. | Two face deepfakes were detected. The two genuine face videos were falsely flagged. The genuine no-face clip was inconclusive. |
| Xception face-video pilot | 2/5 correct (40%), one abstention, ROC-AUC 1.0 over the four scored clips. | It ranked the two manipulated clips above the two scored genuine clips. The fixed threshold still flagged both genuine faces, and the sample is too small for model selection. |

[Image pilot metrics and raw scores](../reports/phase2-image-pilot/) · [FSDD diagnostic](../reports/fsdd-diagnostic/) · [Video pilot metrics and raw scores](../reports/phase2-video-pilot/)

Image inputs came from TruFor examples, a PSCC-Net demo, CNNDetection examples, the scikit-image astronaut sample, and individual crops of Stable Diffusion example grids in GenImage. Upstream training overlap is unverified. Video inputs came from the explicitly named fake examples in GenConViT and the Intel IoT public demo collection. These are small external pilots with dataset and source confounds. No training or threshold tuning used these pilot results. The Corvi 2023 checkpoint was investigated as another pretrained image candidate. Its public repository was readable, while the Git LFS artifact request was denied by the connector.
