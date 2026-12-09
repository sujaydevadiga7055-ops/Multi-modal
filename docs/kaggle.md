# Run DeepShield training on Kaggle

Import the notebook for the modality you want to train. Open **Session options** and select **GPU T4 x2** or **GPU P100**, depending on availability. The notebooks use one CUDA device. Enable **Internet** for GitHub, PyPI and the official weight downloads. Kaggle account verification, competition rule acceptance and a remaining free GPU quota can be required. No paid service is used by these workflows.

For image model selection, external GenImage/COVERAGE evaluation, and the fusion export, follow the [image fusion guide](image-fusion.md). For video inventory, candidates, and deployment, see the [video foundation guide](video-foundation.md).

## Attach these exact inputs

| Notebook | Kaggle input | Expected files and holdout |
| --- | --- | --- |
| [Image](../notebooks/image_training.ipynb) | [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) and [CASIA 2.0 mirror](https://www.kaggle.com/datasets/sophatvathana/casia-dataset) | In **Add Input → Datasets**, attach both slugs. CIFAKE must have published `train/REAL`, `train/FAKE`, `test/REAL`, `test/FAKE`. The CASIA v2 original filenames under `Au/` and `Tp/` provide recoverable source links. The notebook reserves the official CIFAKE test and a source-grouped CASIA fold. |
| [Audio](../notebooks/audio_training.ipynb) | [ASVspoof 2019 mirror](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset) | In **Add Input → Datasets**, attach the LA release with `ASVspoof2019_LA_cm_protocols` and train/dev/eval FLAC folders. The notebook uses official enrollment groups, attack labels and partitions. The ASVspoof5 AASIST checkpoint initializes the network. |
| [Video](../notebooks/video_training.ipynb) | DFDC, FaceForensics++, Celeb-DF v2 and GenVideo-100K | Attach authorized full-video subsets and a curated, split-aware inventory. See exact input URLs and layout in the [video foundation guide](video-foundation.md). |

If an organizer release must be uploaded privately, use the sources and applicable terms from the [CIFAKE authors](https://github.com/jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images), [CASIA v2 annotation project](https://github.com/namtpham/casia2groundtruth), [University of Edinburgh ASVspoof 2019 record](https://datashare.ed.ac.uk/handle/10283/3336), or [DFDC competition](https://www.kaggle.com/competitions/deepfake-detection-challenge/data). Set the input path in the preparation cell for a privately mounted copy. Preserve dataset directory names and file metadata. Verify the dataset license before attaching or redistributing any copy.

The CIFAKE authors and [DFDC winning solution](https://github.com/selimsef/dfdc_deepfake_challenge) independently identify their Kaggle entries. The Cloud proxy denied direct requests to the Kaggle website and API, so live mirror availability, account permissions and mounted archive contents could not be confirmed here. The notebooks validate the required layout before starting training.

## Train and resume

1. Start with `EPOCHS_PER_VERSION=2` and `FINAL_EVALUATION=False`. Keep the supplied seed and sample caps fixed across versions. Image preprocessing equalizes the input tensor dimensions across sources. Audio uses the official protocol as distributed. Video samples temporal clips from full frames.
2. Choose **Save Version → Save & Run All** to start a short persisted run. Kaggle writes a completed version's `/kaggle/working/deepshield-<modality>/` as notebook output. Scratch datasets, source checkout and downloaded backbones are kept under `/kaggle/temp/deepshield/`. An interactive run can also download `resume.pth`, best weights and `validation.jsonl` as soon as an epoch finishes. Unsaved output can be lost if a session is reclaimed.
3. Start a fresh version with the same dataset versions and settings. Attach the previous **Notebook Output** via **Add Input**, or attach a private dataset containing the saved resume files. Set `RESUME_INPUT` to its mounted `deepshield-<modality>` directory. Resume verifies the manifest digest and the key training settings. It restores model, optimizer, scheduler, precision scaler, epoch and early-stop state from the epoch boundary.
4. Keep the validation history and select a checkpoint before opening the holdout. Set `FINAL_EVALUATION=True` and `EPOCHS_PER_VERSION=0` to evaluate only the attached checkpoint. Calibration uses validation data. The test data is scored separately. Keep a new independent corpus for subsequent claims if you adjust the model after reviewing test results.

The notebooks reuse Kaggle's CUDA PyTorch and torchvision. CUDA training uses FP16 autocast and gradient scaling, accumulated microbatches, and pinned batches. Image and video freeze early feature blocks to cut memory and update the later blocks and classifier. Audio uses the small AASIST backbone, initialized from a task-specific verified checkpoint. Optional `FP32=True` is a restart setting if mixed precision is unstable on an accelerator.

## Outputs and interpretation

`deepshield-export.zip` contains the best weights, their calibration sidecar, the dataset manifest, validation history, and the actual evaluation JSON, row-level CSV and confusion matrix. Weights export into the existing API's model names.

| Modality | File | API selection |
| --- | --- | --- |
| Image | `image_model_3class_v2.pth` or `image_foundation.pth` | Default adapter for ResNet-18 or `DEEPSHIELD_IMAGE_MODEL=vision-fusion` for a winning probe/fusion |
| Audio | `AASIST.pth` | Default audio adapter |
| Video | `video_foundation.pth` or `video_r3d18.pth` | `DEEPSHIELD_VIDEO_MODEL=video-foundation` or `r3d`, according to the validation winner |

Copy the matching calibration JSON into the same model directory. Restart the API and verify `GET /api/models`. Set `DEEPSHIELD_METRICS` to your chosen evaluation's `metrics.json` if you want to display the report.

The report identifies its split protocol. Default image and audio holdouts use `within-corpus-v1`. Test files are held out from training, checkpoint selection and calibration. CIFAKE shares its generator family across splits, and CASIA lineage is limited to recoverable filenames plus duplicate checks. The current video notebook requires an external-corpus or unseen-generator holdout, with full-frame labels for both fake subtypes. DFDC's original-video IDs alone do not identify actors across corpora. Broad 90%+ claims require a sufficiently large, realistic external dataset per modality, with independently held-out generators, identities and sources. Calibration coverage, abstentions, class recall and error rates matter alongside accuracy. Existing directly measured pilots are in [the Phase 2 report](phase2.md).
