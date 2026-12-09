# DeepShield video foundation training

The video classifier has two classes, Real and Fake. Fake covers face deepfakes and fully generated video. The API reserves Inconclusive for abstention. The workflow compares models on one validation manifest, selects by video-level balanced accuracy, and scores the holdout only after selection.

## Attach authorized data in Kaggle

Import [video_training.ipynb](../notebooks/video_training.ipynb). Under **Session options**, enable **Internet** and select **GPU T4 x2**. The notebook uses one T4 and keeps Kaggle's CUDA PyTorch. Use **Add Input** for the competition and any private inputs you are permitted to host. Keep the research datasets and notebook outputs private as required by their terms.

| Corpus | Where to obtain it | Example Kaggle attachment path and metadata |
| --- | --- | --- |
| DFDC | [Official competition data](https://www.kaggle.com/competitions/deepfake-detection-challenge/data). Join and accept its rules. | `/kaggle/input/deepfake-detection-challenge/dfdc_train_part_00/` or an authorized extracted attachment. Use labeled training parts, their `metadata.json` and each fake's `original` field. A part gives source lineage, while actor IDs can require additional authorized annotations. |
| FaceForensics++ | [Official access instructions and agreement](https://github.com/ondyari/FaceForensics). | `/kaggle/input/deepshield-ffpp/original_sequences/youtube/c23/videos/` and `/kaggle/input/deepshield-ffpp/manipulated_sequences/<method>/c23/videos/`. Group every original and identity appearing in paired fake filenames. Keep alternate encodings in the same partition. |
| Celeb-DF v2 | [Official request and dataset instructions](https://github.com/yuezunli/celeb-deepfakeforensics). | `/kaggle/input/deepshield-celeb-df-v2/{Celeb-real,YouTube-real,Celeb-synthesis}/`. Keep source and target IDs together. Use the author-provided testing lists and check identity overlap before selecting an external test subset. |
| GenVideo-100K | [Author collection on ModelScope](https://modelscope.cn/datasets/cccnju/GenVideo-100K) and [DeMamba dataset notes](https://github.com/chenhaoxing/DeMamba). | `/kaggle/input/deepshield-genvideo-100k/` with labeled original videos, generator families and source/prompt lineage. Use the authors' metadata. Attach the optional `GenVideo-Val` separately at `/kaggle/input/deepshield-genvideo-val/` and restrict it to test. |

Paths above are examples for mount names you control. For each archive, extract only the authorized subset before attaching. The notebook reads full video files with their exact path from the inventory. Upload your curated CSV as a private input at `/kaggle/input/video-inventory/inventory.csv`, or set `INVENTORY` to its actual path. Use paths relative to `/kaggle`, for example:

```csv
path,label,split,group,source,generator,dataset,subtype
input/deepshield-ffpp/manipulated_sequences/Deepfakes/c23/videos/000_003.mp4,fake,train,linked-identity-001,original-source-000,deepfakes,FaceForensics++,face-deepfake
input/deepshield-ffpp/original_sequences/youtube/c23/videos/000.mp4,real,train,linked-identity-001,original-source-000,,FaceForensics++,real
input/deepshield-genvideo-val/unseen-family/example.mp4,fake,test,linked-prompt-861,source-lineage-861,unseen-family,GenVideo-Val,fully-synthetic
```

These are schema examples. Populate the actual full paths and use real metadata. Use the same global `group` for connected identities or prompt/source families and consistent `source` for all versions derived from a video. Keep unknown identity/lineage out of split-sensitive comparisons until reviewed. Fill `generator` for every fake using a canonical method name across corpora. Provide both labels and both fake subtypes in train, validation and test. Reserve whole corpora or unseen generators for the holdout. A fake from a development corpus can appear in test only if its method was unused in development. Include at least one unseen fake generator in the sampled holdout. GenVideo-Val stays out of train and validation. A run over the DFDC 400-video sample alone fails the inventory checks.

Preparation validates source/identity partitions before applying caps, probes video duration and stream format, hashes content, and checks cross-split high-information sampled frame matches. Enable `FULL_DECODE_AUDIT` to decode every selected video once. Sparse perceptual checks can miss transformations and brief overlaps. Metadata review remains necessary for source-related material. The manifest's class, corpus and subtype counts are printed before training.

## Model provenance and preprocessing

| Candidate | Upstream status | DeepShield use |
| --- | --- | --- |
| GenD CLIP ViT-L/14 | [Official implementation](https://github.com/yermandy/GenD/tree/387a42266dd385fbe8f7626c5d3aa03eea3bfaab), MIT code, and [named checkpoint](https://huggingface.co/yermandy/GenD_CLIP_L_14). Cloud could read the implementation and could not reach Hugging Face to retrieve the weights. | Reconstructs the upstream CLIP vision encoder and trained linear probe from its named parameters. Uses CLIP RGB normalization. The upstream detector was trained with face preprocessing. DeepShield deliberately supplies letterboxed full frames and must measure this scope change. |
| VideoMAE | [Requested Kinetics-finetuned checkpoint](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics). Cloud could not download it. | Loads a frozen temporal encoder and trains a binary forensic head. Uses the snapshot's processor normalization and two 16-frame temporal windows sampled at 8 fps. The optional stage tunes the final transformer block and head at `1e-5`. The trained block delta is saved beside the head in the same checkpoint. |
| EfficientNet-B7 | [DFDC winning release 0.0.1](https://github.com/selimsef/dfdc_deepfake_challenge/releases/tag/0.0.1), `final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36`. Exact source bytes downloaded and SHA-256 verified. | The original classifier loads with safe tensor deserialization, and CPU forward inference succeeded. Full-frame evaluation changes the face crops used by the winning solution. |
| R3D-18 | [Torchvision weights](https://download.pytorch.org/models/r3d_18-b3b3357e.pth), already verified in the project. | Fine-tunes the existing 3-D baseline using the same training, validation and test manifests. |
| DeMamba | [Official repository at audited revision](https://github.com/chenhaoxing/DeMamba/tree/646db285f4b473b2678d9a9eeb836f781459fa99), Apache-2.0 code. Its XCLIP_DeMamba recipe uses eight contiguous pre-extracted frames, resize to 224, and ImageNet mean/std. No trained checkpoint was listed in the repository release or source tree. ModelScope access was denied in Cloud. | Excluded until an author checkpoint, exact architecture/preprocessing, artifact integrity and weight terms can be verified. |

Review the actual model-card terms and material rights before commercial use. An MIT or Apache repository license covers code under that license. It may leave separate conditions on weights, dataset content and downstream use. FaceForensics++ and Celeb-DF access is research-oriented and should be treated as restricted until the dataset agreements expressly permit the intended use. Check the DFDC competition terms for authorized use and redistribution. GenVideo incorporates media from multiple sources. Its applicable rights and any checkpoint grant need separate verification.

Treat possible pretrained overlap as a limitation. GenD publishes evaluation and training protocols that include face-forensics datasets, and the B7 checkpoint was trained on DFDC. VideoMAE and R3D use Kinetics priors. GenVideo metadata includes Kinetics originals. Do not claim a pretrained-model-clean holdout without verifying source overlap. GenVideo-Val can test generalization **from local fitting** only when reserved in advance. Disclose any known or unverified upstream overlap.

## Train, resume and export

Start with one or two epochs per saved Kaggle version. Set `CANDIDATES` to all supported models or an individual candidate. Adjust per-corpus/per-subtype video caps and batch sizes before training. Default spatial sampling is 24 full frames, configurable from 16 to 32. Frozen feature extraction uses CUDA autocast. The cached heads use class-balanced video sampling and mixed precision. The fusion learns on VideoMAE and the better of the two spatial probes by validation balanced accuracy. The recipe stays fixed across resumes. Override it explicitly if you want both spatial models.

Save a completed Kaggle version and attach its Notebook Output for resume. Set `RESUME_INPUT` to the saved `deepshield-video-foundation/` directory and keep data and training settings consistent. You can train the optional VideoMAE final block by setting `CANDIDATES=["videomae-tuned"]` after saving the frozen probe. Select via validation only. The final cell uses `EPOCHS_PER_VERSION=0` and `FINAL_EVALUATION=True` to score the locked winner and R3D baseline. The winner is also scored under separate H.264 compression and half-resolution tests.

Reports count abstentions as incorrect in headline accuracy. They also include coverage, accuracy on decided videos, forced-choice accuracy with decoding failures counted as incorrect, class metrics, ROC-AUC, confusion matrix, and breakdowns by corpus, fake generator, unseen generators, and fake subtype. The downloadable `deepshield-video-export.zip` contains the chosen checkpoint, required encoder files and hashes, preprocessing, calibration, manifest, comparison and evaluation reports. Resumable checkpoints stay in Notebook Output separately.

For a foundation winner, install `requirements-video-foundation.txt` in the backend environment and set `DEEPSHIELD_VIDEO_MODEL=video-foundation`. Keep `video_foundation_assets/` beside `video_foundation.pth`. For an R3D winner, select `r3d` with `video_r3d18.pth`. Copy the matching calibration JSON and restart FastAPI. Existing UI and image/audio adapters retain their contracts.

Cloud denies Kaggle, Hugging Face and ModelScope downloads, and authorized full benchmark inputs and a Kaggle T4 were unavailable here. The software checks and verified B7 checkpoint do not establish benchmark accuracy. A newly measured and properly scoped holdout is required before claiming 90%+.
