# DeepShield AI v2 progress

## Implemented and checked

- [x] Audited the original source, Git LFS objects and missing checkpoints.
- [x] Added upstream, hash-verified CPU inference for two speech models and one face-video model.
- [x] Verified real checkpoint execution through FastAPI. Verified face-video abstention without face crops.
- [x] Added the responsive Next.js workspace, result history, reports and explicit model availability.
- [x] Added manifest checks, transfer learning, restartable training, calibration, evaluation and perturbation tooling.
- [x] Ran one CPU training epoch and resumed it on a generated image fixture to exercise the training path. The fixture was used only for software validation.
- [x] Ran a labeled, paired WaveFake audio pilot and retained the actual JSON, CSV and chart outputs.
- [x] Verified the production frontend build and browser upload, inference, download, history, theme and mobile navigation.
- [x] Added a Colab and Kaggle notebook. Its code cells compiled in Cloud. GPU execution requires a GPU runtime and curated data.

## Remaining work in priority order

1. Obtain a licensed three-class image checkpoint, or build the image dataset across authentic photographs, generated images and content-altering edits. Include benign transforms. Train the image checkpoint with the notebook and evaluate on reserved sources and unseen generators. Add localization only when validated with region masks.
2. Obtain speaker-disjoint validation and independent audio sets covering synthesis, voice conversion, partial edits and compression. Fit calibration on validation. Score both frozen checkpoint variants on the untouched test set. The ten WaveFake pilot clips are already inspected and should stay out of selection and calibration.
3. Retrieve the published temporal-video weights and data from an approved environment, compare against MesoInception4 on identity-disjoint test data, and score face-free synthetic clips independently. Alternatively, fine-tune the full-frame temporal architecture with licensed datasets. Add face tracking or audiovisual consistency only when tested for the target domain.
4. Run the notebook end to end in Colab or Kaggle. Save checkpoint hashes, calibration, and labeled independent reports. Review per-class recall and accuracy under each stress condition. An aggregate 90% score alone does not establish generalization.
5. For shared deployment, add authentication, ownership checks, stricter media sandboxing, and abuse controls. The verified workspace runs on loopback for one user.

## Phase 2 update

Phase 2 adds verified FSD and PSCC-Net image scoring, DeepfakeBench Xception face-video scoring, a fitted three-class image adapter, a binary validation calibration boundary, and separate GPU notebooks with exact export contracts. The external pilot measurements and dataset/host blockers are in [Phase 2 results](phase2.md).
