from pathlib import Path

import pytest

from backend.main import public_result
from ml.calibration import Calibration, apply_calibration
from ml.evaluate import video_breakdown
from ml.manifest import read_manifest
from ml.video_data import check_cross_split_frames
from ml.video_foundation import Sampling, clip_starts


def test_video_public_class_alias_preserves_audio_and_abstention():
    video = {"media": "video", "predicted_class": "manipulated", "probabilities": {"real": .2, "manipulated": .8}}
    assert public_result(video)["predicted_class"] == "fake"
    assert video["probabilities"] == {"real": .2, "fake": .8}
    assert public_result({"media": "video", "predicted_class": "inconclusive", "probabilities": {}})["predicted_class"] == "inconclusive"
    audio = {"media": "audio", "predicted_class": "manipulated", "probabilities": {"manipulated": 1}}
    assert public_result(audio)["predicted_class"] == "manipulated"


def test_binary_boundary_matches_legacy_and_video_labels():
    calibration = Calibration(temperature=1.2, binary_boundary=.6)
    legacy = apply_calibration({"real": .4, "manipulated": .6}, calibration)
    video = apply_calibration({"real": .4, "fake": .6}, calibration)
    assert video["fake"] == pytest.approx(legacy["manipulated"])


def test_external_video_manifest_rejects_seen_method_in_same_corpus(tmp_path: Path):
    inventory = tmp_path / "manifest.csv"
    inventory.write_text("path,modality,label,split,group,source,generator,dataset,protocol\n"
                         "a.mp4,video,fake,train,a,a,method,DFDC,external-video-v1\n"
                         "b.mp4,video,fake,test,b,b,method,DFDC,external-video-v1\n")
    with pytest.raises(ValueError, match="unseen generator"):
        read_manifest(inventory, tmp_path, "video")


def test_frame_matching_rejects_reencoded_cross_split_source():
    from collections import defaultdict
    buckets = defaultdict(list)
    fingerprint = {0xB123451694123DF2}
    check_cross_split_frames(fingerprint, buckets, {"path": "a.mp4", "split": "train"})
    with pytest.raises(ValueError, match="Matching sampled frame"):
        check_cross_split_frames(fingerprint, buckets, {"path": "a-encoded.mp4", "split": "test"})


def test_video_report_explains_coverage_and_both_fake_subtypes():
    def row(subtype, label, decision, forced, corpus):
        return {"subtype": subtype, "ground_truth": label, "prediction": decision,
                "forced_prediction": forced, "dataset": corpus, "generator": subtype}

    report = video_breakdown([
        row("real", "real", "real", "real", "faces"),
        row("face-deepfake", "fake", "inconclusive", "fake", "faces"),
        row("fully-synthetic", "fake", "fake", "fake", "synthetic"),
    ])
    overall = report["overall"]
    assert overall["accuracy_with_abstentions_counted_as_errors"] == pytest.approx(2 / 3)
    assert overall["accuracy_when_decided"] == overall["forced_choice_accuracy"] == 1
    assert set(report["by_fake_subtype"]) == {"face-deepfake", "fully-synthetic"}
    assert clip_starts(.9, Sampling()) == [0]
