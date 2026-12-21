import json
from zipfile import ZipFile

from ml.kaggle_data import audio_rows, video_rows


def test_dfdc_archive_uses_original_groups(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    metadata = {}
    with ZipFile(source / "train_sample_videos.zip", "w") as archive:
        for index in range(15):
            original = f"real-{index}.mp4"
            manipulated = f"fake-{index}.mp4"
            metadata[original] = {"label": "REAL"}
            metadata[manipulated] = {"label": "FAKE", "original": original}
            archive.writestr(f"train_sample_videos/{original}", b"fixture")
            archive.writestr(f"train_sample_videos/{manipulated}", b"fixture")
        archive.writestr("train_sample_videos/metadata.json", json.dumps(metadata))
    rows = video_rows(source, tmp_path / "scratch", 42)
    assert len(rows) == 30
    assert {row["split"] for row in rows} == {"train", "validation", "test"}
    for group in {row["group"] for row in rows}:
        assert len({row["split"] for row in rows if row["group"] == group}) == 1
    assert all(row["path"].is_file() for row in rows)


def test_asvspoof_uses_nested_official_protocol(tmp_path):
    release = tmp_path / "LA" / "LA"
    protocols = release / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    for index, (partition, suffix) in enumerate((("train", "trn"), ("dev", "trl"), ("eval", "trl"))):
        (protocols / f"ASVspoof2019.LA.cm.{partition}.{suffix}.txt").write_text(
            f"speaker{index} LA_{index} - A0{index + 1} spoof\n"
        )
    rows = audio_rows(tmp_path)
    assert [row["split"] for row in rows] == ["train", "validation", "test"]
    assert rows[2]["path"] == release / "ASVspoof2019_LA_eval" / "flac" / "LA_2.flac"
    assert rows[2]["generator"] == "A03"


def test_image_training_selects_only_explicit_casia2(tmp_path):
    import pytest
    from ml.kaggle_data import select_casia2

    for folder in ("CASIA1/Au", "CASIA1/Tp", "other/Au", "other/Tp"):
        (tmp_path / folder).mkdir(parents=True)
    with pytest.raises(ValueError, match="explicit CASIA2"):
        select_casia2(tmp_path)
    for folder in ("release/CASIA2/Au", "release/CASIA2/Tp"):
        (tmp_path / folder).mkdir(parents=True)
    assert select_casia2(tmp_path) == tmp_path / "release/CASIA2"


def test_external_image_holdout_requires_distinct_datasets(tmp_path):
    import pytest
    from ml.manifest import read_manifest

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,modality,label,split,group,source,generator,dataset,protocol\n"
        "a.png,image,real,train,a,a,,CASIA-v2,external-image-v1\n"
        "b.png,image,real,test,b,b,,CASIA-v2,external-image-v1\n"
    )
    with pytest.raises(ValueError, match="separate development and test datasets"):
        read_manifest(manifest, tmp_path, "image")
