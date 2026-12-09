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
