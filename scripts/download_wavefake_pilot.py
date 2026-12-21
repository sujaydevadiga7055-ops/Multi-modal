"""Fetch the ten explicitly paired WAV examples shipped by WaveFake."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "d52d51b9ccdb0cec3f484e84b228791f06b955be"
BASE = f"https://raw.githubusercontent.com/RUB-SysSec/WaveFake/{REVISION}/tests/sample_data"


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(1, 6):
        utterance = f"LJ001-{index:04d}"
        for label, subdir, filename in (
            ("real", "LJSpeech", f"{utterance}.wav"),
            ("manipulated", "generated", f"{utterance}_gen.wav"),
        ):
            with urlopen(f"{BASE}/{subdir}/{filename}", timeout=30) as response:
                data = response.read(5 * 1024 * 1024)
            if not data.startswith(b"RIFF") or data[8:12] != b"WAVE":
                raise ValueError(f"Unexpected WAV payload for {filename}")
            path = directory / filename
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Local copy differs from the pinned upstream: {path}")
            path.write_bytes(data)
            records.append({
                "path": filename, "modality": "audio", "label": label, "split": "test",
                "group": "LJSpeech-single-speaker", "source": utterance,
                "generator": "WaveFake-repository-fixture" if label == "manipulated" else "",
                "dataset": "WaveFake repository pilot", "sha256": hashlib.sha256(data).hexdigest(),
            })
    with (directory / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("datasets/wavefake-pilot"))
    main(parser.parse_args().directory)
