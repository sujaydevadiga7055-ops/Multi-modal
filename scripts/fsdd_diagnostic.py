"""Measure genuine-speech decisions on pinned Free Spoken Digit Dataset audio."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ml.forensics import predict_speech

SOURCE_REVISION = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
SOURCE = f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{SOURCE_REVISION}"


def diagnose(archive, checkpoint, output):
    records = []
    with ZipFile(archive) as corpus, TemporaryDirectory() as directory:
        for member in sorted(corpus.namelist()):
            path = Path(member)
            if path.parent.name != "recordings" or path.suffix != ".wav":
                continue
            digit, speaker, take = path.stem.split("_")
            if take not in {"0", "1"}:
                continue
            local = Path(directory) / path.name
            local.write_bytes(corpus.read(member))
            scores, _, _ = predict_speech(local, checkpoint)
            winner = max(scores, key=scores.get) if scores else "inconclusive"
            if scores and scores[winner] < .65:
                winner = "inconclusive"
            records.append({"speaker": speaker, "digit": digit, "file": path.name,
                            "predicted": winner, "score_manipulated": scores.get("manipulated")})
    if not records:
        raise ValueError("No FSDD WAV recordings matched the diagnostic protocol.")
    counts = Counter(row["predicted"] for row in records)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {
        "scope": "single-class diagnostic on genuine short-digit recordings",
        "source": SOURCE, "checkpoint": checkpoint.name, "checkpoint_sha256": digest,
        "threshold": .65, "recordings": len(records), "speakers": len({row["speaker"] for row in records}),
        "genuine_accepted": counts["real"], "genuine_flagged": counts["manipulated"],
        "inconclusive": counts["inconclusive"],
        "genuine_acceptance_rate": counts["real"] / len(records),
        "false_flag_rate": counts["manipulated"] / len(records),
        "decision_coverage": 1 - counts["inconclusive"] / len(records),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    diagnose(args.archive, args.checkpoint, args.output)
