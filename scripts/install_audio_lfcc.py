"""Install the tuned audio checkpoint from the DeepShield GitHub release."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen


ASSET = "deepshield-audio-lfcc-tuned.npz"
URL = f"https://github.com/sujaydevadiga7055-ops/Multi-modal/releases/download/image-model-v1/{ASSET}"
MAX_BYTES = 65_536


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="Use a previously downloaded NPZ file.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        with args.file.open("rb") if args.file else urlopen(URL, timeout=30) as source:
            data = source.read(MAX_BYTES + 1)
    except HTTPError as exc:
        raise SystemExit(f"GitHub returned HTTP {exc.code}. Check that the release has {ASSET}.") from exc

    if len(data) > MAX_BYTES:
        raise SystemExit("The tuned audio checkpoint is larger than expected.")

    # Validate the exported arrays before replacing a locally installed checkpoint.
    import sys
    sys.path.insert(0, str(root))
    from ml.audio_lfcc import load_weights

    destination = root / "models" / ASSET
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder) / ASSET
        staging.write_bytes(data)
        load_weights(staging)
        staging.replace(destination)
    print(f"Installed: {destination}")


if __name__ == "__main__":
    main()
