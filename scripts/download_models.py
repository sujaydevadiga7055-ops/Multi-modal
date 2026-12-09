"""Download content-pinned upstream checkpoints over HTTPS."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ASSETS = {
    "image-resnet18": (
        "resnet18-f37072fd.pth",
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    ),
    "audio-xlsr": (
        "wav2vec2_xlsr_300m.pth",
        "https://download.pytorch.org/torchaudio/models/wav2vec2_xlsr_300m.pth",
        "2ad6f8ff9711c7acc72fbc6ffcdba6bc2582fba92c6b056d71de8a4ed77b6b22",
    ),
    "video-r3d": (
        "r3d_18-b3b3357e.pth",
        "https://download.pytorch.org/models/r3d_18-b3b3357e.pth",
        "b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d",
    ),
    "video-xception": (
        "xception_best.pth",
        "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth",
        "dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47",
    ),
    "audio": (
        "AASIST.pth",
        "https://raw.githubusercontent.com/clovaai/aasist/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/models/weights/AASIST.pth",
        "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
    ),
    "audio-asvspoof5": (
        "AASIST-ASVspoof5.pth",
        "https://raw.githubusercontent.com/asvspoof-challenge/asvspoof5/fe23d3053a0889b305d98c9e4cadf418c213d972/Baseline-AASIST/models/weights/AASIST/best.pth",
        "8f10fe1d1ce3ac62c19f00b86dfaf79f86f464301d23e08726b16b02edbb601c",
    ),
    "video": (
        "meso4Incep_best.pth",
        "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/meso4Incep_best.pth",
        "16a2d7cec846e5bcbcb7f4826a1691620b80dcd7c1c63bafe040f1e811991f66",
    ),
}


def download(modality, directory):
    fetch_verified(*ASSETS[modality], directory)


def fetch_verified(filename, url, expected, directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.is_file():
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual == expected:
            print(f"{target} verified")
            return
        raise ValueError(f"{target} exists with a different digest. Move it aside before retrying.")
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=directory, delete=False) as output:
        pending = Path(output.name)
        try:
            with urlopen(url, timeout=60) as response:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    output.write(chunk)
            output.close()
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {filename}")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    print(f"{target} downloaded and verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models"))
    parser.add_argument("--asset", choices=ASSETS, action="append", help="Download only the specified artifact(s).")
    parser.add_argument("--audio-only", action="store_true")
    parser.add_argument("--include-asvspoof5", action="store_true")
    parser.add_argument("--accept-video-noncommercial", action="store_true",
                        help="Include DeepfakeBench's noncommercial video checkpoint.")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    selected = args.asset or ["audio"]
    if not args.asset and args.include_asvspoof5:
        selected.append("audio-asvspoof5")
    if not args.asset and args.accept_video_noncommercial and not args.audio_only:
        selected.append("video")
    if {"video", "video-xception"} & set(selected) and not args.accept_video_noncommercial:
        parser.error("Confirm the DeepfakeBench noncommercial license with --accept-video-noncommercial.")
    for asset in selected:
        download(asset, args.directory)
