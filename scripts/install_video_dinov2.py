"""Install the user's DINOv2 video release asset into the local models directory."""

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

RELEASE = (
    "https://github.com/sujaydevadiga7055-ops/Multi-modal/releases/download/"
    "image-model-v1/deepshield-dinov2-ten-more-epochs.zip"
)
SHA256 = "0f6ff78d20cdc0047723c03c37218e7423b455e655663ea757f3452c86e5739d"
FILES = ("preprocessor/preprocessor_config.json", "final.pth")


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "models" / "video_dinov2"
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary)
        archive = staging / "model.zip"
        with urlopen(RELEASE, timeout=120) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise RuntimeError("The downloaded model ZIP did not match the verified release.")
        with ZipFile(archive) as bundle:
            for name in FILES:
                output = staging / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as source, output.open("wb") as target:
                    shutil.copyfileobj(source, target)
        for name in FILES:
            output = destination / name
            output.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(output)
    print(f"Installed: {destination / 'final.pth'}")


if __name__ == "__main__":
    main()
