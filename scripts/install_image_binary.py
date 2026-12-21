"""Install the released epoch-10 binary image checkpoint and its vision encoder."""

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import snapshot_download


RELEASE = (
    "https://github.com/sujaydevadiga7055-ops/Multi-modal/releases/download/"
    "image-model-v1/finalimagemodelepoch10.zip"
)
SHA256 = "64f5cfb9a0ce80bb005603c6ab8323dc7735864b854226027dee87c07c3865b6"
FILES = ("best.pth", "preprocessor/preprocessor_config.json")


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "models" / "image_binary"
    with TemporaryDirectory() as temporary:
        archive = Path(temporary) / "model.zip"
        with urlopen(RELEASE, timeout=120) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != SHA256:
            raise RuntimeError("The image checkpoint ZIP did not match the verified release.")
        with ZipFile(archive) as bundle:
            for name in FILES:
                output = destination / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as source, output.open("wb") as target:
                    shutil.copyfileobj(source, target)

    snapshot_download(
        "openai/clip-vit-large-patch14",
        revision="32bd64288804d66eefd0ccbe215aa642df71cc41",
        allow_patterns=["config.json", "model.safetensors"],
        local_dir=destination / "clip",
    )


if __name__ == "__main__":
    main()
