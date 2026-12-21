"""Fetch small, labeled public demo sets to audit pretrained detectors."""
import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

TRUFOR = "grip-unina/TruFor/ae54475df6f41a491d7615100feb19263dec13f7/test_docker/images"
PSCC = "proteus1991/PSCC-Net/53e5ff77d8dc5feddda060cd085f9b765761f816/sample"
CNN = "peterwang512/CNNDetection/ea0b5622365e3a9cd31d1b54b6b5971131a839ab/examples"
GENIMAGE = "GenImage-Dataset/GenImage/746781bfa446619e1a4629726eb98d5e69c18240/generator_codes/stable-diffusion-main/assets"
INTEL = "intel-iot-devkit/sample-videos/57978890822836f2b4743852f04f62fc511757e4"
GENCONVIT = "erprogs/GenConViT/2c1d0bd7eecea94926595781a744e3f4b8b55290/sample_prediction_data"

ASSETS = {
    "image": [
        ("real", "", f"{TRUFOR}/pristine1.jpg"),
        ("real", "", f"{TRUFOR}/pristine2.jpg"),
        ("real", "", f"{CNN}/real.png"),
        ("real", "", "scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png"),
        ("edited", "TruFor-demo-tamper", f"{TRUFOR}/tampered1.png"),
        ("edited", "TruFor-demo-tamper", f"{TRUFOR}/tampered2.png"),
        ("edited", "PSCC-demo-splice", f"{PSCC}/splice1.png"),
        ("edited", "PSCC-demo-copy-move", f"{PSCC}/copymove2.png"),
        ("AI-generated", "CNNDetection-demo", f"{CNN}/fake.png"),
        ("AI-generated", "Stable-Diffusion-demo", f"{GENIMAGE}/a-painting-of-a-fire.png"),
        ("AI-generated", "Stable-Diffusion-demo", f"{GENIMAGE}/a-photograph-of-a-fire.png"),
        ("AI-generated", "Stable-Diffusion-demo", f"{GENIMAGE}/a-shirt-with-a-fire-printed-on-it.png"),
    ],
    "video": [
        ("real", "", f"{INTEL}/head-pose-face-detection-male.mp4"),
        ("real", "", f"{INTEL}/head-pose-face-detection-female.mp4"),
        ("real", "", f"{INTEL}/bolt-detection.mp4"),
        ("manipulated", "GenConViT-demo", f"{GENCONVIT}/0017_fake.mp4.mp4"),
        ("manipulated", "GenConViT-demo", f"{GENCONVIT}/0048_fake.mp4.mp4"),
    ],
}


def download(modality, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, generator, link in ASSETS[modality]:
        url = f"https://raw.githubusercontent.com/{link}"
        name = Path(link).name
        repo = "/".join(link.split("/")[:2])
        with urlopen(url, timeout=45) as response:
            data = response.read(32 * 1024 * 1024 + 1)
        if len(data) > 32 * 1024 * 1024 or data.startswith(b"version https://git-lfs"):
            raise ValueError(f"Unexpected public demo asset size or LFS pointer: {url}")
        original_sha = hashlib.sha256(data).hexdigest()
        transform = ""
        if link.startswith(GENIMAGE):
            # Each official demo PNG is a 6-column contact sheet. Keep one tile without grid edges.
            with Image.open(BytesIO(data)) as grid:
                if grid.size != (1550, 260):
                    raise ValueError(f"Unexpected GenImage contact sheet dimensions: {name}")
                with BytesIO() as output:
                    grid.crop((260, 2, 516, 258)).save(output, format="PNG")
                    data = output.getvalue()
            transform = "crop x=260:516 y=2:258"
        target = directory / name
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Existing media differs from upstream: {target}")
        target.write_bytes(data)
        rows.append({
            "path": name, "modality": modality, "label": label, "split": "test",
            "group": repo, "source": f"{repo}/{name}", "generator": generator,
            "dataset": "public-repository-demo-pilot", "url": url, "sha256": hashlib.sha256(data).hexdigest(),
            "upstream_sha256": original_sha, "transform": transform,
        })
    with (directory / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=ASSETS)
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    download(args.modality, args.directory)
