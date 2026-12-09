"""Install verified FSD and PSCC-Net image detector artifacts for research use."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from scripts.download_models import fetch_verified

FSD_REV = "5b317a00251988b5ec5a47317f4d82e5bdfd009d"
PSCC_REV = "53e5ff77d8dc5feddda060cd085f9b765761f816"
FSD_WEIGHTS = {
    "config.json": "7cc34433045adb998762e00de7de25c50f9c1e10dbac1c18899c6c63c4cfafe4",
    "fre.pt": "d95b9c50837dbf7b660bbefa20cdaa5db5e59601a9d6544573c10e78e04906bb",
    "fsd_transforms.pt": "1e87d792b413101e58d9de71551182a1fab8b879ca6f6ba9780b6adcb9a5a699",
    "gmm.pt": "0f9fa030a3d5816266d0329fd0fb614b65e322d4bda6d083613c713bfe9bc829",
}
PSCC_WEIGHTS = {
    "HRNet.pth": "d3b21edc4930187a6801cc818bd7b999fb5d8078d8f2e2193572e91ea5160096",
    "DetectionHead.pth": "a17581e8a3489a360257a266ca9b2db1b7c9b43337fbcc4aeb8d751f593f66f5",
}


def unpack(archive, upstream_prefix, destination, members):
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for member in members:
            data = source.read(f"{upstream_prefix}/{member}")
            target = destination / Path(member).name
            # PSCC's standalone classifier uses a relative import in the isolated package.
            if target.name == "detection_head.py":
                data = data.replace(b"from models.seg_hrnet_config", b"from .seg_hrnet_config")
            if target.name == "seg_hrnet.py":
                data = data.replace(b"np.int(", b"int(")
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Existing file differs from pinned source: {target}")
            target.write_bytes(data)


def install(directory, pscc_only=False):
    archives = directory / "source"
    fsd_repo = "ductai199x/Forensic-Self-Descriptions-CVPR25"
    pscc_repo = "proteus1991/PSCC-Net"
    if not pscc_only:
        fetch_verified("fsd.zip", f"https://codeload.github.com/{fsd_repo}/zip/{FSD_REV}",
                       "88243b0d182ecbbd97c3e2fe3a71cde817f285e90608c0cb2b1094d031c64794", archives)
        unpack(archives / "fsd.zip", f"Forensic-Self-Descriptions-CVPR25-{FSD_REV}", directory / "fsd",
               ["LICENSE", *(f"fsd/{name}.py" for name in ("__init__", "detector", "fre", "gmm", "projection",
                                                         "fsd_computation", "attribution", "weights"))])
        for filename, digest in FSD_WEIGHTS.items():
            fetch_verified(filename, f"https://github.com/{fsd_repo}/releases/download/v1.2.0/{filename}",
                           digest, directory / "weights")
    fetch_verified("pscc.zip", f"https://codeload.github.com/{pscc_repo}/zip/{PSCC_REV}",
                   "817d699d74b216b40b9d568798b0f312e91961c3a2867863e33818b9a4803aec", archives)
    unpack(archives / "pscc.zip", f"PSCC-Net-{PSCC_REV}", directory / "pscc",
           ["LICENSE", "models/seg_hrnet.py", "models/seg_hrnet_config.py", "models/detection_head.py"])
    for filename, digest in PSCC_WEIGHTS.items():
        name = Path(filename).stem
        fetch_verified(filename, f"https://raw.githubusercontent.com/{pscc_repo}/{PSCC_REV}/checkpoint/{name}_checkpoint/{filename}",
                       digest, directory / "weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models/image_forensics"))
    parser.add_argument("--accept-fsd-noncommercial", action="store_true",
                        help="Accept the upstream FSD CC BY-NC-SA 4.0 license.")
    parser.add_argument("--pscc-only", action="store_true", help="Install only MIT-licensed PSCC-Net.")
    args = parser.parse_args()
    if not args.pscc_only and not args.accept_fsd_noncommercial:
        parser.error("FSD uses CC BY-NC-SA 4.0. Use --accept-fsd-noncommercial for licensed research use.")
    install(args.directory, args.pscc_only)
