"""Download named upstream video checkpoints; no remote model code is executed."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.download_models import fetch_verified

HF_REPOS = {"gend": "yermandy/GenD_CLIP_L_14", "videomae": "MCG-NJU/videomae-base-finetuned-kinetics"}
DFDC_SHA = "9db77ab9318863e2f8ab287c8eb83c2232584b82dc2fb41f1d614ddd7900cccb"
DFDC_URL = ("https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/"
            "final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_hashes(directory):
    return {path.name: file_sha(path) for path in sorted(directory.iterdir())
            if path.is_file() and not path.name.startswith(".")} if directory.is_dir() else {}


def download(root, kinds, revisions):
    from huggingface_hub import HfApi, snapshot_download

    for kind in kinds:
        target = root / kind
        target.mkdir(parents=True, exist_ok=True)
        if kind == "efficientnet":
            fetch_verified("dfdc-b7.pth", DFDC_URL, DFDC_SHA, target)
            continue
        provenance = target / "provenance.json"
        prior = json.loads(provenance.read_text()).get("revision") if provenance.is_file() else None
        info = HfApi().model_info(HF_REPOS[kind], revision=revisions.get(kind) or prior)
        files = {item.rfilename for item in info.siblings}
        weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        needed = ["config.json", weight]
        if kind == "videomae":
            needed.append("preprocessor_config.json")
        if not set(needed).issubset(files):
            raise ValueError(f"Incomplete upstream snapshot for {HF_REPOS[kind]}.")
        snapshot_download(HF_REPOS[kind], revision=info.sha, allow_patterns=needed, local_dir=target)
        provenance.write_text(json.dumps({"repository": HF_REPOS[kind], "revision": info.sha,
                                           "weight": weight}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--candidate", choices=(*HF_REPOS, "efficientnet"), action="append", required=True)
    parser.add_argument("--revisions", type=Path)
    options = parser.parse_args()
    revisions = json.loads(options.revisions.read_text()) if options.revisions and options.revisions.is_file() else {}
    download(options.directory, options.candidate, revisions)
    for kind in options.candidate:
        path = options.directory / kind / "provenance.json"
        if path.is_file():
            revisions[kind] = json.loads(path.read_text())["revision"]
    if options.revisions:
        options.revisions.write_text(json.dumps(revisions, indent=2) + "\n")
