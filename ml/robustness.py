"""Deterministic media perturbations for held-out robustness evaluation."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image


@contextmanager
def stress_file(path, modality, stress):
    if stress == "none":
        yield path
        return
    with TemporaryDirectory(prefix="deepshield-eval-") as directory:
        root = Path(directory)
        if modality == "image":
            output = root / "stressed.jpg"
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((640, 640))
                image.save(output, quality=45)
        else:
            common = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2",
                      "-protocol_whitelist", "file", "-i", str(path)]
            if modality == "video":
                output = root / "stressed.mp4"
                scale = ["-vf", "scale=max(2\\,trunc(iw/4)*2):max(2\\,trunc(ih/4)*2)"] if stress == "resize" else ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
                settings = ["-map", "0:v:0", "-an", *scale, "-c:v", "libx264",
                            "-threads", "2", "-crf", "18" if stress == "resize" else "34", "-pix_fmt", "yuv420p"]
            elif stress == "noise":
                output = root / "stressed.wav"
                settings = ["-f", "lavfi", "-i", "anoisesrc=c=white:a=0.015:r=16000:seed=42",
                            "-filter_complex", "[0:a:0][1:a]amix=inputs=2:duration=first:normalize=0",
                            "-ac", "1", "-ar", "16000"]
            else:
                output = root / "stressed.mp3"
                settings = ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k"]
            subprocess.run([*common, *settings, "-t", "180", str(output)],
                           check=True, capture_output=True, timeout=90)
        yield output
