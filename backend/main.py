"""Local-first media analysis API. Uploaded bytes are transient."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
import re
from secrets import compare_digest
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.datastructures import Headers, MutableHeaders

from backend import accounts

LFCC_AUDIO_CHECKPOINT = "deepshield-audio-lfcc-tuned.npz"
DINOV2_VIDEO_CHECKPOINT = "video_dinov2/final.pth"

Media = Literal["image", "audio", "video"]
app = FastAPI(title="DeepShield AI", version="2.0.0")
WORKERS = BoundedSemaphore(2)
app.include_router(accounts.router)


@dataclass(frozen=True)
class Model:
    file: str
    name: str
    version: str
    limit: str


MODELS = {
    "image": Model("image_model_3class_v2.pth", "ResNet18 image classifier", "legacy-contract", "Three-class image score. Spatial localization is unavailable."),
    "audio": Model("AASIST.pth", "AASIST speech anti-spoofing", "a04c986", "Speech only. Window aggregation and energy screening are application additions."),
    "video": Model("meso4Incep_best.pth", "DeepfakeBench MesoInception4", "v1.0.1", "Noncommercial face-forgery model. Frontal faces are required. General synthetic video and audio are outside this model’s scope."),
}
TYPES = {
    "image": {"image/jpeg", "image/png", "image/webp"},
    "audio": {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/ogg", "audio/flac", "audio/x-flac", "audio/mp4", "audio/x-m4a", "audio/m4a", "audio/aac", "audio/opus", "audio/amr", "video/mp4", "video/mpeg", "video/3gpp", "audio/3gpp", "application/ogg", "application/mp4"},
    "video": {"video/mp4", "video/quicktime", "video/x-msvideo", "video/webm", "application/mp4"},
}


class TimeScore(BaseModel):
    time: float = Field(ge=0)
    score: float = Field(ge=0, le=1)


class Result(BaseModel):
    id: UUID
    media: Media
    predicted_class: str
    confidence: float | None
    probabilities: dict[str, float]
    calibrated: bool
    model: str
    version: str
    processing_ms: float
    findings: list[str]
    timeline: list[TimeScore]
    limitations: list[str]
    grad_cam: str | None = None


def model_for(media):
    image_adapter = os.getenv("DEEPSHIELD_IMAGE_MODEL")
    model_dir = Path(os.getenv("DEEPSHIELD_MODEL_DIR", "models"))
    if media == "image" and (image_adapter == "clip-binary" or (
        image_adapter is None and (model_dir / "image_binary/best.pth").is_file()
    )):
        return Model("image_binary/best.pth", "Fine-tuned CLIP image detector", "1",
                     "Compares genuine and AI-generated images. Performance depends on source and generator.")

    if media == "image" and (image_adapter == "vision-fusion" or (
        image_adapter is None and (model_dir / "image_foundation.pth").is_file()
    )):
        return Model("image_foundation.pth", "Pretrained vision forensic classifier", "1",
                     "Coverage depends on the validated encoder combination and image sources.")

    if media == "image" and os.getenv("DEEPSHIELD_IMAGE_MODEL") == "fsd-pscc":
        return Model("image_fsd_pscc.json", "FSD + PSCC-Net forensic ensemble", "1",
                     "Research-use image detector. Coverage depends on the data used to fit the three-class head.")
    video_adapter = os.getenv("DEEPSHIELD_VIDEO_MODEL")
    if media == "video" and (video_adapter == "dinov2" or (
        video_adapter is None and (model_dir / DINOV2_VIDEO_CHECKPOINT).is_file()
    )):
        return Model(DINOV2_VIDEO_CHECKPOINT, "Fine-tuned DINOv2 video detector", "10 additional epochs",
                     "Analyzes sampled video frames. Performance depends on source and generator.")
    if media == "video" and video_adapter == "video-foundation":
        return Model("video_foundation.pth", "Full-frame video forensic classifier", "1",
                     "Video-level authenticity estimates depend on the training sources and generators.")
    if media == "video" and os.getenv("DEEPSHIELD_VIDEO_MODEL") == "r3d":
        return Model("video_r3d18.pth", "R3D-18 full-frame temporal detector", "1",
                     "Scores contiguous clips with or without faces. Coverage depends on training data.")
    if media == "video" and os.getenv("DEEPSHIELD_VIDEO_MODEL") == "xception":
        return Model("xception_best.pth", "DeepfakeBench Xception", "v1.0.1",
                     "Noncommercial facial forgery model. Requires usable frontal faces.")
    audio_adapter = os.getenv("DEEPSHIELD_AUDIO_MODEL")
    if media == "audio" and (audio_adapter == "lfcc" or (
        audio_adapter is None and (model_dir / LFCC_AUDIO_CHECKPOINT).is_file()
    )):
        return Model(LFCC_AUDIO_CHECKPOINT, "Tuned LFCC audio detector", "1",
                     "Analyzes speech. Performance varies across voices and recording conditions.")
    if media == "audio" and audio_adapter == "xlsr":
        return Model("audio_xlsr.pth", "XLS-R speech authenticity detector", "1",
                     "Speech only. Coverage depends on training data.")

    if media == "video" and os.getenv("DEEPSHIELD_VIDEO_MODEL") == "resnet-gru":
        return Model("video_resnet_gru.pth", "ResNet18 + temporal GRU", "1",
                     "Uses sampled full frames. Coverage depends on the training data. Audio is excluded.")
    if media == "audio" and os.getenv("DEEPSHIELD_AUDIO_MODEL") == "asvspoof5":
        return Model("AASIST-ASVspoof5.pth", "AASIST ASVspoof5 baseline", "fe23d30",
                     "Speech only. Window aggregation and energy screening are application additions.")
    if media == "audio" and os.getenv("DEEPSHIELD_AUDIO_MODEL") == "legacy-onnx":
        return Model("best_model.onnx", "Windowed speech ONNX classifier", "legacy-contract",
                     "Speech only. Window scores are exploratory.")
    return MODELS[media]


def artifact(model):
    return Path(os.getenv("DEEPSHIELD_MODEL_DIR", "models")) / model.file


class UploadLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope["method"] != "POST"
                or not scope["path"].startswith("/api/analyze/")):
            await self.app(scope, receive, send)
            return
        maximum = int(os.getenv("DEEPSHIELD_MAX_BYTES", "52428800")) + 64 * 1024
        announced = dict(scope["headers"]).get(b"content-length")
        if announced and (not announced.isdigit() or int(announced) > maximum):
            response = JSONResponse({"detail": "Upload exceeds the configured size limit."}, status_code=413)
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > maximum:
                raise HTTPException(413, "Upload exceeds the configured size limit.")
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(UploadLimitMiddleware)


class WorkspaceAuthMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        user = headers.get("x-deepshield-user")
        token = headers.get("x-deepshield-proxy-token")
        local = accounts.local_enabled()
        try:
            if local:
                request = Request(scope)
                if request.method not in ("GET", "HEAD", "OPTIONS"):
                    accounts.check_origin(request)
                if scope["path"] not in accounts.PUBLIC_PATHS:
                    from starlette.concurrency import run_in_threadpool
                    account = await run_in_threadpool(accounts.account_for, request.cookies.get(accounts.COOKIE))
                    if account is None:
                        raise HTTPException(401, "Sign in to continue.")
                    user = account["id"]
                else:
                    user = None
            elif os.getenv("DEEPSHIELD_REQUIRE_AUTH") == "1":
                trusted = os.getenv("DEEPSHIELD_AUTH_PROXY_TOKEN", "")
                if len(trusted) < 32 or not trusted.isascii():
                    raise HTTPException(503, "Authentication setup is incomplete.")
                if not token or not token.isascii() or not compare_digest(token, trusted):
                    raise HTTPException(401, "Sign in to continue.")
                if not user or not re.fullmatch(r"user_[A-Za-z0-9]{1,100}", user):
                    raise HTTPException(401, "Sign in to continue.")
            elif user is not None or token is not None:
                raise HTTPException(503, "Backend authentication is disabled.")
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, status_code=exc.status_code)(scope, receive, send)
            return

        scope.setdefault("state", {})["workspace_user"] = user

        async def send_private(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "private, no-store"
            await send(message)

        await self.app(scope, receive, send_private if local or user else send)


app.add_middleware(WorkspaceAuthMiddleware)


def models_status():
    return [
        {"id": media, "name": model.name, "version": model.version,
         "checkpoint": model.file, "available": artifact(model).is_file(), "limitation": model.limit}
        for media in MODELS for model in [model_for(media)]
    ]


def connect(user=None):
    path = Path(os.getenv("DEEPSHIELD_DB", "var/deepshield.sqlite3"))
    if user:
        path = path.with_name(f"{path.stem}-accounts") / f"{user}.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
    return db


def public_result(result):
    if result["media"] == "video":
        if result["predicted_class"] == "manipulated":
            result["predicted_class"] = "fake"
        scores = result["probabilities"]
        if "manipulated" in scores:
            scores["fake"] = scores.pop("manipulated")
    return result


def read_result(analysis_id, user=None):
    with closing(connect(user)) as db:
        row = db.execute("SELECT result FROM analyses WHERE id = ?", (str(analysis_id),)).fetchone()
    if row is None:
        raise HTTPException(404, "Analysis was not found.")
    return public_result(json.loads(row[0]))


def copy_media(upload, path):
    maximum = int(os.getenv("DEEPSHIELD_MAX_BYTES", "52428800"))
    size = 0
    with path.open("wb") as target:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > maximum:
                raise HTTPException(413, "Upload exceeds the configured size limit.")
            target.write(chunk)
    if not size:
        raise HTTPException(422, "Upload is empty.")


def container_signature(header):
    return (
        header.startswith((b"OggS", b"fLaC", b"ID3", b"#!AMR", b"\x1a\x45\xdf\xa3"))
        or (len(header) >= 2 and header[0] == 255 and header[1] & 224 == 224)
        or (header.startswith(b"RIFF") and header[8:12] in (b"WAVE", b"AVI "))
        or header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide")
    )


def probe(path, media):
    with path.open("rb") as source:
        if not container_signature(source.read(16)):
            raise ValueError("Media container signature was not recognized.")
    process = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
         "format=duration:stream=codec_type,width,height", "-of", "json", str(path)],
        capture_output=True, timeout=15,
    )
    if process.returncode:
        raise ValueError("Media container could not be decoded.")
    info = json.loads(process.stdout)
    streams = [stream for stream in info.get("streams", []) if stream["codec_type"] == media]
    if not streams:
        raise ValueError(f"The file contains no {media} stream.")
    duration = float(info.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or not 0 < duration <= 180:
        raise ValueError("Provide a media file with a duration of up to 180 seconds.")
    if media == "video" and any(stream.get("width", 0) * stream.get("height", 0) > 8_294_400 for stream in streams):
        raise ValueError("Video dimensions exceed the 8.3-megapixel frame limit.")
    return duration


@contextmanager
def scoring_image(path, checkpoint):
    with Image.open(path) as image:
        if image.format not in {"JPEG", "PNG", "WEBP"} or image.width * image.height > 25_000_000:
            raise ValueError("Use a JPEG, PNG or WebP image up to 25 megapixels.")
        image.load()
        require_checkpoint(checkpoint)
        yield image


def score_file(path, media, checkpoint):
    """Validate and score a local file through the same path used for requests."""
    if media == "image":
        with scoring_image(path, checkpoint) as image:
            if checkpoint.name == "best.pth" and checkpoint.parent.name == "image_binary":
                from ml.image_binary import predict
                return predict(image, checkpoint), [], []
            if checkpoint.name == "image_foundation.pth":
                from ml.image_foundation import predict
                return predict(image, checkpoint), [], []
            if checkpoint.name == "image_fsd_pscc.json":
                from ml.image_ensemble import predict
                return predict(image, checkpoint), [], []
            from image_predictor import predict_image
            return predict_image(image, checkpoint)["probabilities"], [], []
    duration = probe(path, media)
    require_checkpoint(checkpoint)
    if media == "audio" and checkpoint.name in {"AASIST.pth", "AASIST-ASVspoof5.pth"}:
        from ml.forensics import predict_speech
        return predict_speech(path, checkpoint)
    if media == "audio" and checkpoint.name == LFCC_AUDIO_CHECKPOINT:
        from ml.audio_lfcc import predict
        return predict(path, checkpoint)
    if media == "audio" and checkpoint.name == "audio_xlsr.pth":
        from ml.xlsr import predict
        return predict(path, checkpoint)
    if media == "video" and checkpoint.name == "final.pth" and checkpoint.parent.name == "video_dinov2":
        from ml.video_dinov2 import predict
        return predict(path, checkpoint)
    if media == "video" and checkpoint.name == "video_foundation.pth":
        from ml.video_foundation import predict
        return predict(path, duration, checkpoint)
    if media == "video" and checkpoint.name == "video_r3d18.pth":
        from ml.temporal import predict
        scores, timeline = predict(path, duration, checkpoint)
        return scores, timeline, [f"Scored {len(timeline)} full-frame temporal clips."]
    if media == "video" and checkpoint.name in {"meso4Incep_best.pth", "xception_best.pth"}:
        from ml.forensics import predict_faces
        return predict_faces(path, duration, checkpoint)
    if media == "audio":
        from audio_predictor import predict_audio
        result = predict_audio(path, checkpoint)
        score = result["synthetic_score"]
        if score is None:
            return {}, [], ["No window passed the minimum signal-energy check."]
        return {"real": 1 - score, "manipulated": score}, result["timeline"], [
            f"Scored {result['segments']} windows over {duration:.2f} seconds.",
        ]
    from ml.video import predict_video
    scores, timeline = predict_video(path, duration, checkpoint)
    return scores, timeline, [f"Scored {len(timeline)} sampled frames."]


@lru_cache(maxsize=6)
def load_calibration(path, checkpoint):
    from ml.calibration import from_file
    return from_file(path, checkpoint)


def require_checkpoint(path):
    if not path.is_file():
        raise HTTPException(503, f"Model checkpoint unavailable. Install {path.name} and restart DeepShield AI.")


@app.get("/health")
def health():
    return {"status": "ok", "available_models": sum(item["available"] for item in models_status())}


@app.get("/api/models")
def list_models():
    return models_status()


@app.post("/api/analyze/{media}", response_model=Result, response_model_exclude_unset=True)
def analyze(media: Media, request: Request, file: UploadFile = File(...), grad_cam: bool = Form(False)):
    if file.content_type and file.content_type != "application/octet-stream" and file.content_type not in TYPES[media]:
        raise HTTPException(415, f"Unsupported MIME type for {media}.")
    if not WORKERS.acquire(blocking=False):
        raise HTTPException(429, "Analysis capacity is busy. Try again shortly.")
    model = model_for(media)
    start = perf_counter()
    checkpoint = artifact(model)
    binary_image = media == "image" and model.file == "image_binary/best.pth"
    overlay = None
    binary_video = media == "video" and model.file == DINOV2_VIDEO_CHECKPOINT
    binary_audio = media == "audio" and model.file == LFCC_AUDIO_CHECKPOINT
    try:
        with TemporaryDirectory(prefix="deepshield-") as directory:
            path = Path(directory) / "upload"
            copy_media(file, path)
            if grad_cam and binary_image:
                from ml.image_binary import predict_with_grad_cam
                with scoring_image(path, checkpoint) as image:
                    scores, overlay = predict_with_grad_cam(image, checkpoint)
                timeline = []
                findings = [] if overlay else ["Grad-CAM found no regions supporting the predicted class."]
            else:
                scores, timeline, findings = score_file(path, media, checkpoint)
    except (ValueError, UnidentifiedImageError, Image.DecompressionBombError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(422, "Media could not be processed within the supported format or resource limits.") from exc
    except HTTPException:
        raise
    except Exception as exc:
        import logging
        logging.getLogger(__name__).exception("Analysis failed for %s", media)
        raise HTTPException(503, "The model or media decoder could not process this request.") from exc
    finally:
        WORKERS.release()

    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
        raise HTTPException(503, "The model returned invalid scores.")
    calibrated = False
    threshold = 0.65
    score_limitation = "Scores are uncalibrated. The 0.65 abstention threshold is provisional."
    if binary_image:
        threshold = 0.5
        score_limitation = "Scores are uncalibrated. The higher-scoring class is returned."
    sidecar = checkpoint.with_name(f"{checkpoint.name}.calibration.json")
    if sidecar.is_file() and not (binary_image or binary_video or binary_audio):
        try:
            from ml.calibration import apply_calibration
            calibration = load_calibration(sidecar, checkpoint)
            threshold = calibration.threshold
            scores = apply_calibration(scores, calibration)
            calibrated = bool(scores)
            score_limitation = "File scores use validation-fitted calibration. Timeline scores are uncalibrated."
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(503, "The model calibration file is invalid.") from exc
    label = max(scores, key=scores.__getitem__) if scores else "inconclusive"
    confidence = scores.get(label)
    if binary_video or binary_audio:
        if confidence == 0.5:
            label, confidence = "inconclusive", None
        score_limitation = "Scores are uncalibrated. A tie is inconclusive."
    elif confidence is None or confidence < threshold:
        label = "inconclusive"
    if media == "video" and "manipulated" in scores:
        scores = {"real": scores["real"], "fake": scores["manipulated"]}
        if label == "manipulated":
            label = "fake"
    result = Result(
        id=uuid4(), media=media, predicted_class=label, confidence=confidence,
        probabilities=scores, calibrated=calibrated, model=model.name, version=model.version,
        processing_ms=round((perf_counter() - start) * 1000, 2), findings=findings,
        timeline=timeline, limitations=[
            model.limit,
            score_limitation,
            "Probabilistic forensic analysis cannot establish authenticity on its own.",
        ],
    )
    with closing(connect(request.state.workspace_user)) as db, db:
        db.execute("INSERT INTO analyses VALUES (?, ?)", (str(result.id), result.model_dump_json(exclude_unset=True)))
    if overlay is not None:
        result.grad_cam = overlay
    return result


@app.get("/api/analysis/{analysis_id}")
def analysis(analysis_id: UUID, request: Request):
    return read_result(analysis_id, request.state.workspace_user)


@app.get("/api/history")
def history(request: Request, limit: int = Query(25, ge=1, le=100)):
    with closing(connect(request.state.workspace_user)) as db:
        rows = db.execute("SELECT result FROM analyses ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    return [public_result(json.loads(row[0])) for row in rows]


@app.get("/api/reports/{analysis_id}")
def report(analysis_id: UUID, request: Request):
    return JSONResponse(read_result(analysis_id, request.state.workspace_user), headers={
        "Content-Disposition": f'attachment; filename="deepshield-{analysis_id}.json"'
    })


@app.get("/api/metrics")
def metrics():
    path = Path(os.getenv("DEEPSHIELD_METRICS", "reports/local/metrics.json"))
    if not path.is_file():
        return {"status": "unavailable", "reason": "No independent evaluation report has been installed."}
    return json.loads(path.read_text(encoding="utf-8"))
