from io import BytesIO
import math
from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.main import app, container_signature
from ml.manifest import read_manifest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_DB", str(tmp_path / "results.sqlite3"))
    monkeypatch.setenv("DEEPSHIELD_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("DEEPSHIELD_METRICS", str(tmp_path / "metrics.json"))
    with TestClient(app) as client:
        yield client


def png():
    output = BytesIO()
    Image.new("RGB", (16, 16)).save(output, format="PNG")
    return output.getvalue()


def test_registry_and_missing_checkpoint(client):
    assert client.get("/health").json() == {"status": "ok", "available_models": 0}
    assert not any(model["available"] for model in client.get("/api/models").json())
    assert client.get("/api/metrics").json()["status"] == "unavailable"
    response = client.post("/api/analyze/image", files={"file": ("test.png", png(), "image/png")})
    assert response.status_code == 503
    assert "image_model_3class_v2.pth" in response.json()["detail"]
    assert client.get("/api/history").json() == []


def test_invalid_and_oversize_uploads(client, monkeypatch):
    assert client.post("/api/analyze/image", files={"file": ("a", b"n/a", "text/plain")}).status_code == 415
    assert client.post("/api/analyze/image", files={"file": ("a.png", b"corrupt", "image/png")}).status_code == 422
    assert client.post("/api/analyze/video", files={"file": ("a.mp4", b"corrupt", "video/mp4")}).status_code == 422
    monkeypatch.setenv("DEEPSHIELD_MAX_BYTES", "100")
    assert client.post("/api/analyze/image", files={"file": ("a.png", b"x" * 101, "image/png")}).status_code == 413
    assert client.post("/api/analyze/image", files={"file": ("a.png", b"x" * 70000, "image/png")}).status_code == 413
    requests = iter([b"x" * 35000, b"x" * 35000])
    headers = {"Content-Type": "multipart/form-data; boundary=test"}
    body = iter([b"--test\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n\r\n", *requests, b"\r\n--test--\r\n"])
    assert client.post("/api/analyze/image", headers=headers, content=body).status_code == 413


@pytest.mark.parametrize(("fake_score", "expected"), [(0.49, "real"), (0.51, "AI-generated")])
def test_binary_clip_returns_higher_score(client, tmp_path, monkeypatch, fake_score, expected):
    monkeypatch.delenv("DEEPSHIELD_IMAGE_MODEL", raising=False)
    checkpoint = tmp_path / "models" / "image_binary" / "best.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    scores = {"AI-generated": fake_score, "real": 1 - fake_score}

    def predict(image, path):
        assert path == checkpoint
        return scores

    monkeypatch.setattr("ml.image_binary.predict", predict)
    response = client.post("/api/analyze/image", files={"file": ("test.png", png(), "image/png")})
    assert response.status_code == 200
    result = response.json()
    assert result["predicted_class"] == expected
    assert result["probabilities"] == scores
    assert result["calibrated"] is False


def test_history_and_report_with_injected_service_result(client, monkeypatch):
    def score(path, media, checkpoint):
        assert path.is_file() and media == "image"
        return {"real": 0.52, "AI-generated": 0.42, "edited": 0.06}, [], []
    monkeypatch.setattr("backend.main.score_file", score)
    response = client.post("/api/analyze/image", files={"file": ("test.png", png(), "image/png")})
    assert response.status_code == 200
    result = response.json()
    assert result["predicted_class"] == "inconclusive"
    identifier = result["id"]
    assert client.get("/api/history").json() == [result]
    assert client.get(f"/api/analysis/{identifier}").json() == result
    download = client.get(f"/api/reports/{identifier}")
    assert download.json() == result
    assert download.headers["content-disposition"].startswith("attachment")


def test_local_signup_login_and_logout(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_AUTH_MODE", "local")
    origin = {"Origin": "http://localhost:3000"}
    credentials = {"email": "tester@example.test", "password": "a strong test password"}
    signup = {**credentials, "name": "Local Tester"}

    assert client.get("/api/history").status_code == 401
    assert client.post("/api/auth/signup", json=signup).status_code == 403
    assert client.post("/api/auth/signup", json=signup, headers=origin).status_code == 201
    assert client.post("/api/auth/signup", json=signup, headers=origin).status_code == 409
    assert client.get("/api/auth/session").status_code == 401
    wrong = {**credentials, "password": "wrong"}
    assert client.post("/api/auth/login", json=wrong, headers=origin).status_code == 401
    oversized = {**credentials, "password": "private-password" * 12}
    rejected = client.post("/api/auth/login", json=oversized, headers=origin)
    assert rejected.status_code == 422
    assert oversized["password"] not in rejected.text

    logged_in = client.post("/api/auth/login", json=credentials, headers=origin)
    assert logged_in.status_code == 200
    assert "HttpOnly" in logged_in.headers["set-cookie"]
    assert logged_in.headers["cache-control"] == "private, no-store"
    assert client.get("/api/auth/session").json()["email"] == credentials["email"]
    assert client.get("/api/history").json() == []

    monkeypatch.setattr("backend.main.score_file", lambda *args: ({"real": 0.9}, [], []))
    result = client.post("/api/analyze/image", headers=origin,
                         files={"file": ("test.png", png(), "image/png")})
    assert result.status_code == 200
    assert client.get("/api/history").json() == [result.json()]
    assert client.post("/api/auth/logout", headers=origin).status_code == 204
    assert client.get("/api/history").status_code == 401

    other = {"email": "other@example.test", "password": "another test password"}
    assert client.post("/api/auth/signup", json={**other, "name": "Other"}, headers=origin).status_code == 201
    assert client.post("/api/auth/login", json=other, headers=origin).status_code == 200
    assert client.get("/api/history").json() == []
    assert client.get(f"/api/reports/{result.json()['id']}").status_code == 404


def test_account_history_is_private(client, monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_REQUIRE_AUTH", "1")
    token = "integration-test-token-with-at-least-32-characters"
    monkeypatch.setenv("DEEPSHIELD_AUTH_PROXY_TOKEN", token)

    def headers(user):
        return {"x-deepshield-user": user, "x-deepshield-proxy-token": token}

    first = headers("user_AccountA")
    other = headers("user_AccountB")
    assert client.get("/api/history").status_code == 401
    assert client.get("/api/history", headers={"x-deepshield-user": "user_AccountA"}).status_code == 401
    assert client.get("/api/history", headers=headers("user_../outside")).status_code == 401
    assert client.get("/health").status_code == 200

    monkeypatch.setattr("backend.main.score_file", lambda *args: ({"real": 0.9}, [], []))
    response = client.post("/api/analyze/image", headers=first,
                           files={"file": ("test.png", png(), "image/png")})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    result = response.json()
    assert client.get("/api/history", headers=first).json() == [result]
    assert client.get("/api/history", headers=other).json() == []
    for route in ("analysis", "reports"):
        url = f"/api/{route}/{result['id']}"
        assert client.get(url, headers=first).status_code == 200
        assert client.get(url, headers=other).status_code == 404

    monkeypatch.delenv("DEEPSHIELD_REQUIRE_AUTH")
    assert client.get("/api/history", headers=first).status_code == 503
    assert client.get("/api/history").json() == []


def test_manifest_rejects_source_leakage(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"a")
    (tmp_path / "b.wav").write_bytes(b"b")
    manifest = tmp_path / "media.csv"
    manifest.write_text(
        "path,modality,label,split,group,source,generator,dataset\n"
        "a.wav,audio,real,train,speaker1,original,,benchmark\n"
        "b.wav,audio,manipulated,test,speaker2,original,synth,benchmark\n"
    )
    with pytest.raises(ValueError, match="source .* leaks"):
        read_manifest(manifest, tmp_path, "audio")


def test_container_signatures():
    assert container_signature(b"RIFF\x00\x00\x00\x00WAVE")
    assert container_signature(b"\x00\x00\x00\x12ftypisom")
    assert not container_signature(b"#EXTM3U\nfile:///etc/passwd")


def test_real_aasist_checkpoint(client, tmp_path, monkeypatch):
    checkpoint = ROOT / "models/AASIST.pth"
    if not checkpoint.is_file():
        pytest.skip("Download the upstream AASIST checkpoint to run CPU inference.")
    monkeypatch.setenv("DEEPSHIELD_MODEL_DIR", str(checkpoint.parent))
    monkeypatch.setenv("DEEPSHIELD_AUDIO_MODEL", "aasist")
    wav = tmp_path / "signal.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(wav)], check=True)
    response = client.post("/api/analyze/audio", files={"file": ("signal.wav", wav.read_bytes(), "audio/wav")})
    assert response.status_code == 200, response.text
    assert math.isclose(sum(response.json()["probabilities"].values()), 1.0)
    assert response.json()["timeline"]


@pytest.mark.parametrize(("margin", "expected"), [(0.05, "real"), (0.2, "fake"), (0.1, "inconclusive")])
def test_lfcc_audio_uses_checkpoint_cutoff(client, tmp_path, monkeypatch, margin, expected):
    import numpy as np

    checkpoint = tmp_path / "models/deepshield-audio-lfcc-tuned.npz"
    checkpoint.parent.mkdir()
    np.savez(checkpoint, mean=np.zeros(60), scale=np.ones(60), weight=np.zeros((1, 60)),
             bias=np.array([margin]), cutoff=0.1)
    monkeypatch.delenv("DEEPSHIELD_AUDIO_MODEL", raising=False)
    wav = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    "-ac", "1", str(wav)], check=True)
    response = client.post("/api/analyze/audio", files={"file": ("tone.wav", wav.read_bytes(), "audio/wav")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["model"] == "Tuned LFCC audio detector"
    assert result["predicted_class"] == expected


@pytest.mark.parametrize(("real", "ai", "label", "confidence"), [
    (0.72, 0.28, "real", 0.72),
    (0.49, 0.51, "AI-generated", 0.51),
    (0.50, 0.50, "inconclusive", None),
])
def test_dinov2_uses_higher_score(client, tmp_path, monkeypatch, real, ai, label, confidence):
    checkpoint = tmp_path / "models/video_dinov2/final.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    monkeypatch.delenv("DEEPSHIELD_VIDEO_MODEL", raising=False)
    monkeypatch.setattr(
        "backend.main.score_file",
        lambda *_: ({"real": real, "AI-generated": ai}, [], []),
    )

    response = client.post("/api/analyze/video", files={"file": ("clip.mp4", b"clip", "video/mp4")})
    assert response.status_code == 200
    result = response.json()
    assert result["model"] == "Fine-tuned DINOv2 video detector"
    assert result["predicted_class"] == label
    assert result["confidence"] == confidence
    assert result["probabilities"] == {"real": real, "AI-generated": ai}


def test_real_video_face_checkpoint(client, tmp_path, monkeypatch):
    checkpoint = ROOT / "models/meso4Incep_best.pth"
    if not checkpoint.is_file():
        pytest.skip("Download DeepfakeBench checkpoint to run CPU inference.")
    from ml.forensics import face_model
    model = face_model(checkpoint)
    assert not model.training
    monkeypatch.setenv("DEEPSHIELD_MODEL_DIR", str(checkpoint.parent))
    monkeypatch.setenv("DEEPSHIELD_VIDEO_MODEL", "legacy")
    video = tmp_path / "no-face.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=128x128:r=25:d=1",
                    "-c:v", "libx264", "-threads", "2", str(video)], check=True)
    response = client.post("/api/analyze/video", files={"file": ("no-face.mp4", video.read_bytes(), "video/mp4")})
    assert response.status_code == 200, response.text
    assert response.json()["predicted_class"] == "inconclusive"
    assert response.json()["probabilities"] == {}
