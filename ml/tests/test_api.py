"""Integration tests for Phase 4 FastAPI backend endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import cv2

from backend.main import app, clip_store
from ml.data.prepare_tusimple import generate_bundled_samples


def test_api_samples_preview_infer_and_upload(tmp_path: Path) -> None:
    """Verify /api/health, /api/samples, /api/weather/preview, /api/infer, and /api/upload."""
    # Ensure samples exist in a temporary samples dir for isolated testing
    samples_dir = tmp_path / "samples"
    uploads_dir = tmp_path / "uploads"
    generate_bundled_samples(samples_dir=samples_dir)
    clip_store.samples_dir = samples_dir
    clip_store.uploads_dir = uploads_dir
    uploads_dir.mkdir(parents=True, exist_ok=True)

    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    samples_resp = client.get("/api/samples")
    assert samples_resp.status_code == 200
    samples = samples_resp.json()["samples"]
    assert len(samples) >= 4
    first_clip_id = samples[0]["id"]

    # Weather preview
    prev_resp = client.post(
        "/api/weather/preview",
        json={"clip_id": first_clip_id, "weather": "fog", "intensity": 1.0, "frame_index": 0},
    )
    assert prev_resp.status_code == 200
    assert prev_resp.json()["preview_b64"].startswith("data:image/png;base64,")

    # Side-by-side inference
    infer_resp = client.post(
        "/api/infer",
        json={"clip_id": first_clip_id, "weather": "rain", "model": "both", "intensity": 1.0},
    )
    assert infer_resp.status_code == 200
    payload = infer_resp.json()
    assert payload["num_frames"] >= 4
    assert "baseline" in payload["results"]
    assert "lumidrive" in payload["results"]
    assert len(payload["results"]["lumidrive"]["frames"]) == payload["num_frames"]

    # Upload 4 synthetic image frames
    files = []
    for i in range(4):
        img = np.full((180, 320, 3), 80 + i * 10, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        files.append(("files", (f"f_{i:02d}.jpg", buf.tobytes(), "image/jpeg")))

    up_resp = client.post("/api/upload", files=files)
    assert up_resp.status_code == 200
    up_id = up_resp.json()["clip_id"]
    assert up_resp.json()["num_frames"] == 4

    # Error handling: fewer than 4 images -> 400
    bad_up = client.post("/api/upload", files=files[:2])
    assert bad_up.status_code == 400

    # Error handling: unknown clip_id -> 404
    bad_infer = client.post(
        "/api/infer",
        json={"clip_id": "nonexistent_clip", "weather": "clear", "model": "both"},
    )
    assert bad_infer.status_code == 404
    assert up_id.startswith("upload_")

