"""FastAPI server for LumiDrive: clip upload, weather preview, side-by-side inference, results, and live training."""

from __future__ import annotations

import json
import logging
import queue
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.inference import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    ClipStore,
    InferenceEngine,
    _encode_png_base64,
)
from backend.training_manager import TrainingManager
from ml.data.weather import WEATHER_TYPES, WeatherType, apply_weather_to_window

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
FRONTEND_DIST = Path("frontend/dist")

app = FastAPI(
    title="LumiDrive API",
    description=(
        "REST and SSE API for LumiDrive: temporal multi-task road perception "
        "(lane markings + ego drivable region) under adverse weather conditions."
    ),
    version="1.0.0",
    openapi_tags=[
        {"name": "clips", "description": "Sample clip discovery, uploads, and weather previews"},
        {"name": "inference", "description": "Baseline vs LumiDrive side-by-side inference"},
        {"name": "experiments", "description": "Stored benchmark tables, ablations, and figures"},
        {"name": "training", "description": "Optional live training start/stop and SSE metrics stream"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

clip_store = ClipStore()
inference_engine = InferenceEngine()
training_manager = TrainingManager()


class WeatherPreviewRequest(BaseModel):
    clip_id: str = Field(..., description="Sample or uploaded clip identifier.")
    weather: Literal["clear", "rain", "fog", "night", "transition"] = Field("clear")
    intensity: float = Field(1.0, ge=0.0, le=1.5)
    frame_index: int = Field(0, ge=0)


class InferRequest(BaseModel):
    clip_id: str = Field(..., description="Sample or uploaded clip identifier.")
    weather: Literal["clear", "rain", "fog", "night", "transition"] = Field("rain")
    model: Literal["baseline", "lumidrive", "both"] = Field("both")
    intensity: float = Field(1.0, ge=0.0, le=1.5)


class TrainStartRequest(BaseModel):
    config_name: Literal[
        "lumidrive",
        "baseline",
        "ablation_no_convgru",
        "ablation_no_temporal",
        "ablation_no_attention",
        "ablation_no_consistency",
    ] = "lumidrive"
    epochs: int = Field(3, ge=1, le=20)
    batch_size: int = Field(4, ge=1, le=16)
    seed: int = Field(0, ge=0)
    data_dir: str = Field("data/synthetic_tusimple")


@app.get("/api/health", tags=["clips"])
def health_check() -> dict[str, str]:
    """Check backend readiness and torch device availability."""
    return {
        "status": "ok",
        "device": str(inference_engine.device),
    }


@app.get("/api/samples", tags=["clips"])
def list_samples() -> dict[str, object]:
    """List bundled driving demo clips ready for instant inference."""
    samples = clip_store.list_samples()
    return {"samples": samples}


@app.post("/api/upload", tags=["clips"])
async def upload_clip(files: list[UploadFile] = File(...)) -> dict[str, object]:
    """Upload either a single video file or 4+ sequential driving frame images."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    if len(files) == 1:
        single = files[0]
        ext = Path(single.filename or "").suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            raw = await single.read()
            try:
                return clip_store.save_uploaded_video(single.filename or "clip.mp4", raw)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise HTTPException(
            status_code=400,
            detail=(
                f"Single file '{single.filename}' is not a supported video ({sorted(VIDEO_EXTENSIONS)}). "
                "Upload a video or 4+ image frames."
            ),
        )

    image_payloads: list[tuple[str, bytes]] = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image file '{f.filename}'. Allowed: {sorted(IMAGE_EXTENSIONS)}.",
            )
        image_payloads.append((f.filename or "frame.jpg", await f.read()))

    try:
        return clip_store.save_uploaded_images(image_payloads)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/weather/preview", tags=["clips"])
def weather_preview(req: WeatherPreviewRequest) -> dict[str, object]:
    """Render a live preview of the selected weather condition and intensity on a clip frame."""
    try:
        frames = clip_store.load_clip_frames(req.clip_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    idx = min(req.frame_index, len(frames) - 1)
    if req.weather == "transition":
        # Preview the rainy end frame of a transition window alongside the clear start frame
        weathered = apply_weather_to_window(frames[:4], weather="transition", seed=42, intensity=req.intensity)
        preview_frame = weathered[-1]
    else:
        weathered = apply_weather_to_window([frames[idx]], weather=req.weather, seed=42, intensity=req.intensity)
        preview_frame = weathered[0]

    return {
        "clip_id": req.clip_id,
        "weather": req.weather,
        "intensity": req.intensity,
        "preview_b64": _encode_png_base64(preview_frame, mode="RGB"),
    }


@app.get("/api/weather/gallery/{clip_id}", tags=["clips"])
def weather_gallery(clip_id: str, intensity: float = 1.0) -> dict[str, object]:
    """Generate all 5 simulated weather conditions on the same frame for the Weather Lab."""
    try:
        frames = clip_store.load_clip_frames(clip_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gallery = {}
    for w in WEATHER_TYPES:
        weathered = apply_weather_to_window(frames[:4], weather=w, seed=42, intensity=intensity)
        gallery[w] = _encode_png_base64(weathered[-1], mode="RGB")

    return {"clip_id": clip_id, "intensity": intensity, "gallery": gallery}


@app.post("/api/infer", tags=["inference"])
def run_inference(req: InferRequest) -> dict[str, object]:
    """Run Baseline and/or LumiDrive on a clip under a chosen simulated weather condition."""
    try:
        frames = clip_store.load_clip_frames(req.clip_id)
        return inference_engine.infer_clip(
            frames=frames,
            weather=req.weather,
            model_choice=req.model,
            intensity=req.intensity,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/results", tags=["experiments"])
def get_results() -> dict[str, object]:
    """Return stored experiment metrics, ablation tables, Welch t-tests, and figure paths."""
    exp_path = RESULTS_DIR / "experiments.json"
    if not exp_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="No experiment results found yet. Run `python -m ml.eval.experiments` first.",
        )
    with exp_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    figures_dir = RESULTS_DIR / "figures"
    figures = (
        sorted(p.name for p in figures_dir.glob("*.png"))
        if figures_dir.is_dir()
        else []
    )
    csvs = sorted(p.name for p in RESULTS_DIR.glob("*.csv"))
    return {
        **data,
        "figures": [f"/api/results/figures/{name}" for name in figures],
        "csv_exports": [f"/api/results/csv/{name}" for name in csvs],
    }


@app.get("/api/results/figures/{filename}", tags=["experiments"])
def get_result_figure(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = RESULTS_DIR / "figures" / safe
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Figure '{safe}' not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/api/results/csv/{filename}", tags=["experiments"])
def get_result_csv(filename: str) -> FileResponse:
    safe = Path(filename).name
    path = RESULTS_DIR / safe
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"CSV '{safe}' not found.")
    return FileResponse(path, media_type="text/csv", filename=safe)


@app.post("/api/train", tags=["training"])
def start_training(req: TrainStartRequest) -> dict[str, object]:
    """Start an optional background training job whose progress streams via GET /api/train/stream."""
    try:
        return training_manager.start(
            config_name=req.config_name,
            epochs=req.epochs,
            batch_size=req.batch_size,
            seed=req.seed,
            data_dir=req.data_dir,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/train/stop", tags=["training"])
def stop_training() -> dict[str, object]:
    """Request graceful early stop of the running training job."""
    return training_manager.stop()


@app.get("/api/train/status", tags=["training"])
def training_status() -> dict[str, object]:
    """Get current training job status and completed epoch history."""
    return training_manager.get_status()


@app.get("/api/train/stream", tags=["training"])
def stream_training() -> StreamingResponse:
    """Server-Sent Events (SSE) stream of live training loss and validation IoU metrics."""
    q = training_manager.subscribe()

    def _event_gen():
        try:
            while True:
                try:
                    event = q.get(timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            training_manager.unsubscribe(q)

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


if (FRONTEND_DIST / "index.html").is_file():
    @app.get("/{path:path}", include_in_schema=False)
    def serve_frontend(path: str) -> FileResponse:
        frontend_root = FRONTEND_DIST.resolve()
        requested_file = (frontend_root / path).resolve()
        if frontend_root not in requested_file.parents and requested_file != frontend_root:
            requested_file = frontend_root / "index.html"
        if not requested_file.is_file():
            requested_file = frontend_root / "index.html"
        return FileResponse(requested_file)

