"""Inference, clip storage, weather preview, and overlay encoding for LumiDrive backend."""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ml.data.masks import TARGET_HEIGHT, TARGET_WIDTH
from ml.data.weather import WEATHER_TYPES, WeatherType, apply_weather_to_window
from ml.models.lumidrive import LumiDriveConfig, LumiDriveNet

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _encode_png_base64(arr: np.ndarray, mode: str = "RGB") -> str:
    """Encode an RGB or RGBA uint8 numpy array as a data-URI PNG string."""
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _mask_to_rgba(mask: np.ndarray, color_rgb: tuple[int, int, int], alpha: int = 215) -> np.ndarray:
    """Convert a binary {0, 1} mask into an RGBA overlay image."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    fg = mask > 0
    rgba[fg, 0] = color_rgb[0]
    rgba[fg, 1] = color_rgb[1]
    rgba[fg, 2] = color_rgb[2]
    rgba[fg, 3] = alpha
    return rgba


def _composite_overlay(
    rgb: np.ndarray,
    lane_mask: np.ndarray,
    driv_mask: np.ndarray,
) -> np.ndarray:
    """Blend drivable (emerald) and lane (cyan) masks onto an RGB frame."""
    canvas = rgb.astype(np.float32).copy()
    driv_fg = driv_mask > 0
    lane_fg = lane_mask > 0
    canvas[driv_fg] = canvas[driv_fg] * 0.62 + np.array([16.0, 185.0, 129.0]) * 0.38
    canvas[lane_fg] = canvas[lane_fg] * 0.25 + np.array([56.0, 189.0, 248.0]) * 0.75
    return np.clip(canvas, 0, 255).astype(np.uint8)


class ClipStore:
    """Resolves bundled sample clips and user-uploaded driving clips."""

    def __init__(
        self,
        samples_dir: str | Path = "data/samples",
        uploads_dir: str | Path = "data/uploads",
    ) -> None:
        self.samples_dir = Path(samples_dir)
        self.uploads_dir = Path(uploads_dir)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def list_samples(self) -> list[dict[str, Any]]:
        manifest_path = self.samples_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        with manifest_path.open("r", encoding="utf-8") as fh:
            items = json.load(fh)
        enriched = []
        for item in items:
            thumb_path = self.samples_dir / item["thumbnail"]
            thumb_b64 = ""
            if thumb_path.is_file():
                bgr = cv2.imread(str(thumb_path), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb = cv2.resize(rgb, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
                    thumb_b64 = _encode_png_base64(rgb, mode="RGB")
            enriched.append({**item, "thumbnail_b64": thumb_b64})
        return enriched

    def _resolve_clip_dir(self, clip_id: str) -> Path:
        safe_id = Path(clip_id).name
        if safe_id != clip_id or not safe_id:
            raise ValueError(f"Invalid clip_id '{clip_id}'.")
        sample_dir = self.samples_dir / safe_id
        if sample_dir.is_dir():
            return sample_dir
        upload_dir = self.uploads_dir / safe_id
        if upload_dir.is_dir():
            return upload_dir
        raise FileNotFoundError(f"Clip '{clip_id}' was not found.")

    def load_clip_frames(
        self,
        clip_id: str,
        width: int = TARGET_WIDTH,
        height: int = TARGET_HEIGHT,
    ) -> list[np.ndarray]:
        clip_dir = self._resolve_clip_dir(clip_id)
        frame_paths = sorted(
            p for p in clip_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(frame_paths) < 4:
            raise ValueError(
                f"Clip '{clip_id}' contains only {len(frame_paths)} frames; at least 4 consecutive frames are required."
            )
        frames: list[np.ndarray] = []
        for fp in frame_paths:
            bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != width or rgb.shape[0] != height:
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
        if len(frames) < 4:
            raise ValueError(f"Clip '{clip_id}' has fewer than 4 readable image frames.")
        return frames

    def save_uploaded_images(self, files_data: list[tuple[str, bytes]]) -> dict[str, Any]:
        if len(files_data) < 4:
            raise ValueError(
                f"Received {len(files_data)} image(s). Please upload a video or at least 4 images."
            )
        clip_id = f"upload_{uuid.uuid4().hex[:10]}"
        clip_dir = self.uploads_dir / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        saved_frames: list[np.ndarray] = []
        for idx, (filename, raw) in enumerate(sorted(files_data, key=lambda x: x[0]), start=1):
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"File '{filename}' could not be decoded as a valid image.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_small = cv2.resize(rgb, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(clip_dir / f"{idx:03d}.jpg"), cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR))
            saved_frames.append(rgb_small)

        return {
            "clip_id": clip_id,
            "num_frames": len(saved_frames),
            "thumbnail_b64": _encode_png_base64(saved_frames[0], mode="RGB"),
        }

    def save_uploaded_video(self, filename: str, raw: bytes, max_frames: int = 24) -> dict[str, Any]:
        clip_id = f"upload_{uuid.uuid4().hex[:10]}"
        clip_dir = self.uploads_dir / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        suffix = Path(filename).suffix or ".mp4"
        temp_video = clip_dir / f"source{suffix}"
        temp_video.write_bytes(raw)

        cap = cv2.VideoCapture(str(temp_video))
        if not cap.isOpened():
            temp_video.unlink(missing_ok=True)
            raise ValueError(f"Video file '{filename}' could not be opened.")

        decoded: list[np.ndarray] = []
        try:
            while len(decoded) < max_frames:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                rgb_small = cv2.resize(rgb, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
                decoded.append(rgb_small)
        finally:
            cap.release()
            temp_video.unlink(missing_ok=True)

        if len(decoded) < 4:
            raise ValueError(
                f"Video '{filename}' yielded only {len(decoded)} frame(s); at least 4 frames are required."
            )

        for idx, rgb in enumerate(decoded, start=1):
            cv2.imwrite(str(clip_dir / f"{idx:03d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        return {
            "clip_id": clip_id,
            "num_frames": len(decoded),
            "thumbnail_b64": _encode_png_base64(decoded[0], mode="RGB"),
        }


class InferenceEngine:
    """Loads baseline and LumiDrive checkpoints (or demo-mode fallback) for web inference."""

    def __init__(self, checkpoints_dir: str | Path = "checkpoints") -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, tuple[LumiDriveNet, bool]] = {}

    def _get_model(self, name: str) -> tuple[LumiDriveNet, bool]:
        if name in self._models:
            return self._models[name]

        ckpt_path = self.checkpoints_dir / f"{name}_best.pt"
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            cfg = LumiDriveConfig.from_dict(ckpt["config"])
            model = LumiDriveNet(cfg).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._models[name] = (model, True)
            logger.info("Loaded trained checkpoint '%s' onto %s.", ckpt_path, self.device)
            return model, True

        # Fallback: demo-mode untrained architecture so the app still runs cleanly without checkpoints
        if name == "baseline":
            cfg = LumiDriveConfig(window_size=1, use_convgru=False, use_attention_gate=False, use_temporal_loss=False)
        else:
            cfg = LumiDriveConfig(window_size=4, use_convgru=True, use_attention_gate=True)
        model = LumiDriveNet(cfg).to(self.device)
        model.eval()
        self._models[name] = (model, False)
        logger.warning("Checkpoint '%s' missing; running '%s' in demo weights mode.", ckpt_path, name)
        return model, False

    def reload_models(self) -> None:
        self._models.clear()

    @torch.inference_mode()
    def _run_single_model(
        self,
        model_name: str,
        weathered_frames: list[np.ndarray],
    ) -> dict[str, Any]:
        model, ckpt_loaded = self._get_model(model_name)
        t_win = model.config.window_size

        # Convert frames [N, H, W, 3] -> [N, 3, H, W] float32 in [0, 1]
        arr = np.stack(weathered_frames, axis=0).astype(np.float32) / 255.0
        tensor_seq = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).to(self.device)

        per_frame_outputs: list[dict[str, Any]] = []
        lane_probs_seq: list[torch.Tensor] = []

        t0 = time.perf_counter()
        for t in range(len(weathered_frames)):
            if t_win == 1:
                win = tensor_seq[t : t + 1].unsqueeze(0)  # [1, 1, 3, H, W]
            else:
                # Left-pad early frames by repeating frame 0
                indices = [max(0, t - (t_win - 1 - k)) for k in range(t_win)]
                win = tensor_seq[indices].unsqueeze(0)  # [1, T, 3, H, W]

            out = model(win)
            lane_prob = F.softmax(out["lane_logits"].float(), dim=1)[0, 1]  # [H, W]
            driv_prob = F.softmax(out["drivable_logits"].float(), dim=1)[0, 1]  # [H, W]
            lane_probs_seq.append(lane_prob.cpu())

            lane_mask = (lane_prob >= 0.5).cpu().numpy().astype(np.uint8)
            driv_mask = (driv_prob >= 0.5).cpu().numpy().astype(np.uint8)

            lane_rgba = _mask_to_rgba(lane_mask, color_rgb=(56, 189, 248), alpha=220)
            driv_rgba = _mask_to_rgba(driv_mask, color_rgb=(16, 185, 129), alpha=150)
            comp_rgb = _composite_overlay(weathered_frames[t], lane_mask, driv_mask)

            per_frame_outputs.append(
                {
                    "frame_index": t,
                    "lane_mask_b64": _encode_png_base64(lane_rgba, mode="RGBA"),
                    "drivable_mask_b64": _encode_png_base64(driv_rgba, mode="RGBA"),
                    "composite_b64": _encode_png_base64(comp_rgb, mode="RGB"),
                    "lane_coverage_pct": round(100.0 * float(lane_mask.mean()), 2),
                    "drivable_coverage_pct": round(100.0 * float(driv_mask.mean()), 2),
                }
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_frame_ms = elapsed_ms / max(1, len(weathered_frames))

        # Per-step flicker index: 100 * mean(|P_t - P_{t-1}|)
        flicker_series: list[float] = [0.0]
        for t in range(1, len(lane_probs_seq)):
            step_flicker = float(100.0 * torch.abs(lane_probs_seq[t] - lane_probs_seq[t - 1]).mean().item())
            flicker_series.append(round(step_flicker, 4))

        mean_flicker = (
            round(float(np.mean(flicker_series[1:])), 4)
            if len(flicker_series) > 1
            else 0.0
        )

        return {
            "model": model_name,
            "checkpoint_loaded": ckpt_loaded,
            "param_count": model.count_parameters(),
            "latency_ms_per_frame": round(per_frame_ms, 2),
            "latency_ms_total": round(elapsed_ms, 2),
            "mean_flicker": mean_flicker,
            "flicker_series": flicker_series,
            "frames": per_frame_outputs,
        }

    def infer_clip(
        self,
        frames: list[np.ndarray],
        weather: WeatherType,
        model_choice: str = "both",
        intensity: float = 1.0,
    ) -> dict[str, Any]:
        if weather not in WEATHER_TYPES:
            raise ValueError(f"Unsupported weather '{weather}'. Must be one of {WEATHER_TYPES}.")
        if model_choice not in ("baseline", "lumidrive", "both"):
            raise ValueError("model must be 'baseline', 'lumidrive', or 'both'.")

        weathered = apply_weather_to_window(frames, weather=weather, seed=42, intensity=intensity)
        input_frames_b64 = [_encode_png_base64(f, mode="RGB") for f in weathered]

        models_to_run = ["baseline", "lumidrive"] if model_choice == "both" else [model_choice]
        results = {m: self._run_single_model(m, weathered) for m in models_to_run}

        return {
            "weather": weather,
            "intensity": intensity,
            "num_frames": len(weathered),
            "device": str(self.device),
            "input_frames_b64": input_frames_b64,
            "results": results,
        }

