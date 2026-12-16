"""Adverse weather simulation for LumiDrive.

Implements the five weather conditions applied consistently across temporal windows:
- clear: unchanged
- rain: 350 random slanted streaks redrawn per frame, slight blur, brightness -20%
- fog: Koschmieder atmospheric scattering model I = J*t + A*(1-t), t = exp(-beta*d)
- night: darkened, blue tint, two blurred headlights
- transition: first frames clear, last two frames rainy
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

WeatherType = Literal["clear", "rain", "fog", "night", "transition"]
WEATHER_TYPES: tuple[WeatherType, ...] = ("clear", "rain", "fog", "night", "transition")


def _ensure_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB image in [0, 1] float or [0, 255] uint8 to uint8."""
    if frame.dtype == np.uint8:
        return frame.copy()
    if frame.max() <= 1.0 + 1e-5:
        return np.clip(frame * 255.0, 0, 255).astype(np.uint8)
    return np.clip(frame, 0, 255).astype(np.uint8)


def simulate_rain_frame(
    frame: np.ndarray,
    rng: np.random.Generator,
    intensity: float = 1.0,
) -> np.ndarray:
    """Apply rain to a single RGB uint8 frame.

    Draws 350 slanted streaks (scaled by intensity), applies slight Gaussian blur,
    and reduces brightness by 20% at intensity=1.0.
    """
    img = _ensure_uint8(frame).astype(np.float32)
    h, w = img.shape[:2]
    intensity = float(np.clip(intensity, 0.0, 1.5))
    if intensity <= 0.0:
        return img.astype(np.uint8)

    # Brightness -20% at intensity=1.0
    brightness_scale = max(0.4, 1.0 - 0.20 * intensity)
    img *= brightness_scale

    # Slight blur
    ksize = 3
    img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=0.7 * max(intensity, 0.2))

    # 350 random slanted streaks redrawn per frame
    num_streaks = int(round(350 * intensity))
    streak_layer = np.zeros((h, w), dtype=np.float32)
    xs = rng.integers(0, w, size=num_streaks)
    ys = rng.integers(0, h, size=num_streaks)
    lengths = rng.integers(max(6, int(0.05 * h)), max(12, int(0.11 * h)), size=num_streaks)
    # Slant angle roughly +10 to +18 degrees from vertical
    dx_vals = (lengths * rng.uniform(0.18, 0.32, size=num_streaks)).astype(np.int32)
    alphas = rng.uniform(0.25, 0.55, size=num_streaks)

    for x0, y0, length, dx, alpha in zip(xs, ys, lengths, dx_vals, alphas):
        x1 = int(x0 + dx)
        y1 = int(y0 + length)
        cv2.line(streak_layer, (int(x0), int(y0)), (x1, y1), float(alpha), thickness=1, lineType=cv2.LINE_AA)

    streak_rgb = np.repeat(streak_layer[:, :, None], 3, axis=2) * 225.0
    out = img * (1.0 - np.clip(streak_layer[:, :, None] * 0.45, 0.0, 0.6)) + streak_rgb * 0.55
    return np.clip(out, 0, 255).astype(np.uint8)


def simulate_fog_frame(
    frame: np.ndarray,
    intensity: float = 1.0,
    beta: float = 2.2,
    airlight: float = 215.0,
) -> np.ndarray:
    """Apply Koschmieder fog model: I = J*t + A*(1-t), t = exp(-beta*d).

    Depth proxy d increases monotonically from 0 at image bottom to 1 at image top.
    """
    img = _ensure_uint8(frame).astype(np.float32)
    h, w = img.shape[:2]
    intensity = float(np.clip(intensity, 0.0, 1.5))
    if intensity <= 0.0:
        return img.astype(np.uint8)

    eff_beta = beta * intensity
    # Linear-perspective depth proxy: 0 at bottom (y=h-1), 1 at top (y=0)
    y_norm = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    # Slight horizon emphasis (bottom foreground clearer, upper road/sky denser)
    d = np.power(y_norm, 1.15)
    t = np.exp(-eff_beta * d)
    t = np.broadcast_to(t, (h, w))[:, :, None]

    out = img * t + airlight * (1.0 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


def simulate_night_glare_frame(
    frame: np.ndarray,
    rng: np.random.Generator,
    intensity: float = 1.0,
    headlight_centers: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> np.ndarray:
    """Apply night glare: darkened scene, blue tint, and two blurred headlights."""
    img = _ensure_uint8(frame).astype(np.float32)
    h, w = img.shape[:2]
    intensity = float(np.clip(intensity, 0.0, 1.5))
    if intensity <= 0.0:
        return img.astype(np.uint8)

    # Darken scene & apply cool blue night tint (RGB order)
    dark_factor = max(0.18, 1.0 - 0.65 * intensity)
    img = img * dark_factor
    tint = np.array(
        [1.0 - 0.18 * min(intensity, 1.0), 1.0 - 0.06 * min(intensity, 1.0), 1.0 + 0.25 * min(intensity, 1.0)],
        dtype=np.float32,
    )
    img = img * tint[None, None, :]

    # Two blurred oncoming/ego headlights in upper-mid road region
    if headlight_centers is None:
        cy = float(rng.uniform(0.42, 0.50) * h)
        cx_mid = float(rng.uniform(0.38, 0.62) * w)
        spread = float(rng.uniform(0.055, 0.085) * w)
        headlight_centers = ((cx_mid - spread, cy), (cx_mid + spread, cy))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    glare = np.zeros((h, w), dtype=np.float32)
    sigma_x = max(6.0, 0.055 * w)
    sigma_y = max(5.0, 0.075 * h)

    for cx, cy in headlight_centers:
        dist2 = ((xx - cx) / sigma_x) ** 2 + ((yy - cy) / sigma_y) ** 2
        halo = np.exp(-0.5 * dist2)
        core = np.exp(-2.5 * dist2)
        glare += 0.65 * halo + 0.90 * core

    glare = np.clip(glare * intensity, 0.0, 1.4)[:, :, None]
    # Warm-white headlight bloom
    glare_color = np.array([255.0, 245.0, 215.0], dtype=np.float32)[None, None, :]
    out = img + glare * glare_color * 0.72
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_weather_to_window(
    frames: np.ndarray | list[np.ndarray],
    weather: WeatherType,
    seed: int | None = None,
    intensity: float = 1.0,
) -> list[np.ndarray]:
    """Apply a weather condition consistently across a sequence of T RGB uint8 frames.

    Args:
        frames: Sequence of T RGB images of shape (H, W, 3).
        weather: One of clear, rain, fog, night, transition.
        seed: Optional random seed for deterministic streak / headlight placement.
        intensity: Weather severity multiplier (1.0 matches paper defaults).

    Returns:
        List of T RGB uint8 numpy arrays of shape (H, W, 3).
    """
    if weather not in WEATHER_TYPES:
        raise ValueError(f"Unsupported weather '{weather}'. Expected one of {WEATHER_TYPES}.")

    frame_list = [_ensure_uint8(f) for f in frames]
    num_frames = len(frame_list)
    if num_frames == 0:
        return []

    rng = np.random.default_rng(seed)

    if weather == "clear":
        return frame_list

    if weather == "rain":
        return [simulate_rain_frame(f, rng=rng, intensity=intensity) for f in frame_list]

    if weather == "fog":
        return [simulate_fog_frame(f, intensity=intensity) for f in frame_list]

    if weather == "night":
        h, w = frame_list[0].shape[:2]
        cy = float(rng.uniform(0.42, 0.50) * h)
        cx_mid = float(rng.uniform(0.38, 0.62) * w)
        spread = float(rng.uniform(0.055, 0.085) * w)
        # Keep headlight positions consistent with slight frame-to-frame drift
        out = []
        for idx, f in enumerate(frame_list):
            drift = (idx - num_frames / 2.0) * 0.8
            centers = ((cx_mid - spread + drift, cy), (cx_mid + spread + drift, cy))
            out.append(simulate_night_glare_frame(f, rng=rng, intensity=intensity, headlight_centers=centers))
        return out

    # transition: first frames clear, last two frames rainy
    out = []
    rain_start = max(0, num_frames - 2)
    for idx, f in enumerate(frame_list):
        if idx < rain_start:
            out.append(f)
        else:
            out.append(simulate_rain_frame(f, rng=rng, intensity=intensity))
    return out


class WeatherSimulator:
    """Stateful/configurable wrapper for window-consistent weather simulation."""

    def __init__(self, intensity: float = 1.0) -> None:
        self.intensity = intensity

    def __call__(
        self,
        frames: np.ndarray | list[np.ndarray],
        weather: WeatherType,
        seed: int | None = None,
        intensity: float | None = None,
    ) -> list[np.ndarray]:
        eff_intensity = self.intensity if intensity is None else intensity
        return apply_weather_to_window(frames, weather=weather, seed=seed, intensity=eff_intensity)

