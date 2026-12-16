import React, { useEffect, useState } from "react";
import { CloudFog, CloudLightning, CloudRain, MoonStar, Sun } from "lucide-react";
import { fetchSamples, fetchWeatherGallery } from "../api";
import type { SampleClip, WeatherType } from "../types";

const WEATHER_SPECS: Array<{
  id: WeatherType;
  title: string;
  formula: string;
  params: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  {
    id: "clear",
    title: "Clear",
    formula: "I(x, y) = J(x, y)",
    params: "Baseline RGB input resized to 320×180, normalized to [0, 1].",
    icon: Sun,
  },
  {
    id: "rain",
    title: "Rain",
    formula: "I = (1 - α)·Blur(0.8·J) + α·Streaks",
    params: "350 slanted streaks redrawn per frame, 3×3 Gaussian blur, brightness -20%.",
    icon: CloudRain,
  },
  {
    id: "fog",
    title: "Fog (Koschmieder)",
    formula: "I = J·t + A·(1 - t),  t = exp(-β·d)",
    params: "β = 2.2, Airlight A = 215, depth proxy d increases from bottom (0) to top (1).",
    icon: CloudFog,
  },
  {
    id: "night",
    title: "Night Glare",
    formula: "I = DarkBlueTint(J) + HeadlightBloom(x, y)",
    params: "Darkened (×0.35), blue channel boost, two Gaussian oncoming headlight halos.",
    icon: MoonStar,
  },
  {
    id: "transition",
    title: "Weather Transition",
    formula: "t < T - 2: Clear,   t ≥ T - 2: Rain",
    params: "First frames of the window stay clear; last 2 frames abruptly switch to rain.",
    icon: CloudLightning,
  },
];

export const WeatherLabPage: React.FC = () => {
  const [samples, setSamples] = useState<SampleClip[]>([]);
  const [clipId, setClipId] = useState<string>("");
  const [intensity, setIntensity] = useState<number>(1.0);
  const [gallery, setGallery] = useState<Record<WeatherType, string> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchSamples()
      .then((list) => {
        setSamples(list);
        if (list.length > 0) setClipId(list[0].id);
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!clipId) return;
    setLoading(true);
    fetchWeatherGallery(clipId, intensity)
      .then((g) => {
        setGallery(g);
        setError(null);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, [clipId, intensity]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Weather Lab
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Side-by-side comparison of all five physics-inspired weather corruptions on the same driving frame.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4 rounded-xl border border-slate-200 bg-white px-4 py-2.5 dark:border-slate-800 dark:bg-slate-900">
          <label className="text-xs font-medium text-slate-700 dark:text-slate-300">
            Scene:
            <select
              value={clipId}
              onChange={(e) => setClipId(e.target.value)}
              className="ml-2 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs dark:border-slate-700 dark:bg-slate-950"
            >
              {samples.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
            <span>Intensity ({intensity.toFixed(2)}×)</span>
            <input
              type="range"
              min={0.2}
              max={1.5}
              step={0.05}
              value={intensity}
              onChange={(e) => setIntensity(Number(e.target.value))}
              className="w-28 accent-brand-600"
            />
          </label>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/50 dark:text-rose-200">
          {error}
        </div>
      )}

      <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
        {WEATHER_SPECS.map((spec) => {
          const Icon = spec.icon;
          const imgSrc = gallery?.[spec.id];
          return (
            <article
              key={spec.id}
              className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900"
            >
              <div className="aspect-[16/9] w-full bg-slate-100 dark:bg-slate-950">
                {loading || !imgSrc ? (
                  <div className="h-full w-full animate-pulse bg-slate-200 dark:bg-slate-800" />
                ) : (
                  <img src={imgSrc} alt={`${spec.title} weather sample`} className="h-full w-full object-cover" />
                )}
              </div>
              <div className="p-4 space-y-2">
                <div className="flex items-center gap-2">
                  <Icon className="h-4 w-4 text-brand-500" />
                  <h2 className="text-sm font-bold text-slate-900 dark:text-white">{spec.title}</h2>
                </div>
                <div className="rounded-lg bg-slate-100 px-2.5 py-1.5 font-mono text-[11px] text-slate-800 dark:bg-slate-950 dark:text-slate-200">
                  {spec.formula}
                </div>
                <p className="text-xs leading-relaxed text-slate-600 dark:text-slate-300">{spec.params}</p>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
};

