import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  ChevronLeft,
  ChevronRight,
  CloudFog,
  CloudLightning,
  CloudRain,
  Eye,
  MoonStar,
  Pause,
  Play,
  SlidersHorizontal,
  Sun,
  Upload,
  Zap,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchSamples,
  fetchWeatherPreview,
  runInference,
  uploadClip,
} from "../api";
import { TermTooltip } from "../components/TermTooltip";
import type { InferResponse, SampleClip, WeatherType } from "../types";

const WEATHER_OPTIONS: Array<{
  id: WeatherType;
  label: string;
  desc: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "clear", label: "Clear", desc: "Original road scene", icon: Sun },
  { id: "rain", label: "Rain", desc: "350 streaks, blur, -20% light", icon: CloudRain },
  { id: "fog", label: "Fog", desc: "Koschmieder β=2.2, A=215", icon: CloudFog },
  { id: "night", label: "Night Glare", desc: "Darkened, blue tint, headlights", icon: MoonStar },
  { id: "transition", label: "Transition", desc: "Clear frames → sudden rain", icon: CloudLightning },
];

export const LiveDemoPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const [samples, setSamples] = useState<SampleClip[]>([]);
  const [loadingSamples, setLoadingSamples] = useState(true);

  const [selectedClipId, setSelectedClipId] = useState<string>(searchParams.get("clip") || "");
  const [uploadedInfo, setUploadedInfo] = useState<{ clip_id: string; num_frames: number; thumbnail_b64: string } | null>(null);
  const [weather, setWeather] = useState<WeatherType>(
    (searchParams.get("weather") as WeatherType) || "rain"
  );
  const [intensity, setIntensity] = useState<number>(
    Number(searchParams.get("intensity")) || 1.0
  );

  const [previewB64, setPreviewB64] = useState<string>("");
  const [loadingPreview, setLoadingPreview] = useState(false);

  const [running, setRunning] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inferData, setInferData] = useState<InferResponse | null>(null);

  // Synchronized playback & overlay controls
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [opacity, setOpacity] = useState(0.8);
  const [showLane, setShowLane] = useState(true);
  const [showDrivable, setShowDrivable] = useState(true);
  const [compareSplit, setCompareSplit] = useState(50);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Load bundled samples on mount
  useEffect(() => {
    setLoadingSamples(true);
    fetchSamples()
      .then((list) => {
        setSamples(list);
        if (!selectedClipId && list.length > 0) {
          setSelectedClipId(list[0].id);
        }
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoadingSamples(false));
  }, []);

  // Sync URL query params for shareable demo state
  useEffect(() => {
    if (!selectedClipId) return;
    setSearchParams(
      { clip: selectedClipId, weather, intensity: intensity.toFixed(2) },
      { replace: true }
    );
  }, [selectedClipId, weather, intensity, setSearchParams]);

  // Live weather preview
  useEffect(() => {
    if (!selectedClipId) return;
    let cancelled = false;
    setLoadingPreview(true);
    fetchWeatherPreview(selectedClipId, weather, intensity)
      .then((b64) => {
        if (!cancelled) setPreviewB64(b64);
      })
      .catch(() => {
        if (!cancelled) setPreviewB64("");
      })
      .finally(() => {
        if (!cancelled) setLoadingPreview(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedClipId, weather, intensity]);

  // Playback timer
  useEffect(() => {
    if (!playing || !inferData) return;
    const id = window.setInterval(() => {
      setFrameIdx((idx) => (idx + 1) % inferData.num_frames);
    }, 360);
    return () => window.clearInterval(id);
  }, [playing, inferData]);

  const handleFilesUpload = useCallback(async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    setUploading(true);
    try {
      const res = await uploadClip(Array.from(fileList));
      setUploadedInfo(res);
      setSelectedClipId(res.clip_id);
      setInferData(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  }, []);

  const handleRun = async () => {
    if (!selectedClipId) return;
    setError(null);
    setRunning(true);
    setPlaying(false);
    try {
      const data = await runInference(selectedClipId, weather, "both", intensity);
      setInferData(data);
      setFrameIdx(Math.min(3, data.num_frames - 1));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed.");
    } finally {
      setRunning(false);
    }
  };

  const flickerChartData = useMemo(() => {
    if (!inferData) return [];
    const baseSeries = inferData.results.baseline?.flicker_series ?? [];
    const lumiSeries = inferData.results.lumidrive?.flicker_series ?? [];
    return Array.from({ length: inferData.num_frames }, (_, i) => ({
      frame: `F${i + 1}`,
      idx: i,
      Baseline: baseSeries[i] ?? 0,
      LumiDrive: lumiSeries[i] ?? 0,
    }));
  }, [inferData]);

  const activeInput = inferData?.input_frames_b64[frameIdx];
  const baseFrame = inferData?.results.baseline?.frames[frameIdx];
  const lumiFrame = inferData?.results.lumidrive?.frames[frameIdx];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Interactive Live Demo
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Choose a driving clip, simulate adverse weather, and compare Baseline (T=1) against LumiDrive (T=4) side by side.
          </p>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/50 dark:text-rose-200"
        >
          {error}
        </div>
      )}

      {/* 3-Step Setup Bar */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Step 1: Choose or Upload Clip */}
        <section className="lg:col-span-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Step 1: Choose or Upload a Clip
            </h2>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              4+ frames
            </span>
          </div>

          {loadingSamples ? (
            <div className="mt-3 grid grid-cols-2 gap-2.5">
              {[0, 1, 2, 3].map((k) => (
                <div key={k} className="h-24 animate-pulse rounded-xl bg-slate-200 dark:bg-slate-800" />
              ))}
            </div>
          ) : (
            <div className="mt-3 grid grid-cols-2 gap-2.5">
              {samples.map((s) => {
                const selected = selectedClipId === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setSelectedClipId(s.id)}
                    className={`group overflow-hidden rounded-xl border text-left transition-all focus-visible:ring-2 focus-visible:ring-brand-500 ${
                      selected
                        ? "border-brand-600 ring-2 ring-brand-500/30 dark:border-brand-400"
                        : "border-slate-200 hover:border-slate-300 dark:border-slate-800 dark:hover:border-slate-700"
                    }`}
                  >
                    {s.thumbnail_b64 && (
                      <img src={s.thumbnail_b64} alt={s.title} className="h-16 w-full object-cover" />
                    )}
                    <div className="p-2">
                      <div className="truncate text-xs font-semibold text-slate-900 dark:text-white">{s.title}</div>
                      <div className="text-[11px] text-slate-500 dark:text-slate-400">{s.num_frames} frames</div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* Drag-and-drop Upload */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              void handleFilesUpload(e.dataTransfer.files);
            }}
            className={`mt-3 rounded-xl border-2 border-dashed p-3.5 text-center transition-colors ${
              dragOver
                ? "border-brand-500 bg-brand-50/50 dark:bg-brand-950/30"
                : "border-slate-300 dark:border-slate-700"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="video/*,image/*"
              className="hidden"
              onChange={(e) => void handleFilesUpload(e.target.files)}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="inline-flex items-center gap-2 text-xs font-semibold text-brand-600 hover:underline dark:text-brand-400"
            >
              <Upload className="h-4 w-4" />
              {uploading ? "Uploading clip..." : "Upload video (.mp4) or 4+ frame images"}
            </button>
            {uploadedInfo && selectedClipId === uploadedInfo.clip_id && (
              <div className="mt-1.5 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                Active upload: {uploadedInfo.clip_id} ({uploadedInfo.num_frames} frames)
              </div>
            )}
          </div>
        </section>

        {/* Step 2: Weather Condition + Live Preview + Step 3 Run */}
        <section className="lg:col-span-7 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Step 2: Choose Weather Condition &amp; Intensity
            </h2>

            <div className="mt-3 grid grid-cols-2 sm:grid-cols-5 gap-2">
              {WEATHER_OPTIONS.map((w) => {
                const Icon = w.icon;
                const active = weather === w.id;
                return (
                  <button
                    key={w.id}
                    type="button"
                    onClick={() => setWeather(w.id)}
                    className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition-all focus-visible:ring-2 focus-visible:ring-brand-500 ${
                      active
                        ? "border-brand-600 bg-brand-50 text-brand-800 dark:border-brand-400 dark:bg-brand-500/20 dark:text-brand-200"
                        : "border-slate-200 hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/60"
                    }`}
                  >
                    <Icon className="h-4 w-4 mb-1.5" />
                    <div className="text-xs font-semibold">{w.label}</div>
                    <div className="text-[10px] leading-tight opacity-80 mt-0.5">{w.desc}</div>
                  </button>
                );
              })}
            </div>

            <div className="mt-4 grid gap-4 sm:grid-cols-2 items-center">
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs font-medium">
                  <span className="text-slate-700 dark:text-slate-300">Weather Intensity</span>
                  <span className="font-mono text-brand-600 dark:text-brand-400">{intensity.toFixed(2)}×</span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={1.5}
                  step={0.05}
                  value={intensity}
                  onChange={(e) => setIntensity(Number(e.target.value))}
                  aria-label="Weather intensity"
                  className="w-full accent-brand-600"
                />
                <p className="text-[11px] text-slate-500 dark:text-slate-400">
                  1.00× matches the paper simulation parameters. Slide higher to stress-test visibility.
                </p>

                <button
                  type="button"
                  onClick={handleRun}
                  disabled={!selectedClipId || running}
                  className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-brand-600 px-4 py-3 text-sm font-semibold text-white shadow-sm hover:bg-brand-700 disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-brand-500"
                >
                  <Zap className="h-4 w-4" />
                  {running ? "Running Baseline & LumiDrive..." : "Step 3: Run Comparison"}
                </button>
              </div>

              <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-100 dark:border-slate-800 dark:bg-slate-950">
                <div className="flex items-center justify-between border-b border-slate-200 px-3 py-1.5 text-[11px] font-medium text-slate-600 dark:border-slate-800 dark:text-slate-400">
                  <span className="inline-flex items-center gap-1">
                    <Eye className="h-3.5 w-3.5" /> Live Weather Preview
                  </span>
                  <span className="capitalize">{weather}</span>
                </div>
                {loadingPreview ? (
                  <div className="h-32 w-full animate-pulse bg-slate-200 dark:bg-slate-800" />
                ) : previewB64 ? (
                  <img
                    src={previewB64}
                    alt={`${weather} weather preview`}
                    className="h-32 w-full object-cover"
                  />
                ) : (
                  <div className="flex h-32 items-center justify-center text-xs text-slate-500">
                    Select a clip to preview weather
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Empty State before Run */}
      {!inferData && !running && (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center dark:border-slate-700 dark:bg-slate-900">
          <p className="text-sm font-medium text-slate-700 dark:text-slate-200">
            Click <strong>Step 3: Run Comparison</strong> above to see Baseline vs LumiDrive side by side.
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Both models will run on the selected driving clip and stream synchronized lane + drivable-area overlays.
          </p>
        </div>
      )}

      {/* Results Viewer */}
      {inferData && activeInput && baseFrame && lumiFrame && (
        <div className="space-y-6">
          {(!inferData.results.lumidrive?.checkpoint_loaded || !inferData.results.baseline?.checkpoint_loaded) && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-800 dark:border-amber-900/50 dark:bg-amber-950/40 dark:text-amber-200">
              Running in <strong>Demo Architecture Mode</strong> (untrained checkpoint fallback). Run{" "}
              <code>make train-demo</code> or <code>python -m ml.eval.experiments</code> to load trained weights.
            </div>
          )}

          {/* Synchronized Controls */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-brand-700"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  onClick={() => setFrameIdx((f) => (f - 1 + inferData.num_frames) % inferData.num_frames)}
                  aria-label="Previous frame"
                  className="rounded-lg border border-slate-200 p-1.5 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  <ChevronLeft className="h-4 w-4" />
                </button>
                <span className="min-w-[82px] text-center font-mono text-xs font-semibold">
                  Frame {frameIdx + 1} / {inferData.num_frames}
                </span>
                <button
                  type="button"
                  onClick={() => setFrameIdx((f) => (f + 1) % inferData.num_frames)}
                  aria-label="Next frame"
                  className="rounded-lg border border-slate-200 p-1.5 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>

              <div className="flex-1 min-w-[180px]">
                <input
                  type="range"
                  min={0}
                  max={inferData.num_frames - 1}
                  value={frameIdx}
                  onChange={(e) => {
                    setPlaying(false);
                    setFrameIdx(Number(e.target.value));
                  }}
                  aria-label="Frame timeline scrubber"
                  className="w-full accent-brand-600"
                />
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showLane}
                    onChange={(e) => setShowLane(e.target.checked)}
                    className="accent-sky-500"
                  />
                  <span className="inline-block h-2.5 w-2.5 rounded-full bg-sky-400" />
                  Lanes
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showDrivable}
                    onChange={(e) => setShowDrivable(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  <span className="inline-block h-2.5 w-2.5 rounded-full bg-emerald-500" />
                  Drivable
                </label>
                <label className="inline-flex items-center gap-2">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500" />
                  <span>Opacity</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(Number(e.target.value))}
                    className="w-20 accent-brand-600"
                  />
                </label>
              </div>
            </div>
          </div>

          {/* Synchronized 3-Panel Viewer */}
          <div className="grid gap-4 md:grid-cols-3">
            {[
              { title: "Weathered Input", subtitle: `${inferData.weather} (${inferData.intensity.toFixed(2)}×)`, frame: null },
              {
                title: "Baseline (T = 1)",
                subtitle: `${inferData.results.baseline?.latency_ms_per_frame.toFixed(1)} ms/frame · Flicker ${inferData.results.baseline?.mean_flicker.toFixed(2)}`,
                frame: baseFrame,
              },
              {
                title: "LumiDrive (T = 4)",
                subtitle: `${inferData.results.lumidrive?.latency_ms_per_frame.toFixed(1)} ms/frame · Flicker ${inferData.results.lumidrive?.mean_flicker.toFixed(2)}`,
                frame: lumiFrame,
              },
            ].map((panel) => (
              <div
                key={panel.title}
                className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900"
              >
                <div className="border-b border-slate-200 px-3.5 py-2.5 dark:border-slate-800">
                  <div className="text-xs font-semibold text-slate-900 dark:text-white">{panel.title}</div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400">{panel.subtitle}</div>
                </div>
                <div className="relative aspect-[16/9] w-full bg-slate-950">
                  <img src={activeInput} alt={panel.title} className="absolute inset-0 h-full w-full object-cover" />
                  {panel.frame && showDrivable && (
                    <img
                      src={panel.frame.drivable_mask_b64}
                      alt=""
                      style={{ opacity }}
                      className="absolute inset-0 h-full w-full object-cover pointer-events-none"
                    />
                  )}
                  {panel.frame && showLane && (
                    <img
                      src={panel.frame.lane_mask_b64}
                      alt=""
                      style={{ opacity }}
                      className="absolute inset-0 h-full w-full object-cover pointer-events-none"
                    />
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* Draggable Before/After Comparison Slider + Flicker Chart */}
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Before/After Comparison Slider */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Before / After Comparison Slider
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Left: Baseline (T=1) · Right: LumiDrive (T=4)
                  </p>
                </div>
                <span className="font-mono text-xs text-slate-500">{compareSplit}%</span>
              </div>

              <div className="relative aspect-[16/9] w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-800">
                {/* Right side: LumiDrive */}
                <img src={activeInput} alt="LumiDrive comparison" className="absolute inset-0 h-full w-full object-cover" />
                {showDrivable && (
                  <img
                    src={lumiFrame.drivable_mask_b64}
                    alt=""
                    style={{ opacity }}
                    className="absolute inset-0 h-full w-full object-cover"
                  />
                )}
                {showLane && (
                  <img
                    src={lumiFrame.lane_mask_b64}
                    alt=""
                    style={{ opacity }}
                    className="absolute inset-0 h-full w-full object-cover"
                  />
                )}

                {/* Left clipped side: Baseline */}
                <div
                  className="absolute inset-0 overflow-hidden"
                  style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                >
                  <img src={activeInput} alt="Baseline comparison" className="absolute inset-0 h-full w-full object-cover" />
                  {showDrivable && (
                    <img
                      src={baseFrame.drivable_mask_b64}
                      alt=""
                      style={{ opacity }}
                      className="absolute inset-0 h-full w-full object-cover"
                    />
                  )}
                  {showLane && (
                    <img
                      src={baseFrame.lane_mask_b64}
                      alt=""
                      style={{ opacity }}
                      className="absolute inset-0 h-full w-full object-cover"
                    />
                  )}
                </div>

                {/* Divider line */}
                <div
                  className="absolute inset-y-0 w-0.5 bg-white shadow"
                  style={{ left: `${compareSplit}%` }}
                />
                <span className="absolute left-2 top-2 rounded bg-slate-900/75 px-2 py-0.5 text-[10px] font-semibold text-white">
                  Baseline
                </span>
                <span className="absolute right-2 top-2 rounded bg-brand-600/90 px-2 py-0.5 text-[10px] font-semibold text-white">
                  LumiDrive
                </span>
              </div>

              <input
                type="range"
                min={0}
                max={100}
                value={compareSplit}
                onChange={(e) => setCompareSplit(Number(e.target.value))}
                aria-label="Before and after comparison split"
                className="mt-3 w-full accent-brand-600"
              />
            </div>

            {/* Live Flicker-over-time Chart */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 flex flex-col justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                  <TermTooltip term="flicker" label="Frame-to-Frame Flicker Over Time" />
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Lower values mean steadier lane probabilities from frame to frame.
                </p>
              </div>
              <div className="mt-3 h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={flickerChartData}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                    <XAxis dataKey="frame" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <ReferenceLine x={`F${frameIdx + 1}`} stroke="#94a3b8" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="Baseline" stroke="#f97316" strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="LumiDrive" stroke="#0ea5e9" strokeWidth={2.5} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Metric Cards with Plain-English Tooltips */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
                <TermTooltip term="flicker" label="Mean Flicker (Baseline → LumiDrive)" />
              </div>
              <div className="mt-2 text-lg font-bold text-slate-900 dark:text-white">
                {inferData.results.baseline?.mean_flicker.toFixed(3)} → {inferData.results.lumidrive?.mean_flicker.toFixed(3)}
              </div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
                Latency per Frame ({inferData.device.toUpperCase()})
              </div>
              <div className="mt-2 text-lg font-bold text-slate-900 dark:text-white">
                {inferData.results.baseline?.latency_ms_per_frame.toFixed(1)} ms → {inferData.results.lumidrive?.latency_ms_per_frame.toFixed(1)} ms
              </div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
                <TermTooltip term="iou" label="Active Frame Lane Area" />
              </div>
              <div className="mt-2 text-lg font-bold text-slate-900 dark:text-white">
                {baseFrame.lane_coverage_pct.toFixed(1)}% vs {lumiFrame.lane_coverage_pct.toFixed(1)}%
              </div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
                <TermTooltip term="drivable_miou" label="Active Frame Ego Corridor" />
              </div>
              <div className="mt-2 text-lg font-bold text-slate-900 dark:text-white">
                {baseFrame.drivable_coverage_pct.toFixed(1)}% vs {lumiFrame.drivable_coverage_pct.toFixed(1)}%
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

