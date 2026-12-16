import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, Clock, Layers, ShieldCheck, Sparkles, Zap } from "lucide-react";
import { fetchResults } from "../api";
import type { ExperimentsResponse } from "../types";
import { TermTooltip } from "../components/TermTooltip";

export const HomePage: React.FC = () => {
  const navigate = useNavigate();
  const [results, setResults] = useState<ExperimentsResponse | null>(null);
  const [animStep, setAnimStep] = useState(0);

  useEffect(() => {
    fetchResults().then(setResults).catch(() => setResults(null));
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => setAnimStep((s) => (s + 1) % 4), 1400);
    return () => window.clearInterval(id);
  }, []);

  const main = results?.experiments.baseline_vs_lumidrive;
  const iouGain = main
    ? main.lumidrive.overall.lane_iou.mean - main.baseline.overall.lane_iou.mean
    : null;
  const flickerDropPct =
    main && main.baseline.overall.flicker.mean > 0
      ? ((main.baseline.overall.flicker.mean - main.lumidrive.overall.flicker.mean) /
          main.baseline.overall.flicker.mean) *
        100
      : null;
  const latencyDelta = main
    ? main.lumidrive.performance.latency_ms_mean - main.baseline.performance.latency_ms_mean
    : null;

  return (
    <div className="space-y-8">
      {/* Hero */}
      <section className="rounded-3xl border border-slate-200 bg-gradient-to-br from-white via-sky-50/70 to-emerald-50/40 p-6 sm:p-10 shadow-sm dark:border-slate-800 dark:from-slate-900 dark:via-slate-900 dark:to-slate-950">
        <div className="inline-flex items-center gap-2 rounded-full bg-brand-100 px-3 py-1 text-xs font-semibold text-brand-700 dark:bg-brand-500/20 dark:text-brand-300">
          <Sparkles className="h-3.5 w-3.5" />
          Beyond Lane Detection: Multi-Task Road Perception
        </div>
        <h1 className="mt-4 text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-white">
          Steady lane &amp; drivable-area perception under rain, fog, and night glare.
        </h1>
        <p className="mt-3 max-w-3xl text-base text-slate-600 dark:text-slate-300 leading-relaxed">
          Single-frame road detectors break or flicker whenever a rain streak, dense fog bank, or oncoming headlight
          obscures one frame; LumiDrive remembers the last 4 frames through a ConvGRU and spatial attention gate to keep
          both lanes and the safe driving corridor rock-steady.
        </p>
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => navigate("/demo")}
            className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-brand-700 focus-visible:ring-2 focus-visible:ring-brand-500"
          >
            Try the demo
            <ArrowRight className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => navigate("/architecture")}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            Explore Architecture
          </button>
          <button
            type="button"
            onClick={() => navigate("/results")}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm font-semibold text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            View Benchmarks
          </button>
        </div>
      </section>

      {/* Three Headline Metric Cards */}
      <section aria-label="Key performance highlights" className="grid gap-4 md:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              <TermTooltip term="iou" label="Lane IoU Gain" />
            </span>
            <Layers className="h-5 w-5 text-brand-500" />
          </div>
          <div className="mt-3 text-2xl font-bold text-slate-900 dark:text-white">
            {iouGain !== null ? `${iouGain >= 0 ? "+" : ""}${iouGain.toFixed(2)} pts` : "Run eval to measure"}
          </div>
          <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400">
            {main
              ? `Measured (${results?.dataset_mode}): ${main.baseline.overall.lane_iou.mean.toFixed(2)}% → ${main.lumidrive.overall.lane_iou.mean.toFixed(2)}%`
              : "Paper reference: 64.47% → 65.89% (+1.42 pts across 5 weathers)"}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              <TermTooltip term="flicker" label="Flicker Reduction" />
            </span>
            <ShieldCheck className="h-5 w-5 text-emerald-500" />
          </div>
          <div className="mt-3 text-2xl font-bold text-slate-900 dark:text-white">
            {flickerDropPct !== null ? `${flickerDropPct.toFixed(1)}% steadier` : "Run eval to measure"}
          </div>
          <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400">
            {main
              ? `Measured flicker index: ${main.baseline.overall.flicker.mean.toFixed(2)} → ${main.lumidrive.overall.flicker.mean.toFixed(2)}`
              : "Paper reference: 1.08 → 0.68 (-37.0% temporal flicker)"}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Latency Overhead
            </span>
            <Clock className="h-5 w-5 text-amber-500" />
          </div>
          <div className="mt-3 text-2xl font-bold text-slate-900 dark:text-white">
            {latencyDelta !== null ? `${latencyDelta >= 0 ? "+" : ""}${latencyDelta.toFixed(2)} ms` : "+1.7 ms (paper)"}
          </div>
          <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400">
            {main
              ? `Batch-1 inference: ${main.baseline.performance.latency_ms_mean.toFixed(2)} ms → ${main.lumidrive.performance.latency_ms_mean.toFixed(2)} ms`
              : "Real-time ~2.57M parameter backbone shared across T=4 frames"}
          </p>
        </div>
      </section>

      {/* Animated Explainer: Why Temporal Memory Helps */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-slate-900 dark:text-white flex items-center gap-2">
              <Zap className="h-5 w-5 text-brand-500" />
              Why Temporal Memory Helps (Animated Walkthrough)
            </h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
              Watch what happens when sudden glare or a heavy rain burst hits Frame 3 of a 4-frame sequence.
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-300">
            Active frame: t = {animStep + 1} / 4
          </span>
        </div>

        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          {/* Single-Frame Baseline */}
          <div className="rounded-xl border border-orange-200 bg-orange-50/40 p-4 dark:border-orange-900/40 dark:bg-orange-950/20">
            <div className="text-xs font-semibold uppercase tracking-wider text-orange-700 dark:text-orange-300">
              Baseline (T = 1, No Memory)
            </div>
            <div className="mt-3 grid grid-cols-4 gap-2">
              {[0, 1, 2, 3].map((idx) => {
                const corrupted = idx === 2;
                const active = idx === animStep;
                return (
                  <div
                    key={idx}
                    className={`rounded-lg border p-2 text-center transition-all ${
                      active
                        ? "border-orange-500 bg-white shadow-sm dark:bg-slate-900"
                        : "border-slate-200 bg-white/60 opacity-70 dark:border-slate-800 dark:bg-slate-900/50"
                    }`}
                  >
                    <div className="text-[11px] font-medium text-slate-500">Frame {idx + 1}</div>
                    <div
                      className={`mt-1.5 h-10 rounded flex items-center justify-center text-[11px] font-semibold ${
                        corrupted
                          ? "bg-rose-100 text-rose-700 dark:bg-rose-900/40 dark:text-rose-300"
                          : "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                      }`}
                    >
                      {corrupted ? "Glare! Lost" : "Detected"}
                    </div>
                  </div>
                );
              })}
            </div>
            <p className="mt-3 text-xs text-slate-600 dark:text-slate-300">
              Each frame is judged in isolation — when glare hits Frame 3, the lane prediction drops out and flickers.
            </p>
          </div>

          {/* LumiDrive T=4 */}
          <div className="rounded-xl border border-brand-200 bg-brand-50/40 p-4 dark:border-brand-900/40 dark:bg-brand-950/20">
            <div className="text-xs font-semibold uppercase tracking-wider text-brand-700 dark:text-brand-300">
              LumiDrive (T = 4, ConvGRU + Attention Gate)
            </div>
            <div className="mt-3 grid grid-cols-4 gap-2">
              {[0, 1, 2, 3].map((idx) => {
                const corrupted = idx === 2;
                const active = idx === animStep;
                return (
                  <div
                    key={idx}
                    className={`rounded-lg border p-2 text-center transition-all ${
                      active
                        ? "border-brand-500 bg-white shadow-sm dark:bg-slate-900"
                        : "border-slate-200 bg-white/60 opacity-75 dark:border-slate-800 dark:bg-slate-900/50"
                    }`}
                  >
                    <div className="text-[11px] font-medium text-slate-500">Frame {idx + 1}</div>
                    <div className="mt-1.5 h-10 rounded bg-sky-100 text-sky-800 dark:bg-sky-900/40 dark:text-sky-200 flex items-center justify-center text-[11px] font-semibold">
                      {corrupted ? "Memory Held" : "Steady"}
                    </div>
                  </div>
                );
              })}
            </div>
            <p className="mt-3 text-xs text-slate-600 dark:text-slate-300">
              The <TermTooltip term="convgru" label="ConvGRU" /> carries road geometry across frames 1→4, and the{" "}
              <TermTooltip term="attention_gate" label="Attention Gate" /> leans on memory wherever Frame 3 is blinded.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};

