import React from "react";
import { AlertTriangle, BookOpen, CheckCircle2 } from "lucide-react";

const LIMITATIONS = [
  {
    title: "Weather Conditions Are Simulated",
    body: "Rain streaks, Koschmieder fog, night glare headlights, and sudden transitions are synthetically rendered onto clean daytime TuSimple frames rather than captured in real inclement weather.",
  },
  {
    title: "Ego-Lane Drivable Labels Are Geometrically Derived",
    body: "TuSimple only provides lane polyline points. Drivable-area polygons are derived geometrically between the two lanes closest to image center; clips lacking both boundaries leave the drivable mask empty.",
  },
  {
    title: "Random Clip-Level Split May Be Optimistic",
    body: "Splitting the 3,626 clips randomly (seed 42: 2538/544/544) means frames from the same highway corridor or recording session can appear in both train and test splits.",
  },
  {
    title: "Short 10-Epoch Training Schedule",
    body: "All models train for 10 epochs with AdamW and cosine annealing rather than heavy multi-stage pretraining or 100-epoch schedules.",
  },
  {
    title: "Not Evaluated on Official TuSimple Test Set",
    body: "Because the official TuSimple test set lacks public frame-20 labels in the same split protocol, numbers here are NOT directly comparable to published TuSimple leaderboard accuracy.",
  },
  {
    title: "Small Ablation Margins Within Seed Noise",
    body: "Ablation differences smaller than ~0.3 Lane IoU fall within 3-seed standard deviation; among the components, only ConvGRU's temporal stability gain is clearly established above noise.",
  },
];

export const AboutPage: React.FC = () => {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          About &amp; Honest Limitations
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
          Scope, methodological assumptions, and transparent caveats for reproducing{" "}
          <em>&ldquo;Beyond Lane Detection: Multi-Task Road Perception under Adverse Weather Conditions&rdquo;</em>.
        </p>
      </div>

      <section className="rounded-2xl border border-amber-300 bg-amber-50/70 p-6 dark:border-amber-900/60 dark:bg-amber-950/30">
        <div className="flex items-center gap-2 text-amber-900 dark:text-amber-200">
          <AlertTriangle className="h-5 w-5" />
          <h2 className="text-base font-bold">Key Methodological Limitations</h2>
        </div>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {LIMITATIONS.map((lim) => (
            <div
              key={lim.title}
              className="rounded-xl border border-amber-200 bg-white/90 p-4 dark:border-amber-900/40 dark:bg-slate-900"
            >
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">{lim.title}</h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{lim.body}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900 space-y-3">
        <div className="flex items-center gap-2 text-slate-900 dark:text-white">
          <BookOpen className="h-5 w-5 text-brand-500" />
          <h2 className="text-base font-bold">Reproducibility Notes</h2>
        </div>
        <ul className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
          <li className="flex items-start gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0 mt-0.5" />
            <span>
              <strong>Deterministic Splits:</strong> Seed 42 clip-level split (70/15/15 → 2538/544/544 on full TuSimple).
            </span>
          </li>
          <li className="flex items-start gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0 mt-0.5" />
            <span>
              <strong>Detached Temporal Target:</strong> <code>L_temp</code> computes L1 against detached predictions
              from frames 16–19 so gradients flow exclusively through the current window (frames 17–20).
            </span>
          </li>
          <li className="flex items-start gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0 mt-0.5" />
            <span>
              <strong>No Fabricated Metrics:</strong> Every number shown in the Results Dashboard is computed from real
              checkpoints trained and evaluated on disk.
            </span>
          </li>
        </ul>
      </section>
    </div>
  );
};

