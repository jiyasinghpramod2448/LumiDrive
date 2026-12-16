import React from "react";
import { ArrowRight, Sparkles, X } from "lucide-react";

interface GuidedTourProps {
  open: boolean;
  step: number;
  onNext: () => void;
  onPrev: () => void;
  onClose: () => void;
  onGoToDemo: () => void;
}

const TOUR_STEPS = [
  {
    title: "Welcome to LumiDrive",
    body: "LumiDrive predicts both lane markings and the drivable ego-lane from 4 consecutive road frames, staying steady even under heavy rain, fog, and night headlight glare.",
  },
  {
    title: "1. Pick or Upload a Driving Clip",
    body: "In Live Demo, select one of the 4 bundled road scenarios or drag-and-drop your own video or 4+ sequential frames.",
  },
  {
    title: "2. Simulate Adverse Weather",
    body: "Choose Clear, Rain, Fog, Night Glare, or Weather Transition and adjust the intensity slider to preview how visibility degrades before running the models.",
  },
  {
    title: "3. Compare Baseline vs LumiDrive",
    body: "Play the synchronized 3-panel viewer, drag the before/after comparison handle, and inspect the Flicker chart and Architecture Explorer to see why temporal memory helps.",
  },
];

export const GuidedTour: React.FC<GuidedTourProps> = ({
  open,
  step,
  onNext,
  onPrev,
  onClose,
  onGoToDemo,
}) => {
  if (!open) return null;
  const current = TOUR_STEPS[step] ?? TOUR_STEPS[0];
  const isLast = step >= TOUR_STEPS.length - 1;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="tour-title"
    >
      <div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-6 shadow-2xl dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-brand-100 px-2.5 py-0.5 text-xs font-semibold text-brand-700 dark:bg-brand-500/20 dark:text-brand-300">
            <Sparkles className="h-3.5 w-3.5" />
            Quick Tour ({step + 1}/{TOUR_STEPS.length})
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close tour"
            className="rounded-lg p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <h2 id="tour-title" className="text-lg font-semibold text-slate-900 dark:text-white">
          {current.title}
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">{current.body}</p>

        <div className="mt-5 flex items-center justify-between">
          <div className="flex gap-1.5">
            {TOUR_STEPS.map((_, idx) => (
              <span
                key={idx}
                className={`h-1.5 rounded-full transition-all ${
                  idx === step ? "w-6 bg-brand-600 dark:bg-brand-400" : "w-1.5 bg-slate-300 dark:bg-slate-700"
                }`}
              />
            ))}
          </div>
          <div className="flex items-center gap-2">
            {step > 0 && (
              <button
                type="button"
                onClick={onPrev}
                className="rounded-lg px-3 py-1.5 text-sm font-medium text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800"
              >
                Back
              </button>
            )}
            {isLast ? (
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onGoToDemo();
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-1.5 text-sm font-semibold text-white hover:bg-brand-700 focus-visible:ring-2 focus-visible:ring-brand-500"
              >
                Try Live Demo <ArrowRight className="h-4 w-4" />
              </button>
            ) : (
              <button
                type="button"
                onClick={onNext}
                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-1.5 text-sm font-semibold text-white hover:bg-brand-700 focus-visible:ring-2 focus-visible:ring-brand-500"
              >
                Next <ArrowRight className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

