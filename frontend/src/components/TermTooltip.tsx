import React, { useState } from "react";
import { HelpCircle } from "lucide-react";

export const GLOSSARY: Record<string, { title: string; summary: string }> = {
  iou: {
    title: "IoU (Intersection over Union)",
    summary:
      "Measures how closely predicted lane pixels overlap the true lane pixels (0-100%). Higher means cleaner, better-aligned lane detection.",
  },
  f1: {
    title: "F1 Score",
    summary:
      "Balances finding all lane lines (recall) with avoiding false alarms (precision). Useful when lane pixels are thin compared to the road.",
  },
  drivable_miou: {
    title: "Drivable mIoU",
    summary:
      "Average overlap accuracy across both the safe ego-lane road surface and everything outside it. Higher means steadier drivable-corridor bounds.",
  },
  flicker: {
    title: "Flicker Index",
    summary:
      "Average frame-to-frame jump in lane predictions across consecutive video frames (lower is steadier). Single-frame models flicker when rain or glare hits.",
  },
  convgru: {
    title: "ConvGRU (Temporal Memory)",
    summary:
      "A convolutional recurrent layer that carries a spatial memory map from the previous 3 frames into the current frame so brief rain streaks or glare do not erase the lane.",
  },
  attention_gate: {
    title: "Spatial Attention Gate",
    summary:
      "Blends the current frame's features with ConvGRU memory pixel-by-pixel: trusts the current frame where clear, and leans on memory where glare or rain obscures the road.",
  },
  ctc: {
    title: "Cross-Task Consistency (L_CTC)",
    summary:
      "Penalizes predicted lane lines that stray far outside the predicted drivable corridor, keeping lanes and ego-road geometry mutually consistent.",
  },
  l_temp: {
    title: "Temporal Consistency Loss (L_temp)",
    summary:
      "Encourages current-frame lane probabilities to stay smooth relative to the previous overlapping window (detached so memory cannot collapse).",
  },
};

interface TermTooltipProps {
  term: keyof typeof GLOSSARY;
  label?: string;
}

export const TermTooltip: React.FC<TermTooltipProps> = ({ term, label }) => {
  const [open, setOpen] = useState(false);
  const entry = GLOSSARY[term];

  return (
    <span className="relative inline-flex items-center gap-1">
      {label && <span>{label}</span>}
      <button
        type="button"
        aria-label={`What does ${entry.title} mean?`}
        onClick={() => setOpen((v) => !v)}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onBlur={() => setOpen(false)}
        className="inline-flex items-center justify-center rounded-full text-slate-500 hover:text-brand-600 focus:outline-none focus-visible:ring-2 focus-visible:ring-brand-500 dark:text-slate-400 dark:hover:text-brand-400"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-50 mb-2 w-64 -translate-x-1/2 rounded-lg border border-slate-200 bg-white p-2.5 text-left text-xs leading-relaxed text-slate-700 shadow-lg dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        >
          <span className="mb-0.5 block font-semibold text-slate-900 dark:text-white">{entry.title}</span>
          {entry.summary}
        </span>
      )}
    </span>
  );
};

