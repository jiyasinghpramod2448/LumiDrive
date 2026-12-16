import React, { useState } from "react";
import { ArrowRight, Layers } from "lucide-react";
import { TermTooltip } from "../components/TermTooltip";

interface StageInfo {
  id: string;
  label: string;
  short: string;
  shapeT4: string;
  shapeT1: string;
  params: string;
  activeInBaseline: boolean;
  description: string;
}

const PIPELINE_STAGES: StageInfo[] = [
  {
    id: "input",
    label: "Input Window",
    short: "RGB Frames",
    shapeT4: "[B, T=4, 3, 180, 320]",
    shapeT1: "[B, T=1, 3, 180, 320]",
    params: "0",
    activeInBaseline: true,
    description:
      "Consecutive frames resized from 1280×720 to 320×180 and normalized to [0, 1]. LumiDrive uses frames 17–20; Baseline sees only frame 20.",
  },
  {
    id: "backbone",
    label: "CSP Backbone",
    short: "32/64/128/256 ch",
    shapeT4: "1/4 [45×80×32] → 1/32 [6×10×256]",
    shapeT1: "1/4 [45×80×32] → 1/32 [6×10×256]",
    params: "~1.05M (shared)",
    activeInBaseline: true,
    description:
      "Cross-Stage Partial (CSP) backbone shared identically across all T frames, extracting multi-scale spatial features at 1/4, 1/8, 1/16, and 1/32 resolution.",
  },
  {
    id: "fpn",
    label: "Top-Down FPN",
    short: "128 ch @ 1/8",
    shapeT4: "[B, T=4, 128, 23, 40]",
    shapeT1: "[B, T=1, 128, 23, 40]",
    params: "~353K (shared)",
    activeInBaseline: true,
    description:
      "Merges the 1/32, 1/16, and 1/8 backbone stages top-down via bilinear upsampling and 3×3 smoothing into a single 128-channel feature map per frame.",
  },
  {
    id: "convgru",
    label: "ConvGRU",
    short: "Temporal Memory h_T",
    shapeT4: "h_T: [B, 128, 23, 40]",
    shapeT1: "Bypassed in Baseline",
    params: "~886K",
    activeInBaseline: false,
    description:
      "Recurrently steps across the T=4 FPN feature maps, carrying a spatial hidden state h_t that preserves lane geometry through transient rain streaks or glare.",
  },
  {
    id: "gate",
    label: "Attention Gate",
    short: "F_fused = A·x_T + (1-A)·h_T",
    shapeT4: "A: [B, 1, 23, 40]",
    shapeT1: "Bypassed in Baseline",
    params: "~2.3K",
    activeInBaseline: false,
    description:
      "Computes spatial weight map A = sigmoid(conv([x_T, h_T])) so clear pixels trust current frame x_T while occluded pixels lean on memory h_T.",
  },
  {
    id: "decoder",
    label: "Multi-Scale Decoder",
    short: "1/8 → 1/4 + stem → 1×",
    shapeT4: "[B, 64, 180, 320]",
    shapeT1: "[B, 64, 180, 320]",
    params: "~298K",
    activeInBaseline: true,
    description:
      "Refines fused features at 1/8, upsamples 2× to 1/4, adds projected 1/4 stem features from the last frame, applies 64-ch convs, and 4× bilinear upsamples to 320×180.",
  },
  {
    id: "heads",
    label: "Two 2-Class Heads",
    short: "Lane + Drivable",
    shapeT4: "2 × [B, 2, 180, 320]",
    shapeT1: "2 × [B, 2, 180, 320]",
    params: "~37K",
    activeInBaseline: true,
    description:
      "Parallel segmentation heads for (1) lane markings vs background and (2) ego drivable corridor vs non-drivable, linked via Cross-Task Consistency loss.",
  },
];

export const ArchitecturePage: React.FC = () => {
  const [selectedId, setSelectedId] = useState<string>("convgru");
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [mode, setMode] = useState<"T4" | "T1">("T4");

  const activeStage = PIPELINE_STAGES.find((s) => s.id === selectedId) ?? PIPELINE_STAGES[0];
  const hoveredIndex = hoveredId ? PIPELINE_STAGES.findIndex((s) => s.id === hoveredId) : -1;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Architecture Explorer
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Click any stage to inspect tensor shapes and parameters. Hover to highlight data flow.
          </p>
        </div>

        {/* T=1 vs T=4 Toggle */}
        <div
          role="group"
          aria-label="Compare model modes"
          className="inline-flex rounded-xl border border-slate-200 bg-white p-1 dark:border-slate-800 dark:bg-slate-900"
        >
          <button
            type="button"
            onClick={() => setMode("T4")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              mode === "T4"
                ? "bg-brand-600 text-white"
                : "text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white"
            }`}
          >
            LumiDrive (T = 4)
          </button>
          <button
            type="button"
            onClick={() => setMode("T1")}
            className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              mode === "T1"
                ? "bg-orange-600 text-white"
                : "text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white"
            }`}
          >
            Baseline (T = 1)
          </button>
        </div>
      </div>

      {/* Interactive Pipeline Diagram */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4 text-xs text-slate-500 dark:text-slate-400">
          <span>
            Mode:{" "}
            <strong className="text-slate-900 dark:text-white">
              {mode === "T4" ? "LumiDrive (~2.57M params, T=4 temporal)" : "Baseline (T=1, no temporal blocks)"}
            </strong>
          </span>
          <span>
            Losses:{" "}
            {mode === "T4" ? (
              <>
                1.5 L_lane + 1.0 L_driv + 0.6 <TermTooltip term="ctc" label="L_CTC" /> + 0.4{" "}
                <TermTooltip term="l_temp" label="L_temp" />
              </>
            ) : (
              "1.5 L_lane + 1.0 L_driv + 0.6 L_CTC"
            )}
          </span>
        </div>

        <div className="flex flex-col lg:flex-row items-stretch lg:items-center gap-2 overflow-x-auto py-2">
          {PIPELINE_STAGES.map((stage, idx) => {
            const disabled = mode === "T1" && !stage.activeInBaseline;
            const isSelected = selectedId === stage.id;
            const inFlowHighlight = hoveredIndex >= 0 && idx <= hoveredIndex && !disabled;

            return (
              <React.Fragment key={stage.id}>
                <button
                  type="button"
                  onClick={() => setSelectedId(stage.id)}
                  onMouseEnter={() => setHoveredId(stage.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className={`flex-1 min-w-[130px] rounded-xl border p-3 text-left transition-all focus-visible:ring-2 focus-visible:ring-brand-500 ${
                    disabled
                      ? "border-dashed border-slate-300 bg-slate-50 opacity-45 dark:border-slate-700 dark:bg-slate-950"
                      : isSelected
                      ? "border-brand-600 bg-brand-50 shadow-sm dark:border-brand-400 dark:bg-brand-500/20"
                      : inFlowHighlight
                      ? "border-sky-400 bg-sky-50/60 dark:border-sky-700 dark:bg-sky-950/30"
                      : "border-slate-200 bg-white hover:border-slate-300 dark:border-slate-800 dark:bg-slate-950"
                  }`}
                >
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    Stage {idx + 1}
                  </div>
                  <div className="mt-1 text-xs font-bold text-slate-900 dark:text-white">{stage.label}</div>
                  <div className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-300">
                    {disabled ? "Bypassed" : stage.short}
                  </div>
                </button>
                {idx < PIPELINE_STAGES.length - 1 && (
                  <ArrowRight
                    className={`hidden lg:block h-4 w-4 shrink-0 transition-colors ${
                      inFlowHighlight ? "text-brand-500" : "text-slate-300 dark:text-slate-700"
                    }`}
                  />
                )}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {/* Selected Block Inspector */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 text-xs font-semibold text-brand-600 dark:text-brand-400">
              <Layers className="h-4 w-4" />
              Selected Component
            </div>
            <h2 className="mt-1 text-xl font-bold text-slate-900 dark:text-white">{activeStage.label}</h2>
            <p className="mt-2 max-w-3xl text-sm leading-relaxed text-slate-600 dark:text-slate-300">
              {activeStage.description}
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:w-auto w-full">
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Tensor Shape</div>
              <div className="mt-1 font-mono text-xs font-semibold text-slate-900 dark:text-white">
                {mode === "T4" ? activeStage.shapeT4 : activeStage.shapeT1}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950">
              <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">Parameters</div>
              <div className="mt-1 font-mono text-xs font-semibold text-slate-900 dark:text-white">
                {mode === "T1" && !activeStage.activeInBaseline ? "0 (disabled)" : activeStage.params}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

