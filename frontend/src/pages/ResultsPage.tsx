import React, { useEffect, useMemo, useState } from "react";
import { ArrowUpDown, Download, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  ErrorBar,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchResults } from "../api";
import { TermTooltip } from "../components/TermTooltip";
import type { ExperimentsResponse, WeatherType } from "../types";

const WEATHERS: WeatherType[] = ["clear", "rain", "fog", "night", "transition"];

export const ResultsPage: React.FC = () => {
  const [data, setData] = useState<ExperimentsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedSeed, setSelectedSeed] = useState<string>("mean");
  const [ablationSortAsc, setAblationSortAsc] = useState(false);

  useEffect(() => {
    setLoading(true);
    fetchResults()
      .then(setData)
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  const weatherChartData = useMemo(() => {
    if (!data) return [];
    const { baseline, lumidrive } = data.experiments.baseline_vs_lumidrive;
    return WEATHERS.map((w) => {
      if (selectedSeed !== "mean") {
        const seedNum = Number(selectedSeed);
        const bSeed = baseline.per_seed?.find((s) => s.seed === seedNum);
        const lSeed = lumidrive.per_seed?.find((s) => s.seed === seedNum);
        return {
          weather: w.charAt(0).toUpperCase() + w.slice(1),
          base_iou: bSeed?.per_weather[w]?.lane_iou ?? baseline.per_weather[w].lane_iou.mean,
          base_iou_err: 0,
          lumi_iou: lSeed?.per_weather[w]?.lane_iou ?? lumidrive.per_weather[w].lane_iou.mean,
          lumi_iou_err: 0,
          base_fl: bSeed?.per_weather[w]?.flicker ?? baseline.per_weather[w].flicker.mean,
          base_fl_err: 0,
          lumi_fl: lSeed?.per_weather[w]?.flicker ?? lumidrive.per_weather[w].flicker.mean,
          lumi_fl_err: 0,
        };
      }
      return {
        weather: w.charAt(0).toUpperCase() + w.slice(1),
        base_iou: baseline.per_weather[w].lane_iou.mean,
        base_iou_err: baseline.per_weather[w].lane_iou.std,
        lumi_iou: lumidrive.per_weather[w].lane_iou.mean,
        lumi_iou_err: lumidrive.per_weather[w].lane_iou.std,
        base_fl: baseline.per_weather[w].flicker.mean,
        base_fl_err: baseline.per_weather[w].flicker.std,
        lumi_fl: lumidrive.per_weather[w].flicker.mean,
        lumi_fl_err: lumidrive.per_weather[w].flicker.std,
      };
    });
  }, [data, selectedSeed]);

  const windowTradeoffData = useMemo(() => {
    if (!data) return [];
    return data.experiments.window_size_study.map((w) => ({
      T: `T=${w.window_size}`,
      lane_iou: w.overall.lane_iou.mean,
      flicker: w.overall.flicker.mean,
      latency_ms: w.performance.latency_ms_mean,
    }));
  }, [data]);

  const sortedAblations = useMemo(() => {
    if (!data) return [];
    const list = [...data.experiments.ablations];
    list.sort((a, b) =>
      ablationSortAsc
        ? a.overall.lane_iou.mean - b.overall.lane_iou.mean
        : b.overall.lane_iou.mean - a.overall.lane_iou.mean
    );
    return list;
  }, [data, ablationSortAsc]);

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="h-10 w-64 animate-pulse rounded-xl bg-slate-200 dark:bg-slate-800" />
        <div className="h-64 animate-pulse rounded-2xl bg-slate-200 dark:bg-slate-800" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-2xl border border-amber-200 bg-amber-50 p-6 dark:border-amber-900/50 dark:bg-amber-950/30">
        <h1 className="text-lg font-bold text-amber-900 dark:text-amber-200">Experiment Results Not Found</h1>
        <p className="mt-1 text-sm text-amber-800 dark:text-amber-300">
          {error || "Run the experiment suite to populate real metrics, Welch t-tests, and figures."}
        </p>
        <pre className="mt-3 rounded-lg bg-slate-900 p-3 text-xs text-slate-100 overflow-x-auto">
          python -m ml.eval.experiments --mode synthetic_demo
        </pre>
      </div>
    );
  }

  const { baseline, lumidrive, welch_t_test } = data.experiments.baseline_vs_lumidrive;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Results Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Dataset mode: <span className="font-mono font-semibold">{data.dataset_mode}</span> · Epochs:{" "}
            {data.epochs} · Seeds: [{data.seeds.join(", ")}]
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedSeed}
            onChange={(e) => setSelectedSeed(e.target.value)}
            aria-label="Select seed view"
            className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-medium dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="mean">Mean ± Std (All Seeds)</option>
            {data.seeds.map((s) => (
              <option key={s} value={String(s)}>
                Seed {s}
              </option>
            ))}
          </select>

          {data.csv_exports.map((url) => {
            const name = url.split("/").pop() || "export.csv";
            return (
              <a
                key={url}
                href={url}
                download={name}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                <Download className="h-3.5 w-3.5" />
                {name.replace("table_", "").replace(".csv", "").toUpperCase()} CSV
              </a>
            );
          })}
        </div>
      </div>

      {/* Honest Comparison Notice */}
      <div className="rounded-2xl border border-sky-200 bg-sky-50/70 p-4 text-xs text-sky-900 dark:border-sky-900/60 dark:bg-sky-950/30 dark:text-sky-200 flex items-start gap-3">
        <Info className="h-4 w-4 shrink-0 mt-0.5" />
        <div>
          <strong>Measured vs Paper Reference:</strong> All tables and charts below display real measurements computed
          in this repository ({data.dataset_mode}). For transparency, the paper&apos;s full-3,626-clip TuSimple reference
          numbers are shown in a separate column ({data.paper_reference.baseline.lane_iou} →{" "}
          {data.paper_reference.lumidrive.lane_iou} Lane IoU, {data.paper_reference.baseline.flicker} →{" "}
          {data.paper_reference.lumidrive.flicker} Flicker).
        </div>
      </div>

      {/* Table II: Main Comparison */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 overflow-x-auto">
        <h2 className="text-base font-semibold text-slate-900 dark:text-white mb-3">
          Table II: Baseline (T=1) vs LumiDrive (T=4) + Welch&apos;s t-test
        </h2>
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
              <th className="py-2 pr-4">Metric</th>
              <th className="py-2 px-4">Baseline (Measured)</th>
              <th className="py-2 px-4">LumiDrive (Measured)</th>
              <th className="py-2 px-4">Welch p-value</th>
              <th className="py-2 pl-4">Paper Reference (3,626 clips)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
            {[
              { key: "lane_iou", label: "Lane IoU (%)", term: "iou" as const },
              { key: "lane_f1", label: "Lane F1 (%)", term: "f1" as const },
              { key: "drivable_miou", label: "Drivable mIoU (%)", term: "drivable_miou" as const },
              { key: "flicker", label: "Flicker Index (↓)", term: "flicker" as const },
            ].map((row) => {
              const b = baseline.overall[row.key as keyof typeof baseline.overall];
              const l = lumidrive.overall[row.key as keyof typeof lumidrive.overall];
              const t = welch_t_test[row.key];
              return (
                <tr key={row.key}>
                  <td className="py-2.5 pr-4 font-semibold">
                    <TermTooltip term={row.term} label={row.label} />
                  </td>
                  <td className="py-2.5 px-4 font-mono">
                    {b.mean.toFixed(2)} ± {b.std.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-4 font-mono font-semibold text-brand-600 dark:text-brand-400">
                    {l.mean.toFixed(2)} ± {l.std.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-4 font-mono">{t ? t.p_value.toFixed(4) : "—"}</td>
                  <td className="py-2.5 pl-4 font-mono text-slate-500 dark:text-slate-400">
                    {data.paper_reference.baseline[row.key]} → {data.paper_reference.lumidrive[row.key]}
                  </td>
                </tr>
              );
            })}
            <tr>
              <td className="py-2.5 pr-4 font-semibold">Batch-1 Latency (ms)</td>
              <td className="py-2.5 px-4 font-mono">{baseline.performance.latency_ms_mean.toFixed(2)}</td>
              <td className="py-2.5 px-4 font-mono">{lumidrive.performance.latency_ms_mean.toFixed(2)}</td>
              <td className="py-2.5 px-4 font-mono">—</td>
              <td className="py-2.5 pl-4 font-mono text-slate-500 dark:text-slate-400">+1.7 ms delta</td>
            </tr>
          </tbody>
        </table>
      </section>

      {/* Per-Weather Charts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white mb-3">
            Lane IoU (%) per Weather (with Std Error Bars)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={weatherChartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="weather" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="base_iou" name="Baseline (T=1)" fill="#64748b" radius={[4, 4, 0, 0]}>
                  <ErrorBar dataKey="base_iou_err" width={4} strokeWidth={1.5} />
                </Bar>
                <Bar dataKey="lumi_iou" name="LumiDrive (T=4)" fill="#0ea5e9" radius={[4, 4, 0, 0]}>
                  <ErrorBar dataKey="lumi_iou_err" width={4} strokeWidth={1.5} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white mb-3">
            Flicker Index per Weather (Lower is Steadier)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={weatherChartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="weather" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="base_fl" name="Baseline (T=1)" fill="#f97316" radius={[4, 4, 0, 0]}>
                  <ErrorBar dataKey="base_fl_err" width={4} strokeWidth={1.5} />
                </Bar>
                <Bar dataKey="lumi_fl" name="LumiDrive (T=4)" fill="#10b981" radius={[4, 4, 0, 0]}>
                  <ErrorBar dataKey="lumi_fl_err" width={4} strokeWidth={1.5} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Table III (Window Size) & Table IV (Ablations) */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white mb-3">
            Table III: Window Size Trade-off (T=1..4, w/o L_temp)
          </h3>
          <div className="h-56 w-full mb-4">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={windowTradeoffData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="T" tick={{ fontSize: 11 }} />
                <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar yAxisId="left" dataKey="lane_iou" name="Lane IoU (%)" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                <Line yAxisId="right" type="monotone" dataKey="flicker" name="Flicker" stroke="#10b981" strokeWidth={2} />
                <Line yAxisId="right" type="monotone" dataKey="latency_ms" name="Latency (ms)" stroke="#f59e0b" strokeWidth={2} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                <th className="py-1.5">Window</th>
                <th className="py-1.5">Lane IoU</th>
                <th className="py-1.5">Flicker</th>
                <th className="py-1.5">Latency (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800 font-mono">
              {data.experiments.window_size_study.map((w) => (
                <tr key={w.window_size}>
                  <td className="py-1.5 font-semibold">T={w.window_size}</td>
                  <td className="py-1.5">{w.overall.lane_iou.mean.toFixed(2)} ± {w.overall.lane_iou.std.toFixed(2)}</td>
                  <td className="py-1.5">{w.overall.flicker.mean.toFixed(2)}</td>
                  <td className="py-1.5">{w.performance.latency_ms_mean.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Table IV: Ablation Study
            </h3>
            <button
              type="button"
              onClick={() => setAblationSortAsc((s) => !s)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
            >
              <ArrowUpDown className="h-3 w-3" /> Sort by IoU
            </button>
          </div>
          <div className="h-56 w-full mb-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={sortedAblations.map((a) => ({
                  name: a.label,
                  lane_iou: a.overall.lane_iou.mean,
                  flicker: a.overall.flicker.mean,
                }))}
              >
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="lane_iou" name="Lane IoU (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                <th className="py-1.5">Variant</th>
                <th className="py-1.5">Lane IoU</th>
                <th className="py-1.5">Driv mIoU</th>
                <th className="py-1.5">Flicker</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {sortedAblations.map((a) => (
                <tr key={a.slug || a.label}>
                  <td className="py-1.5 font-medium">{a.label}</td>
                  <td className="py-1.5 font-mono">{a.overall.lane_iou.mean.toFixed(2)} ± {a.overall.lane_iou.std.toFixed(2)}</td>
                  <td className="py-1.5 font-mono">{a.overall.drivable_miou.mean.toFixed(2)}</td>
                  <td className="py-1.5 font-mono">{a.overall.flicker.mean.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>

      {/* Stored Qualitative & Matplotlib Figures */}
      {data.figures.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white mb-3">
            Generated Benchmark Figures (PNG Export)
          </h3>
          <div className="grid gap-4 md:grid-cols-3">
            {data.figures.map((figUrl) => {
              const name = figUrl.split("/").pop() || "figure.png";
              return (
                <div key={figUrl} className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-800">
                  <img src={figUrl} alt={name} className="w-full object-contain bg-white" />
                  <div className="flex items-center justify-between px-3 py-2 text-xs">
                    <span className="font-mono truncate">{name}</span>
                    <a
                      href={figUrl}
                      download={name}
                      className="inline-flex items-center gap-1 font-semibold text-brand-600 hover:underline dark:text-brand-400"
                    >
                      <Download className="h-3.5 w-3.5" /> PNG
                    </a>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
};

