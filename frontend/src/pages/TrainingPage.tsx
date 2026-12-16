import React, { useEffect, useState } from "react";
import { Play, Square, ChevronDown, ChevronUp } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  createTrainingEventSource,
  fetchTrainingStatus,
  startTraining,
  stopTraining,
} from "../api";
import type { TrainingStatus } from "../types";

export const TrainingPage: React.FC = () => {
  const [expanded, setExpanded] = useState(true);
  const [configName, setConfigName] = useState("lumidrive");
  const [epochs, setEpochs] = useState(3);
  const [batchSize, setBatchSize] = useState(4);
  const [seed, setSeed] = useState(0);
  const [status, setStatus] = useState<TrainingStatus>({
    running: false,
    config_name: null,
    epochs: 0,
    current_epoch: 0,
    history: [],
    error: null,
  });
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchTrainingStatus().then(setStatus).catch(() => undefined);
    const es = createTrainingEventSource();
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot") {
          setStatus(msg);
        } else if (msg.type === "epoch") {
          setStatus((prev) => ({
            ...prev,
            running: true,
            current_epoch: msg.record.epoch,
            history: [...prev.history, msg.record],
          }));
        } else if (msg.type === "complete") {
          setStatus((prev) => ({ ...prev, running: false }));
        } else if (msg.type === "error") {
          setStatus((prev) => ({ ...prev, running: false, error: msg.message }));
        }
      } catch {
        // ignore keepalive
      }
    };
    return () => es.close();
  }, []);

  const handleStart = async () => {
    setError(null);
    try {
      const next = await startTraining({ config_name: configName, epochs, batch_size: batchSize, seed });
      setStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start training.");
    }
  };

  const handleStop = async () => {
    try {
      const next = await stopTraining();
      setStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop training.");
    }
  };

  const bestRecord = status.history.reduce<(typeof status.history)[0] | null>(
    (best, r) => (!best || r.val_score > best.val_score ? r : best),
    null
  );

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="flex w-full items-center justify-between p-5 text-left"
        >
          <div>
            <h1 className="text-xl font-bold text-slate-900 dark:text-white">
              Live Training Console (Optional)
            </h1>
            <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
              Start or stop a live training run on the synthetic or TuSimple dataset and watch loss/IoU stream over SSE.
            </p>
          </div>
          {expanded ? <ChevronUp className="h-5 w-5" /> : <ChevronDown className="h-5 w-5" />}
        </button>

        {expanded && (
          <div className="border-t border-slate-200 p-5 space-y-5 dark:border-slate-800">
            {(error || status.error) && (
              <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-200">
                {error || status.error}
              </div>
            )}

            <div className="grid gap-4 sm:grid-cols-5 items-end">
              <label className="text-xs font-medium space-y-1">
                <span>Config</span>
                <select
                  value={configName}
                  onChange={(e) => setConfigName(e.target.value)}
                  disabled={status.running}
                  className="block w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                >
                  <option value="lumidrive">LumiDrive (T=4)</option>
                  <option value="baseline">Baseline (T=1)</option>
                  <option value="ablation_no_convgru">w/o ConvGRU</option>
                  <option value="ablation_no_temporal">w/o Temporal Loss</option>
                  <option value="ablation_no_attention">w/o Attention Gate</option>
                  <option value="ablation_no_consistency">w/o Consistency Loss</option>
                </select>
              </label>

              <label className="text-xs font-medium space-y-1">
                <span>Epochs</span>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={epochs}
                  disabled={status.running}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="block w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                />
              </label>

              <label className="text-xs font-medium space-y-1">
                <span>Batch Size</span>
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={batchSize}
                  disabled={status.running}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="block w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                />
              </label>

              <label className="text-xs font-medium space-y-1">
                <span>Seed</span>
                <input
                  type="number"
                  min={0}
                  value={seed}
                  disabled={status.running}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="block w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"
                />
              </label>

              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={handleStart}
                  disabled={status.running}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl bg-brand-600 px-3 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" /> Start
                </button>
                <button
                  type="button"
                  onClick={handleStop}
                  disabled={!status.running}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-rose-600 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                >
                  <Square className="h-3.5 w-3.5" /> Stop
                </button>
              </div>
            </div>

            {/* Status Cards */}
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950">
                <div className="text-[11px] text-slate-500">Status</div>
                <div className="mt-1 text-sm font-bold">
                  {status.running
                    ? `Running Epoch ${status.current_epoch}/${status.epochs}`
                    : status.history.length > 0
                    ? "Finished"
                    : "Idle"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950">
                <div className="text-[11px] text-slate-500">Best Checkpoint</div>
                <div className="mt-1 text-sm font-bold">
                  {bestRecord ? `Epoch ${bestRecord.epoch} (Score ${bestRecord.val_score.toFixed(2)})` : "—"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950">
                <div className="text-[11px] text-slate-500">Latest Val Lane IoU / Driv mIoU</div>
                <div className="mt-1 text-sm font-bold">
                  {status.history.length > 0
                    ? `${status.history[status.history.length - 1].val_lane_iou.toFixed(2)}% / ${status.history[status.history.length - 1].val_drivable_miou.toFixed(2)}%`
                    : "—"}
                </div>
              </div>
            </div>

            {/* Live Charts */}
            <div className="grid gap-5 lg:grid-cols-2">
              <div className="h-56 rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                <div className="mb-1 text-xs font-semibold">Training Loss Curve</div>
                <ResponsiveContainer width="100%" height="90%">
                  <LineChart data={status.history}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="loss" name="Total Loss" stroke="#ef4444" strokeWidth={2} />
                    <Line type="monotone" dataKey="l_lane" name="Lane Loss" stroke="#0ea5e9" strokeWidth={1.5} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="h-56 rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                <div className="mb-1 text-xs font-semibold">Validation IoU / mIoU (%)</div>
                <ResponsiveContainer width="100%" height="90%">
                  <LineChart data={status.history}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="val_lane_iou" name="Val Lane IoU" stroke="#0ea5e9" strokeWidth={2} />
                    <Line type="monotone" dataKey="val_drivable_miou" name="Val Driv mIoU" stroke="#10b981" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

