export type WeatherType = "clear" | "rain" | "fog" | "night" | "transition";
export type ModelChoice = "baseline" | "lumidrive" | "both";

export interface SampleClip {
  id: string;
  title: string;
  description: string;
  num_frames: number;
  fps: number;
  thumbnail_b64: string;
}

export interface FramePrediction {
  frame_index: number;
  lane_mask_b64: string;
  drivable_mask_b64: string;
  composite_b64: string;
  lane_coverage_pct: number;
  drivable_coverage_pct: number;
}

export interface SingleModelResult {
  model: string;
  checkpoint_loaded: boolean;
  param_count: number;
  latency_ms_per_frame: number;
  latency_ms_total: number;
  mean_flicker: number;
  flicker_series: number[];
  frames: FramePrediction[];
}

export interface InferResponse {
  weather: WeatherType;
  intensity: number;
  num_frames: number;
  device: string;
  input_frames_b64: string[];
  results: {
    baseline?: SingleModelResult;
    lumidrive?: SingleModelResult;
  };
}

export interface StatPair {
  mean: number;
  std: number;
  values?: number[];
}

export interface ModelAggregate {
  param_count: number;
  window_size: number;
  label?: string;
  slug?: string;
  overall: {
    lane_iou: StatPair;
    lane_f1: StatPair;
    drivable_miou: StatPair;
    flicker: StatPair;
  };
  per_weather: Record<
    WeatherType,
    {
      lane_iou: StatPair;
      lane_f1: StatPair;
      drivable_miou: StatPair;
      flicker: StatPair;
    }
  >;
  performance: {
    latency_ms_mean: number;
    latency_ms_std: number;
    peak_memory_mb: number;
  };
  per_seed?: Array<{
    seed: number;
    overall: Record<string, number>;
    per_weather: Record<WeatherType, Record<string, number>>;
    performance: { latency_ms_mean: number; peak_memory_mb: number };
  }>;
}

export interface ExperimentsResponse {
  dataset_mode: string;
  data_dir: string;
  epochs: number;
  seeds: number[];
  paper_reference: {
    baseline: Record<string, number>;
    lumidrive: Record<string, number>;
  };
  experiments: {
    baseline_vs_lumidrive: {
      baseline: ModelAggregate;
      lumidrive: ModelAggregate;
      welch_t_test: Record<string, { t_stat: number; p_value: number }>;
    };
    window_size_study: ModelAggregate[];
    ablations: ModelAggregate[];
  };
  figures: string[];
  csv_exports: string[];
}

export interface TrainingEpochRecord {
  epoch: number;
  lr: number;
  loss: number;
  l_lane: number;
  l_driv: number;
  l_ctc: number;
  l_temp: number;
  val_lane_iou: number;
  val_lane_f1: number;
  val_drivable_miou: number;
  val_score: number;
  is_best: boolean;
}

export interface TrainingStatus {
  running: boolean;
  config_name: string | null;
  epochs: number;
  current_epoch: number;
  history: TrainingEpochRecord[];
  error: string | null;
}

