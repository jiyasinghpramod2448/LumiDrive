import type {
  ExperimentsResponse,
  InferResponse,
  ModelChoice,
  SampleClip,
  TrainingStatus,
  WeatherType,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE || "";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export async function fetchSamples(): Promise<SampleClip[]> {
  const data = await handleJson<{ samples: SampleClip[] }>(await fetch(`${API_BASE}/api/samples`));
  return data.samples;
}

export async function uploadClip(files: File[]): Promise<{ clip_id: string; num_frames: number; thumbnail_b64: string }> {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  const res = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: form });
  return handleJson(res);
}

export async function fetchWeatherPreview(
  clip_id: string,
  weather: WeatherType,
  intensity: number
): Promise<string> {
  const res = await fetch(`${API_BASE}/api/weather/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clip_id, weather, intensity, frame_index: 0 }),
  });
  const data = await handleJson<{ preview_b64: string }>(res);
  return data.preview_b64;
}

export async function fetchWeatherGallery(
  clip_id: string,
  intensity: number
): Promise<Record<WeatherType, string>> {
  const res = await fetch(`${API_BASE}/api/weather/gallery/${encodeURIComponent(clip_id)}?intensity=${intensity}`);
  const data = await handleJson<{ gallery: Record<WeatherType, string> }>(res);
  return data.gallery;
}

export async function runInference(
  clip_id: string,
  weather: WeatherType,
  model: ModelChoice,
  intensity: number
): Promise<InferResponse> {
  const res = await fetch(`${API_BASE}/api/infer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clip_id, weather, model, intensity }),
  });
  return handleJson<InferResponse>(res);
}

export async function fetchResults(): Promise<ExperimentsResponse> {
  const res = await fetch(`${API_BASE}/api/results`);
  return handleJson<ExperimentsResponse>(res);
}

export async function fetchTrainingStatus(): Promise<TrainingStatus> {
  const res = await fetch(`${API_BASE}/api/train/status`);
  return handleJson<TrainingStatus>(res);
}

export async function startTraining(params: {
  config_name: string;
  epochs: number;
  batch_size: number;
  seed: number;
}): Promise<TrainingStatus> {
  const res = await fetch(`${API_BASE}/api/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return handleJson<TrainingStatus>(res);
}

export async function stopTraining(): Promise<TrainingStatus> {
  const res = await fetch(`${API_BASE}/api/train/stop`, { method: "POST" });
  return handleJson<TrainingStatus>(res);
}

export function createTrainingEventSource(): EventSource {
  return new EventSource(`${API_BASE}/api/train/stream`);
}

