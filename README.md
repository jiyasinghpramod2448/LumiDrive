# LumiDrive

LumiDrive is a temporal road-perception project for lane-marking and drivable-area segmentation in adverse weather. Its model combines a shared visual backbone, feature pyramid, ConvGRU temporal memory, and attention gate to use context across video frames. See [the architecture reference](docs/architecture.md) for implementation details.

The web demo includes bundled sample clips, video or frame uploads, weather previews, side-by-side model inference, benchmark results, and optional live training.

## Requirements

- Python 3.12
- Node.js 20 or newer and npm
- Docker Compose (optional, for containerized startup)

## Local Setup

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Set-Location frontend
npm ci
Set-Location ..
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd frontend
npm ci
cd ..
```

## Run Locally

Start the backend from the project root in one terminal:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in a second terminal:

```bash
cd frontend
npm run dev -- --host 127.0.0.1
```

Open the frontend at <http://127.0.0.1:5173/>. The API is at <http://127.0.0.1:8000/> and its interactive documentation is at <http://127.0.0.1:8000/docs>. Vite proxies `/api` requests to the local backend.

## Run With Docker

From the project root, build and start both services:

```bash
docker compose up --build
```

The frontend is available at <http://localhost:5173/> and the API docs at <http://localhost:8000/docs>. Stop the services with `Ctrl+C`; use `docker compose down` to remove the containers.

## Deploy to Render

The root `render.yaml` defines a single Docker web service. Push the repository to GitHub, then in the Render Dashboard choose **New + > Blueprint**, select this repository, and apply the Blueprint. Render builds the frontend into the backend image, serves the UI and API from one origin, and checks `/api/health` during deployment.

After deployment, the service URL serves the app and `/docs` serves the API documentation. The Blueprint uses Render's free web-service plan, which can sleep when idle and has an ephemeral filesystem. Uploaded clips and generated training files are not durable there; model checkpoints are also not included in Git.

## Models and Checkpoints

Model checkpoints are not included in this repository. If `checkpoints/baseline_best.pt` or `checkpoints/lumidrive_best.pt` is missing, the API loads that model architecture with untrained demo weights so the application can still run. Predictions from this fallback are not trained-model results. Checkpoints are ignored by Git; train models locally or provide the checkpoint files separately for trained inference.

## Tests and Build

With the Python virtual environment activated, run the backend and ML tests:

```bash
python -m pytest ml/tests -v
```

Build and type-check the frontend:

```bash
cd frontend
npm run build
```

## Training and Experiments

Generate the synthetic demo data and run the synthetic experiment suite:

```bash
python -m ml.data.prepare_tusimple --synthetic --samples --num-clips 24
python -m ml.eval.experiments --mode synthetic_demo --epochs 10 --batch-size 4 --seeds 0 1 2
```

To run the TuSimple experiment suite, place the prepared dataset under `data/tusimple` and run:

```bash
python -m ml.eval.experiments --mode tusimple_full --data-dir data/tusimple --epochs 10 --seeds 0 1 2
```

Generated data, run outputs, and model checkpoints are local artifacts and are excluded from Git. Existing result tables and figures are in `results/`.

## Repository Layout

- `backend/` - FastAPI application, inference, and training management
- `frontend/` - React and Vite web application
- `ml/` - Models, datasets, losses, training, evaluation, and tests
- `data/samples/` - Bundled demo clips
- `results/` - Experiment summaries, tables, and figures
- `docs/` - Architecture reference