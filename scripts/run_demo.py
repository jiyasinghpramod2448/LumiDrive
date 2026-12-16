"""Cross-platform launcher for `make demo`: starts FastAPI backend and Vite frontend together."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    py = sys.executable
    samples_manifest = ROOT / "data" / "samples" / "manifest.json"
    if not samples_manifest.is_file():
        print("[LumiDrive] Generating bundled demo clips...")
        subprocess.run([py, "-m", "ml.data.prepare_tusimple", "--samples"], cwd=ROOT, check=True)

    print("[LumiDrive] Starting FastAPI backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [py, "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=ROOT,
    )

    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    print("[LumiDrive] Starting React frontend on http://127.0.0.1:5173 ...")
    frontend_proc = subprocess.Popen(
        [npm_cmd, "run", "dev", "--", "--host", "0.0.0.0", "--port", "5173"],
        cwd=ROOT / "frontend",
    )

    def _shutdown(*_args: object) -> None:
        print("\n[LumiDrive] Shutting down servers...")
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        while True:
            if backend_proc.poll() is not None or frontend_proc.poll() is not None:
                _shutdown()
            time.sleep(1.0)
    except KeyboardInterrupt:
        _shutdown()


if __name__ == "__main__":
    main()

