"""Background training manager supporting SSE streaming for the optional Training tab."""

from __future__ import annotations

import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any

from ml.train.trainer import load_config, train_run

logger = logging.getLogger(__name__)
CONFIG_DIR = Path(__file__).resolve().parents[1] / "ml" / "configs"


class TrainingManager:
    """Runs at most one background training job and broadcasts epoch events via SSE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        self._status: dict[str, Any] = {
            "running": False,
            "config_name": None,
            "epochs": 0,
            "current_epoch": 0,
            "history": [],
            "error": None,
        }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def _broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            for q in list(self._subscribers):
                q.put(event)

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._lock:
            self._subscribers.append(q)
            q.put({"type": "snapshot", **self._status})
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def start(
        self,
        config_name: str = "lumidrive",
        epochs: int = 5,
        batch_size: int = 8,
        seed: int = 0,
        data_dir: str = "data/synthetic_tusimple",
    ) -> dict[str, Any]:
        with self._lock:
            if self._status["running"]:
                raise RuntimeError("A training run is already in progress.")
            cfg_path = CONFIG_DIR / f"{config_name}.yaml"
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Unknown training config '{config_name}'.")
            cfg = load_config(cfg_path)
            self._stop_event.clear()
            self._status = {
                "running": True,
                "config_name": config_name,
                "epochs": epochs,
                "current_epoch": 0,
                "history": [],
                "error": None,
            }

        def _worker() -> None:
            try:
                def _on_epoch(rec: dict[str, Any]) -> None:
                    with self._lock:
                        self._status["current_epoch"] = rec["epoch"]
                        self._status["history"].append(rec)
                    self._broadcast({"type": "epoch", "record": rec})

                res = train_run(
                    config=cfg,
                    data_dir=data_dir,
                    output_dir=f"runs/live_{config_name}",
                    seed=seed,
                    epochs_override=epochs,
                    batch_size_override=batch_size,
                    on_epoch_end=_on_epoch,
                    stop_event=self._stop_event,
                )
                with self._lock:
                    self._status["running"] = False
                self._broadcast({"type": "complete", "summary": res})
            except Exception as exc:
                logger.exception("Live training failed.")
                with self._lock:
                    self._status["running"] = False
                    self._status["error"] = str(exc)
                self._broadcast({"type": "error", "message": str(exc)})

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        return self.get_status()

