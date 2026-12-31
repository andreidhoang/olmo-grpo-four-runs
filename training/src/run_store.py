"""Where every experiment stores its results.

runs/<experiment>/<time>_<name>/
    manifest.json    what ran: arguments, model, versions, GPU, start and end, status
    metrics.jsonl    one line per log() call
    summary.json     final numbers
    *.jsonl          rollouts or graded answers
"""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("torch", "transformers", "vllm", "flash-attn")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _gpus() -> list[str]:
    try:
        query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        return subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip().splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []


def _code_hashes() -> dict[str, str]:
    files = sorted((ROOT / "cs336_alignment").glob("*.py"))
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:12] for path in files}


class RunStore:
    """Use as a context manager, so that a crash is recorded as a failure."""

    def __init__(self, experiment: str, name: str, config: dict, root: Path | None = None):
        started = datetime.now(timezone.utc)
        parent = (root or ROOT / "runs") / experiment
        self.path = parent / f"{started:%Y%m%d-%H%M%S}_{name}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.manifest = {
            "experiment": experiment,
            "name": name,
            "status": "running",
            "started": _now(),
            "finished": None,
            "command": sys.argv,
            "config": config,
            "python": platform.python_version(),
            "packages": {package: _version(package) for package in PACKAGES},
            "gpus": _gpus(),
            "code_sha256": _code_hashes(),
        }
        self._write_manifest()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, error_type, error, traceback) -> None:
        self.manifest["status"] = "finished" if error_type is None else "failed"
        if error_type is not None:
            self.manifest["error"] = f"{error_type.__name__}: {error}"
        self.manifest["finished"] = _now()
        self._write_manifest()

    def _write_manifest(self) -> None:
        self.write_json("manifest.json", self.manifest)

    def log(self, step: int, **metrics) -> None:
        """Append one line to metrics.jsonl. Tensors with one element become numbers."""
        values = {key: value.item() if hasattr(value, "item") else value for key, value in metrics.items()}
        with open(self.path / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, "time": _now(), **values}) + "\n")

    def write_json(self, filename: str, data) -> None:
        (self.path / filename).write_text(json.dumps(data, indent=2) + "\n")

    def write_records(self, filename: str, records: list[dict]) -> None:
        with open(self.path / filename, "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
