"""Device selection, reproducible run boundaries and artifact handling."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch


def select_device(name: str) -> torch.device:
    """Resolve auto, refusing a requested but unavailable GPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Use --device cpu or a CUDA-enabled PyTorch build.")
    return torch.device(name)


@contextmanager
def seeded_run(seed: int, device: torch.device, *, smoke: bool):
    """Isolate NumPy and PyTorch state between sequential training calls."""
    rng = np.random.get_state()
    threads = torch.get_num_threads()
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        try:
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            if smoke:
                torch.set_num_threads(1)
            yield
        finally:
            np.random.set_state(rng)
            if smoke:
                torch.set_num_threads(threads)


def make_run_dir(directory: Path) -> Path:
    """Refuse to mix outputs from different runs."""
    if directory.is_dir() and any(directory.iterdir()):
        raise FileExistsError(f"Choose a new or empty --output directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def file_digest(path: Path) -> str:
    """Compute a portable SHA-256 fingerprint without recording local paths."""
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, content: dict) -> None:
    """Reject non-finite metrics and refuse to overwrite another run."""
    encoded = json.dumps(content, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def run_cli(function) -> None:
    """Report actionable input and numerical errors while preserving API exceptions."""
    try:
        function()
    except (ValueError, OSError, ArithmeticError, torch.cuda.OutOfMemoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
