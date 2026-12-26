"""Capture only reproducibility metadata. No machine identifiers or absolute paths."""

import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch


def main():
    results = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "packages": {
            k: version(k)
            for k in [
                "numpy",
                "scipy",
                "h5py",
                "opencv-python",
                "transformers",
                "matplotlib",
            ]
        },
        "cuda_device": torch.cuda.get_device_name(0),
        "capacity_MiB": torch.cuda.get_device_properties(0).total_memory / 2**20,
    }
    Path("results/environment.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
