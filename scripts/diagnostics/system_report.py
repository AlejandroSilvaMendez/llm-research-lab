"""Report local platform, package versions, disk and memory without installing anything."""

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path

import psutil

PACKAGES = (
    "torch",
    "numpy",
    "tokenizers",
    "safetensors",
    "datasets",
    "pyarrow",
    "polars",
    "zstandard",
    "tqdm",
    "pytest",
    "ruff",
    "PyYAML",
    "tensorboard",
    "psutil",
    "filelock",
    "pip",
)


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(Path(__file__).resolve().parents[2])
    result = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "venv": sys.prefix != sys.base_prefix,
        "cpu_logical": psutil.cpu_count(),
        "ram_total_bytes": memory.total,
        "ram_available_bytes": memory.available,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "tools": {
            name: shutil.which(name) for name in ("git", "wsl", "rocminfo", "hipcc", "amd-smi")
        },
        "packages": {
            name: {"status": "present" if value else "not_installed", "version": value}
            for name, value in ((name, version(name)) for name in PACKAGES)
        },
    }
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(content, end="")


if __name__ == "__main__":
    main()
