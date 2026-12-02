"""Check torch, its actual backend, and the intended AMD adapter."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from llm_lab.diagnostics import (  # noqa: E402
    device_options,
    prepare_torch,
    report,
    supervise,
)


def verify(args):
    try:
        _, _, information = prepare_torch(args)
    except (ImportError, RuntimeError, OSError) as error:
        report("fail", "pytorch_device", error=f"{type(error).__name__}: {error}")
        raise SystemExit(1) from None
    report("pass", "pytorch_device", **information)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    device_options(parser)
    raise SystemExit(supervise(verify, parser.parse_args()))
