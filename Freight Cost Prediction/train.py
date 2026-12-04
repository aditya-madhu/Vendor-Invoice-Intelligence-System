"""Compatibility entry point for the shared Version 2 training workflow."""

import sys
from pathlib import Path

# A direct script invocation puts only this legacy subdirectory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from viis.train import main


if __name__ == "__main__":
    main()
