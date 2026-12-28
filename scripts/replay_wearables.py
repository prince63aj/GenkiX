"""Replay development sensors on a virtual clock with no wall-clock waits."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fatigue.monitoring.simulation import run_simulation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=60.0, help="virtual playback multiplier")
    print(run_simulation(parser.parse_args().speed))
