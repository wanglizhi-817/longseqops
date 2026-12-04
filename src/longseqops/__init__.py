"""Evidence and budget control plane for industrial long-sequence recommenders."""

from .analysis import analyze_replays
from .benchmark import run_public_benchmark
from .optimizer import optimize_policy

__all__ = ["analyze_replays", "optimize_policy", "run_public_benchmark"]
__version__ = "0.3.1"
