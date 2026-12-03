"""Evidence and budget control plane for industrial long-sequence recommenders."""

from .analysis import analyze_replays
from .optimizer import optimize_policy

__all__ = ["analyze_replays", "optimize_policy"]
__version__ = "0.1.1"
