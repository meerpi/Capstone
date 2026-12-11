"""Shared RL helpers used across PPO trainers and evaluation scripts."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
import torch.nn as nn


def layer_init(
    layer: nn.Module,
    std: float = float(np.sqrt(2)),
    bias_const: float = 0.0,
) -> nn.Module:
    """Initialize a linear layer with orthogonal weights and constant bias."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def clopper_pearson_ci(
    k: int, n: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Return exact Clopper-Pearson binomial confidence interval (low, high)."""
    if n <= 0:
        return (0.0, 1.0)
    low = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (low, high)


def is_better_candidate(
    candidate: dict[str, Any],
    best: dict[str, Any] | None,
    reversal_threshold: float = 2.0,
) -> bool:
    """Compare evaluation candidates lexicographically (safety & chatter first).

    Sort key:
        (crashes == 0, chatter_rank, -crashes, merge_successes, mean_speed_kmh)
    """
    if best is None:
        return True

    def _extract_reversal(d: dict[str, Any]) -> float:
        for k in (
            "action_reversal_rate",
            "reversal_rate",
            "rapid_reversals_per_ep",
            "mean_reversals",
            "mean_rapid_reversals",
            "chatter_rate",
        ):
            if k in d:
                return float(d[k])
        return 0.0

    def _extract_key(d: dict[str, Any]) -> tuple[bool, float, float, float, float]:
        if "crashes" in d:
            crashes = float(d["crashes"])
        elif "crash_rate" in d:
            crashes = float(d["crash_rate"])
        else:
            crashes = 0.0

        rev_rate = _extract_reversal(d)
        chatter_rank = 1.0 if rev_rate <= reversal_threshold else -rev_rate
        merge_succ = float(d.get("merge_successes", 0.0))
        speed = float(d.get("mean_speed_kmh", 0.0))
        return (crashes == 0.0, chatter_rank, -crashes, merge_succ, speed)

    return _extract_key(candidate) > _extract_key(best)
