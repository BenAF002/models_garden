from dataclasses import dataclass

@dataclass
class EpochMetrics:
    """Per-PPO-epoch metrics: sample-weighted means over the epoch's minibatches."""
    actor_loss: float = 0.0
    critic_loss: float = 0.0
    loss: float = 0.0
    entropy: float = 0.0
    ratio_mean: float = 0.0     # mean pi_new / pi_old; drifts from 1 as the policy moves
    clip_fraction: float = 0.0  # share of samples whose ratio is outside the clip range
    approx_kl: float = 0.0      # KL(pi_old || pi_new) estimate: mean((r - 1) - log r) >= 0
    grad_norm: float = 0.0      # global gradient norm before clipping

@dataclass
class UpdateMetrics:
    """Per-PPO-update metrics over the most recent runs."""
    # success_rate: float = 0.0
    average_reward: float = 0.0
    average_steps: float = 0.0
    average_advantage: float = 0.0  # raw (un-normalized) per-step advantage