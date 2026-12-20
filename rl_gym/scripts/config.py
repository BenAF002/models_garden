from dataclasses import dataclass

@dataclass
class AgentConfig:
    """Agent configuration."""
    input_dim: int
    action_dim: int      # dimension of the action space
    value_dim:  int = 1  # dimension of the value space (typically 1 for state-value function)
    hidden_dim: int = 128
    num_hidden_layers: int = 1
    temperature: float = 1.0  # temperature for action sampling

@dataclass
class PPOConfig:
    """PPO configuration."""
    update_freq_episodes: int = 32  # number of episodes between PPO updates
    epochs: int = 10  # number of PPO update epochs
    batch_size: int = 64
    lr: float = 3e-4
    eps_clip: float = 0.2
    gamma: float = 0.99  # TD discount factor
    lam: float = 0.95    # GAE lambda parameter (discounts future advantages; bias-variance tradeoff)
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.10
    reward_scale: float = 0.01  # rewards are multiplied by this in GAE so values/returns stay O(1-10)
    max_grad_norm: float = 0.5  # gradient clipping threshold
