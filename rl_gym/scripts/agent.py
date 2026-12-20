import torch
import torch.nn as nn
from config import AgentConfig


class ACMLP(nn.Module):
    """Shared trunk with two heads: policy logits (action_dim) and state value (value_dim)."""
    def __init__(self, config: AgentConfig):
        super().__init__()
        layers = [nn.Linear(config.input_dim, config.hidden_dim), nn.ReLU()]  # input layer
        for _ in range(config.num_hidden_layers):
            layers.append(nn.Linear(config.hidden_dim, config.hidden_dim))
            layers.append(nn.ReLU())
        self.trunk = nn.Sequential(*layers)
        self.actor_head = nn.Linear(config.hidden_dim, config.action_dim)
        self.critic_head = nn.Linear(config.hidden_dim, config.value_dim)

    def forward(self, x):
        h = self.trunk(x)
        return self.actor_head(h), self.critic_head(h)


class Agent(nn.Module):
    def __init__(self, config: AgentConfig):
        super().__init__()
        self.config = config
        self.net = ACMLP(config)

    def forward(self, x):
        logits, value = self.net(x)
        return logits / (self.config.temperature + 1e-8), value  # temperature scales logits only
