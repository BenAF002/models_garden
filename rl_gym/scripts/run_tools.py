import numpy as np
import torch
import torch.nn as nn
import copy
from torch.utils.data import DataLoader, Dataset
from dataclasses import dataclass, field

@dataclass
class Episodes:
    """A batch of B episodes, padded to T = max episode length.

    states is (B, T, obs_dim); every other tensor is (B, T). Padded steps have
    mask == False and all-zero contents.
    """
    states: torch.Tensor
    actions: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    log_action_probs: torch.Tensor
    mask: torch.Tensor      # (B, T) bool, True for real steps
    terminated: torch.Tensor  # (B,) bool, True if the env ended (vs. hit nothing/truncated)

    @property
    def steps(self) -> torch.Tensor:
        """(B,) number of real steps per episode."""
        return self.mask.sum(-1)

    @property
    def total_reward(self) -> torch.Tensor:
        """(B,) undiscounted return per episode."""
        return self.rewards.sum(-1)

    def __len__(self):
        return self.states.shape[0]

    @staticmethod
    def cat(batches: "list[Episodes]") -> "Episodes":
        """Concatenate rollouts along B, zero-padding each to the longest T."""
        T = max(b.mask.shape[1] for b in batches)
        def pad(x, b):  # pad dim 1 on the right
            extra = T - b.mask.shape[1]
            return torch.nn.functional.pad(x, (0, 0) * (x.dim() - 2) + (0, extra))
        fields = ("states", "actions", "values", "rewards", "log_action_probs", "mask")
        out = {f: torch.cat([pad(getattr(b, f), b) for b in batches]) for f in fields}
        out["terminated"] = torch.cat([b.terminated for b in batches])
        return Episodes(**out)


def rollout(env, agent, n_envs: int = 1, seeds: list[int] | None = None) -> Episodes:
    """Collect rollouts from n_envs copies of `env`, stepped in lockstep with one
    batched agent forward pass per step. Envs that finish early are dropped from the
    forward pass and their remaining steps are zero-padded (see `Episodes.mask`).
    """
    envs = [copy.deepcopy(env) for _ in range(n_envs)]
    obs = torch.tensor(
        np.stack([e.reset(seed=None if seeds is None else seeds[i])[0] for i, e in enumerate(envs)]),
        dtype=torch.float32,
    )  # (B, obs_dim)
    active = list(range(n_envs))
    terminated = torch.zeros(n_envs, dtype=torch.bool)

    # per-step records over *all* envs, zero-filled for envs that are already done
    states, actions, values, rewards, log_probs, masks = [], [], [], [], [], []

    while active:
        idx = torch.tensor(active)
        with torch.no_grad():  # ppo_update recomputes log probs and values with grad
            logits, v = agent.forward(obs[idx])
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            lp = dist.log_prob(a)
        if v.dim() > 1 and v.shape[-1] == 1:
            v = v.squeeze(-1)

        s_t = torch.zeros_like(obs); s_t[idx] = obs[idx]
        a_t = torch.zeros(n_envs, dtype=a.dtype); a_t[idx] = a
        v_t = torch.zeros(n_envs, dtype=v.dtype); v_t[idx] = v
        lp_t = torch.zeros(n_envs, dtype=lp.dtype); lp_t[idx] = lp
        r_t = torch.zeros(n_envs, dtype=torch.float32)
        m_t = torch.zeros(n_envs, dtype=torch.bool); m_t[idx] = True

        still_active = []
        for j, i in enumerate(active):
            # step the environment with the selected action
            o, r, term, trunc, _ = envs[i].step(a[j].item())
            obs[i] = torch.as_tensor(o, dtype=torch.float32)
            r_t[i] = float(r)
            if term or trunc:
                terminated[i] = True
            else:
                still_active.append(i)
        active = still_active

        states.append(s_t); actions.append(a_t); values.append(v_t)
        rewards.append(r_t); log_probs.append(lp_t); masks.append(m_t)

    # stack time on dim 1 -> (B, T, ...)
    return Episodes(
        states=torch.stack(states, dim=1),
        actions=torch.stack(actions, dim=1),
        values=torch.stack(values, dim=1),
        rewards=torch.stack(rewards, dim=1),
        log_action_probs=torch.stack(log_probs, dim=1),
        mask=torch.stack(masks, dim=1),
        terminated=terminated,
    )


class RolloutDataset(Dataset):
    """Dataset over the real (unpadded) steps of one or more rollouts.

    The padded (B, T) layout is kept in `.episodes` (needed for GAE, which runs along
    time per episode). Items are the flat real steps, in the row-major order of
    `episodes.mask`, so a (B, T) tensor `x` lines up with the dataset as `x[mask]`.
    After `set_targets`, items also carry (advantage, return).
    """
    def __init__(self, episodes: "Episodes | list[Episodes]"):
        if not isinstance(episodes, Episodes):
            episodes = Episodes.cat(list(episodes))
        self.episodes = episodes
        m = episodes.mask
        self.states = episodes.states[m]
        self.actions = episodes.actions[m]
        self.log_probs_old = episodes.log_action_probs[m]
        self.rewards = episodes.rewards[m]
        self.values = episodes.values[m]
        self.advantages = None
        self.returns = None

    def set_targets(self, advantages: torch.Tensor, returns: torch.Tensor):
        """Attach (B, T) GAE outputs; padded steps are dropped."""
        m = self.episodes.mask
        self.advantages, self.returns = advantages[m], returns[m]

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        item = (self.states[idx], self.actions[idx], self.log_probs_old[idx], self.rewards[idx], self.values[idx])
        if self.advantages is not None:
            item += (self.advantages[idx], self.returns[idx])
        return item

class RolloutLoader(DataLoader):
    """DataLoader for RolloutDataset."""
    def __init__(self, episodes: "Episodes | list[Episodes]", batch_size: int = 32, shuffle: bool = True):
        dataset = RolloutDataset(episodes)
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle)