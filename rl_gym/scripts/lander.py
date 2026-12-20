import mlflow
import tracking  # noqa: F401  (pins mlflow to the repo-level data/ folder on import)
import gymnasium as gym
import numpy as np
import ipywidgets as widgets
import matplotlib.pyplot as plt
from IPython.display import clear_output, display
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from collections import deque
from dataclasses import dataclass, asdict, fields
from tqdm.auto import tqdm
from metrics import EpochMetrics, UpdateMetrics
# from run_tools import Run


class PolicyMLP(nn.Module):
    """Basic MLP network, interchangeable for actor and critics"""
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64, n_hidden: int = 0, **kwargs):
        super().__init__()
        self.n_hidden = n_hidden
        self.hidden_dim = hidden_dim
        layers = [nn.Linear(in_dim, hidden_dim), nn.ReLU()]  # Init input layer
        for _ in range(n_hidden):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, out_dim))  # output layer
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        return self.model(x)



# class LunarAgent:
#     def __init__(self, config: PPOConfig, temp: float = 1.0, 
#                  actor: PolicyMLP | None = None, 
#                  critic: PolicyMLP | None = None):
#         self.env = gym.make('LunarLander-v3', render_mode='rgb_array')
#         self.runs: list[Run] = []
#         self.config = config if config is not None else PPOConfig()
#         self.temp = temp
#         self.actor = actor if actor is not None else PolicyMLP(in_dim=self.env.observation_space.shape[0], 
#                                                                out_dim=self.env.action_space.n,
#                                                                **asdict(self.config))
#         self.critic = critic if critic is not None else PolicyMLP(in_dim=self.env.observation_space.shape[0], 
#                                                                   out_dim=1, **asdict(self.config))
#         self.params = list(self.actor.parameters()) + list(self.critic.parameters())
#         self.optimizer = torch.optim.Adam(self.params, lr=self.config.lr)


#     def policy(self, obs, temp: float | None = None):
#         """Action distribution for obs (single state or batch), with temperature-scaled logits."""
#         temp = self.temp if temp is None else temp
#         return torch.distributions.Categorical(logits=self.actor(obs) / (temp + 1e-8))


#     def act(self, obs, temp: float | None = None):
#         """Sample an action for a single observation. Returns (action, log_prob of that action)."""
#         dist = self.policy(obs, temp)
#         action = dist.sample()
#         return action.item(), dist.log_prob(action)


#     def rollout(self, seed = None, record_frames: bool = False):
#         """Roll out one LunarLander episode. Store it in `runs` if `record` is True."""
#         obs, info = self.env.reset(seed=seed)
#         run = Run()
#         run.frames = [self.env.render()] if record_frames else []

#         # Rollout loop for one episode
#         while not run.terminated:
#             # no gradients are needed during rollouts since ppo_update recomputes log probs and values
#             with torch.no_grad():
#                 action, log_prob = self.act(obs)  # sample action from policy
#                 value = self.critic(obs).item()   # estimate value of current state

#             # update run with action and state before stepping the environment
#             run.actions.append(action)
#             run.states.append(obs)
#             run.values.append(value)

#             # update the environment
#             obs, reward, terminated, truncated, info = self.env.step(action)

#             # update run tracking after stepping the environment
#             run.rewards.append(reward)
#             run.log_action_probs.append(log_prob.item())
#             run.total_reward += reward
#             run.steps += 1
#             run.terminated = terminated or truncated
#             run.success = True if reward == 100 else False
#             if record_frames:
#                 run.frames.append(self.env.render())

#         self.env.close()
#         self.runs.append(run)

#         return run


#     def gae_update(self, runs: list[Run] | None = None):
#         """Update GAE (Generalized Advantage Estimation) for each run in runs.
#         Pass the list of runs to update GAE for. If None, update all stored runs.
#         """
#         runs = self.runs if runs is None else runs
#         for run in runs:
#             # scaled rewards keep values and returns in a range the critic can fit; raw rewards stay on the run for logging
#             rewards = [r * self.config.reward_scale for r in run.rewards]
#             values = run.values + [0]  # add a dummy value for the last state
#             gae = 0
#             run.advantages = []

#             # GAE computes advantages as cumulative discounted future rewards estimated by critic in rollouts
#             # estimated value at each time step `t` is deducted; so the TD residual is the 
#             # observed reward less predicted reward *plus* the disctounted future expected reward
#             for t in reversed(range(len(rewards))):
#                 delta = rewards[t] + self.config.gamma * values[t + 1] - values[t]  # TD residual for time step t
#                 gae = delta + self.config.gamma * self.config.lam * gae             # GAE for time step t -- combines TD residual with discounted future advantages
#                 run.advantages.insert(0, gae)

#             # critic targets: lambda-returns, R_t = A_t + V(s_t)
#             run.returns = [adv + v for adv, v in zip(run.advantages, run.values)]


#     def ppo_update(self, runs: list[Run] | None = None, stats_window: int | None = None):
#         """Intermittent PPO update over runs. 
#         Pass the list of runs to update PPO for. If None, update all stored runs.
#         Returns (list of EpochMetrics, UpdateMetrics). Run stats cover the last `stats_window` runs; 
#         if None, all of `runs`.
#         """
#         runs = self.runs if runs is None else runs

#         # flatten per-step data across runs (episodes can have different lengths)
#         def flat(key):
#             return [x for run in runs for x in getattr(run, key)]

#         # normalize advantages across the whole batch (not per run) so that the 
#         # relative advantage of good vs. bad episodes is preserved
#         adv = torch.as_tensor(flat('advantages'), dtype=torch.float32)
#         adv = (adv - adv.mean()) / (adv.std() + 1e-8)

#         # compile dataset and data-loader
#         dataset = torch.utils.data.TensorDataset(
#             torch.as_tensor(np.array(flat('states')), dtype=torch.float32),
#             torch.as_tensor(flat('actions'), dtype=torch.int64),
#             adv,
#             torch.as_tensor(flat('returns'), dtype=torch.float32),
#             torch.as_tensor(flat('log_action_probs'), dtype=torch.float32)
#         )
#         dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

#         # per-epoch metrics
#         history: list[EpochMetrics] = []
#         for _ in range(self.config.epochs):
#             totals = {f.name: 0.0 for f in fields(EpochMetrics)}
#             for batch in dataloader:
#                 states, actions, advantages, returns, log_action_probs = batch
#                 dist = self.policy(states)   # current policy over the batch (same temperature as rollout)
#                 value = self.critic(states)  # estimate value of current state
#                 log_probs_new = dist.log_prob(actions)  # new log probs for taken actions
#                 entropy = dist.entropy().mean()

#                 # clipped objective for PPO
#                 ratio = torch.exp(log_probs_new - log_action_probs)
#                 surr1 = ratio * advantages
#                 surr2 = torch.clamp(ratio, 1.0 - self.config.eps_clip, 1.0 + self.config.eps_clip) * advantages
#                 actor_loss = -torch.min(surr1, surr2).mean()  # aka. policy loss

#                 # value loss for critic -- minimizing brings predicted values closer to 
#                 # the target returns computed from GAE
#                 critic_loss = F.mse_loss(value.squeeze(1), returns)  # aka. value loss

#                 # total loss
#                 loss = (
#                     actor_loss 
#                     + self.config.value_loss_coef * critic_loss
#                     - self.config.entropy_coef * entropy
#                 )

#                 self.optimizer.zero_grad()
#                 loss.backward()
#                 grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.config.max_grad_norm)
#                 self.optimizer.step()

#                 # accumulate sample-weighted metrics for this epoch
#                 n = len(states)
#                 with torch.no_grad():
#                     batch_metrics = EpochMetrics(
#                         actor_loss=actor_loss.item(),
#                         critic_loss=critic_loss.item(),
#                         loss=loss.item(),
#                         entropy=entropy.item(),
#                         ratio_mean=ratio.mean().item(),
#                         clip_fraction=((ratio - 1).abs() > self.config.eps_clip).float().mean().item(),
#                         approx_kl=((ratio - 1) - torch.log(ratio)).mean().item(),
#                         grad_norm=grad_norm.item(),
#                     )
#                 for k, v in asdict(batch_metrics).items():
#                     totals[k] += v * n

#             history.append(EpochMetrics(**{k: v / len(dataset) for k, v in totals.items()}))

#         # per-update stats of the most recent runs (constant across epochs, so computed once)
#         recent = runs[-stats_window:] if stats_window else runs
#         stats = UpdateMetrics(
#             success_rate=sum(run.success for run in recent) / len(recent),
#             average_reward=sum(run.total_reward for run in recent) / len(recent),
#             average_steps=sum(run.steps for run in recent) / len(recent),
#             average_advantage=float(np.mean([a for run in recent for a in run.advantages])),
#         )

#         return history, stats


#     def train(self, runs: int = 1280, ppo_freq: int = 32, lookback_factor: int = 1, run_name: str | None = None):
#         """Train the agent for a given number of runs with PPO updates."""
#         with mlflow.start_run(run_name=run_name):
#             mlflow.log_params(asdict(self.config))
#             mlflow.log_param("epochs", self.config.epochs)
#             mlflow.log_param("runs", runs)
#             step = 0  # global PPO epoch counter for mlflow
#             update_step = 0  # PPO update counter for per-update stats
#             run_times = deque(maxlen=ppo_freq)  # wall-clock seconds per rollout
#             last_loss = None  # mean loss over the epochs of the latest PPO update

#             pbar = tqdm(range(runs), desc="Training", unit="run")
#             for run_idx in pbar:
#                 start = time.perf_counter()
#                 _ = self.rollout(record_frames=False)
#                 run_times.append(time.perf_counter() - start)

#                 # update ppo
#                 if (run_idx + 1) % ppo_freq == 0:
#                     self.gae_update(runs=self.runs[-ppo_freq * lookback_factor:])
#                     history, stats = self.ppo_update(runs=self.runs[-ppo_freq * lookback_factor:], stats_window=ppo_freq)
#                     mlflow.log_metrics(asdict(stats), step=update_step)  # once per update
#                     update_step += 1
#                     for epoch_metrics in history:  # once per epoch
#                         mlflow.log_metrics(asdict(epoch_metrics), step=step)
#                         step += 1
#                     last_loss = float(np.mean([m.loss for m in history]))

#                 recent = self.runs[-ppo_freq:]
#                 pbar.set_postfix({
#                     "avg_steps": f"{np.mean([r.steps for r in recent]):.0f}",
#                     "avg_run_time": f"{np.mean(run_times):.2f}",
#                     "avg_reward": f"{np.mean([r.total_reward for r in recent]):.1f}",
#                     "loss": "-" if last_loss is None else f"{last_loss:.3f}",
#                 })


#     def play_run(self, run_number: int, fps: int = 20):
#         """Play/pause and frame slider for one run."""
#         out = widgets.Output()
#         run = self.runs[run_number]

#         def draw(i):
#             with out:
#                 clear_output(wait=True)
#                 plt.imshow(run.frames[i])
#                 plt.axis('off')
#                 plt.title(f'frame {i}/{len(run.frames) - 1}')
#                 plt.show()

#         last = len(run.frames) - 1
#         play = widgets.Play(value=0, min=0, max=last, interval=int(1000 / fps), description='Play')
#         slider = widgets.IntSlider(value=0, min=0, max=last, description='Frame')
#         widgets.link((play, 'value'), (slider, 'value'))
#         slider.observe(lambda change: draw(change['new']), names='value')
#         draw(0)
#         return widgets.VBox([widgets.HBox([play, slider]), out])