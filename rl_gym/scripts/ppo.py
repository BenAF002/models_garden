from logging import config

import mlflow
from dataclasses import asdict, fields
import torch
import torch.nn.functional as F
from tqdm import tqdm
import run_tools as rt
from agent import Agent
from metrics import EpochMetrics, UpdateMetrics
from config import PPOConfig


def gae_update(config: PPOConfig, rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor | None = None):
    """Vectorized GAE (Generalized Advantage Estimation).

    rewards, values: shape (T,) or (B, T); time is the last dim. Episodes of
    different lengths are right-padded and marked by `mask` (True = real step,
    same shape; None = all real). The value after each episode's last real step
    is taken to be 0 (terminal), and padded steps contribute nothing.

    Returns (advantages, returns) with the same shape as the inputs, zero at
    padded steps.
    """
    if mask is None:
        mask = torch.ones_like(rewards, dtype=torch.bool)
    mask = mask.to(rewards.dtype)
    rewards, values = rewards * mask, values * mask
    # scaled rewards keep values and returns in a range the critic can fit
    rewards = rewards * config.reward_scale
    T = rewards.shape[-1]

    # TD residual for every step at once:
    #   delta_t = r_t + gamma * V(s_{t+1}) - V(s_t),  with V(s_T) = 0
    next_values = torch.cat([values[..., 1:], torch.zeros_like(values[..., :1])], dim=-1) # append 0 for terminal state
    deltas = (rewards + config.gamma * next_values - values) * mask  # padded steps have no TD error

    # Advantages are computed as discounted sums of future deltas:
    #   A_t = sum_{j>=t} (gamma*lam)^(j-t) * delta_j
    # Exact (no c^-t rescaling, so no overflow for long T), but O(T^2) memory.
    c = config.gamma * config.lam
    idx = torch.arange(T, device=rewards.device)
    diff = idx[None, :] - idx[:, None]  # j - t
    M = (c ** diff.clamp(min=0).to(deltas.dtype)) * (diff >= 0)
    advantages = deltas @ M.T

    # critic targets: lambda-returns, R_t = A_t + V(s_t)
    returns = (advantages + values) * mask
    return advantages, returns


def ppo_update(config: PPOConfig, agent: Agent, loader: rt.RolloutLoader, optimizer: torch.optim.Optimizer):
    """Perform a PPO update on every rollout held by `loader`.

    Intended use per training iteration:
        eps = [rollout(env, agent, n_envs) for _ in range(rollouts_per_update)]   # or until a step budget is hit
        loader = RolloutLoader(eps, batch_size=config.batch_size)
        ppo_update(config, agent, loader, optimizer)
    """
    agent.train()  # set agent to training mode

    # GAE over all episodes in the loader at once: (B, T) with B = total episodes across rollouts
    ds = loader.dataset
    eps = ds.episodes
    advantages, returns = gae_update(config, eps.rewards, eps.values, eps.mask)
    # normalise advantages over real steps only
    adv_real = advantages[eps.mask]
    advantages = (advantages - adv_real.mean()) / (adv_real.std() + 1e-8)
    ds.set_targets(advantages, returns)  # loader now yields (..., advantage, return)

    # per-update metrics
    update_metrics = UpdateMetrics(
        average_reward=eps.rewards[eps.mask].sum().item() / ds.episodes.states.shape[0],
        average_advantage=adv_real.sum().item() / ds.episodes.states.shape[0],
        average_steps=eps.steps.to(torch.float32).mean().item(),
    )

    # per-epoch metrics
    epoch_metrics: list[EpochMetrics] = []
    for _ in range(config.epochs):
        totals = {f.name: 0.0 for f in fields(EpochMetrics)}  # for tracking epoch totals
        n_total = 0
        for states, actions, log_probs_old, rewards, values, adv, ret in loader:
            logits, value_pred = agent(states)
            dist = torch.distributions.Categorical(logits=logits)
            log_probs = dist.log_prob(actions)
            ratio = torch.exp(log_probs - log_probs_old)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - config.eps_clip, 1.0 + config.eps_clip) * adv
            policy_loss = -torch.min(surr1, surr2).mean()

            # value loss for critic -- minimizing brings predicted values closer to 
            # the target returns computed from GAE
            value_loss = F.mse_loss(value_pred.squeeze(1), ret)  # aka. value loss
            entropy = dist.entropy().mean()

            # total loss
            loss = (
                policy_loss 
                + config.value_loss_coef * value_loss
                - config.entropy_coef * entropy
            )

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
            optimizer.step()

            # accumulate sample-weighted metrics over every minibatch of this epoch
            n = len(states)
            n_total += n
            with torch.no_grad():
                batch_metrics = EpochMetrics(
                    actor_loss=policy_loss.item(),
                    critic_loss=value_loss.item(),
                    loss=loss.item(),
                    entropy=entropy.item(),
                    ratio_mean=ratio.mean().item(),
                    clip_fraction=((ratio - 1).abs() > config.eps_clip).float().mean().item(),
                    approx_kl=((ratio - 1) - torch.log(ratio)).mean().item(),
                    grad_norm=grad_norm.item(),
                )
            for k, v in asdict(batch_metrics).items():
                totals[k] += v * n
        epoch_metrics.append(EpochMetrics(**{k: v / n_total for k, v in totals.items()}))

    return update_metrics, epoch_metrics


def train_ppo(config: PPOConfig, agent: Agent, optimizer: torch.optim.Optimizer, env, 
              n_envs: int = 4, total_episodes: int = 1024, run_name: str = None):
    """PPO training loop.

    Args:
        config: PPO configuration.
        agent: The agent to be trained.
        optimizer: Optimizer for updating the agent's parameters.
        env: The environment to interact with.
        n_envs: Number of parallel environments.
        total_episodes: Total number of episodes to train.
        run_name: Optional name for the training run in MLflow.
    """
    # assert that update frequency and environment counts are valid
    assert isinstance(config.update_freq_episodes, int) and config.update_freq_episodes > 0, "update_freq_episodes must be a positive integer"
    assert isinstance(total_episodes, int) and total_episodes > 0, "total_episodes must be a positive integer"
    assert isinstance(n_envs, int) and n_envs > 0, "n_envs must be a positive integer"
    assert n_envs <= config.update_freq_episodes, "Number of parallel environments must be less than or equal to update_freq_episodes."
    assert config.update_freq_episodes % n_envs == 0, "update_freq_episodes must be divisible by the number of parallel environments."

    total_episodes = ((total_episodes + n_envs - 1) // n_envs) * n_envs

    with mlflow.start_run(run_name=run_name), tqdm(total=total_episodes, unit="ep") as pbar:
        mlflow.log_params({
            "update_method":  "PPO",
            "n_parallel_envs": n_envs,
            "total_episodes":  total_episodes,
        })
        mlflow.log_params(asdict(config))        # log PPO configuration parameters
        mlflow.log_params(asdict(agent.config))  # log agent configuration parameters

        eps_buffer = []
        n_eps, n_steps, n_updates = 0, 0, 0  # counters for ppo update frequency
        update_bool = False
        for n_episode in range(total_episodes // n_envs):
            eps_buffer.append(rt.rollout(env, agent, n_envs))
            n_eps += n_envs
            n_steps += int(eps_buffer[-1].steps.sum().item())  # update step counter based on the latest rollout
            
            if n_eps >= config.update_freq_episodes:
                update_bool = True
            elif n_episode == (total_episodes // n_envs) - 1:  # always update on the last batch of episodes
                update_bool = True

            if update_bool:
                # do the update
                loader = rt.RolloutLoader(eps_buffer)
                update_metrics, epoch_metrics = ppo_update(config, agent, loader, optimizer)

                # log update metrics to MLflow
                for epoch in epoch_metrics:
                    mlflow.log_metrics(asdict(epoch), step=n_updates)
                mlflow.log_metrics(asdict(update_metrics), step=n_updates)

                # update pbar
                pbar.update(n_envs * len(eps_buffer))
                pbar.set_postfix(
                    avg_reward=f"{torch.cat([ep.rewards.sum(-1) for ep in eps_buffer]).mean():,.2f}",
                    avg_steps=f"{n_steps / n_eps:,.0f}",
                    update_samples=f"{n_steps:,.0f}",
                    update_eps=f"{n_eps:,.0f}",
                    update=n_updates
                )

                # reset counters and buffer after update
                eps_buffer, n_steps, n_eps = [], 0, 0
                update_bool = False
                n_updates += 1

