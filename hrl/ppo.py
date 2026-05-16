import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    total_env_steps: int = 1_000_000
    rollout_steps: int = 2048
    update_epochs: int = 10
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    seed: int = 1


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_sizes=(256, 256), activate_final=False):
        super().__init__()
        layers = []
        last = in_dim
        for size in hidden_sizes:
            layers.append(nn.Linear(last, size))
            layers.append(nn.Tanh())
            last = size
        layers.append(nn.Linear(last, out_dim))
        if activate_final:
            layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ContinuousActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = MLP(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.critic = MLP(obs_dim, 1)

    def get_action(self, obs):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob

    def get_log_prob(self, obs, action):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1)

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)


class DiscreteActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.actor = MLP(obs_dim, act_dim)
        self.critic = MLP(obs_dim, 1)

    def get_action(self, obs, action_mask=None):
        logits = self.actor(obs)
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            logits = logits.masked_fill(~mask, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob

    def get_log_prob(self, obs, action, action_mask=None):
        logits = self.actor(obs)
        if action_mask is not None:
            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=logits.device)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0)
            logits = logits.masked_fill(~mask, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy()

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, dones, last_value, gamma, gae_lambda):
    adv = np.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * (1.0 - dones[t]) - values[t]
        last_gae = delta + gamma * gae_lambda * (1.0 - dones[t]) * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def ppo_update(model, optimizer, obs, actions, log_probs, returns, advantages, config, action_masks=None):
    obs = torch.tensor(obs, dtype=torch.float32)
    actions = torch.tensor(actions)
    log_probs = torch.tensor(log_probs, dtype=torch.float32)
    returns = torch.tensor(returns, dtype=torch.float32)
    advantages = torch.tensor(advantages, dtype=torch.float32)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    num_samples = obs.shape[0]
    indices = np.arange(num_samples)

    for _ in range(config.update_epochs):
        np.random.shuffle(indices)
        for start in range(0, num_samples, config.minibatch_size):
            batch_idx = indices[start:start + config.minibatch_size]
            batch_obs = obs[batch_idx]
            batch_actions = actions[batch_idx]
            batch_old_log_probs = log_probs[batch_idx]
            batch_returns = returns[batch_idx]
            batch_adv = advantages[batch_idx]
            if action_masks is not None:
                batch_masks = action_masks[batch_idx]
                new_log_probs, entropy = model.get_log_prob(batch_obs, batch_actions, batch_masks)
            else:
                new_log_probs, entropy = model.get_log_prob(batch_obs, batch_actions)
            ratio = torch.exp(new_log_probs - batch_old_log_probs)
            clipped = torch.clamp(ratio, 1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
            policy_loss = -torch.min(ratio * batch_adv, clipped * batch_adv).mean()

            values = model.get_value(batch_obs)
            value_loss = (batch_returns - values).pow(2).mean()
            entropy_loss = -entropy.mean()

            loss = policy_loss + config.value_coef * value_loss + config.entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
