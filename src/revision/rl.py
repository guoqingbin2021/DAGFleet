"""CPU reinforcement-learning controls for the measured DAGFleet simulator.

Only the shared, per-aircraft actor is needed at evaluation. Policies train
from rewards and their own sampled actions. No teacher or test rollouts.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


NAMES = ("ppo", "sac", "td3", "mappo")
OBS = 32
HIDDEN = 64
GAMMA = 0.95
TAU = 0.005
LR = 3e-4
_LOG_2PI = math.log(2 * math.pi)


def _obs(a, fleet=None):
    a = np.asarray(a, dtype=np.float32)
    if (a.ndim != 2 or a.shape[1] != OBS or (fleet is not None and a.shape[0] != fleet)
            or not np.isfinite(a).all()):
        raise ValueError("Expected finite observation of shape (fleet, 32)")
    return a


class _Stream:
    """Snapshot observations, including environments that reuse mutable arrays."""
    def __init__(self, factory, steps):
        self.factory = factory
        self.episode = self.t = 0
        self.steps = steps
        self.env = factory(0)
        self.obs = _obs(self.env.obs()).copy()
        self.fleet = len(self.obs)
        if not self.fleet:
            raise ValueError("RL requires at least one active UAV")

    def advance(self, action):
        if action.shape != (self.fleet, 2) or not np.all(np.abs(action) <= 1):
            raise ValueError("Invalid training action")
        reward, done = self.env.step(action.copy())
        if not math.isfinite(float(reward)) or not isinstance(done, (bool, np.bool_)):
            raise ValueError("Invalid reward or terminal flag")
        self.t += 1
        if done:
            successor = np.zeros_like(self.obs)
            if self.t < self.steps:
                self.episode += 1
                self.env = self.factory(self.episode)
                self.obs = _obs(self.env.obs(), self.fleet).copy()
        else:
            self.obs = _obs(self.env.obs(), self.fleet).copy()
            successor = self.obs
        return float(reward), bool(done), successor


class _Actor(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.fc1 = nn.Linear(OBS, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN)
        self.mu = nn.Linear(HIDDEN, 2)
        if name == "sac":
            self.sigma = nn.Linear(HIDDEN, 2)
        elif name in ("ppo", "mappo"):
            self.logstd = nn.Parameter(torch.full((2,), -0.5))

    def forward(self, obs):
        return F.silu(self.fc2(F.silu(self.fc1(obs))))

    def mean(self, obs):
        return self.mu(self(obs))

    def sac_sample(self, obs):
        features = self(obs)
        mu = self.mu(features)
        logstd = self.sigma(features).clamp(-5., 1.)
        eps = torch.randn_like(mu)
        z = mu + logstd.exp() * eps
        # Change of variables for tanh, evaluated before numerical saturation.
        logjac = 2 * (math.log(2.) - z - F.softplus(-2 * z))
        log_prob = -0.5 * (eps.square() + _LOG_2PI) - logstd - logjac
        return z.tanh(), log_prob.sum(dim=(-2, -1))


def predict(name, state, obs):
    """Deterministic actor inference. State is a CPU tensor state_dict."""
    if name not in NAMES:
        raise ValueError(name)
    with torch.no_grad():
        z = torch.from_numpy(_obs(obs).copy(order="C"))
        for layer in ("fc1", "fc2", "mu"):
            z = F.linear(z, state[layer + ".weight"], state[layer + ".bias"])
            if layer != "mu":
                z = F.silu(z)
        a = z.tanh().numpy()
        if not np.isfinite(a).all():
            raise FloatingPointError("Non-finite RL action")
        return a


def _network(n):
    return nn.Sequential(nn.Linear(n, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN),
                         nn.SiLU(), nn.Linear(HIDDEN, 1))


def _update(opt, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite RL training objective")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(
        [p for g in opt.param_groups for p in g["params"]], 1., error_if_nonfinite=True)
    opt.step()


def _ll(z, mu, ls):
    # Pre-tanh Gaussian likelihood. The tanh Jacobian cancels in the PPO ratio.
    return (-0.5 * (((z - mu) * (-ls).exp()).square() + _LOG_2PI) - ls).sum(-1)


def _on_policy(actor, env, multi):
    """Joint-action PPO with a factored baseline, or shared-policy MAPPO."""
    fleet = env.fleet
    value = _network(OBS * fleet if multi else OBS)
    opt = torch.optim.Adam([*actor.parameters(), *value.parameters()], lr=LR)

    def v(x):
        if multi:
            return value(x.flatten(1)).squeeze(-1)
        return value(x).mean(dim=1).squeeze(-1)

    while env.t < env.steps:
        length = min(192, env.steps - env.t)
        states, draws, rewards, terminal = [], [], [], []
        with torch.no_grad():
            for _ in range(length):
                x = torch.from_numpy(env.obs)
                mu = actor.mean(x)
                z = mu + torch.randn_like(mu) * actor.logstd.clamp(-4, 1).exp()
                r, done, _ = env.advance(z.tanh().numpy())
                states.append(x)
                draws.append(z)
                rewards.append(r)
                terminal.append(done)
            x, z = torch.stack(states), torch.stack(draws)
            old_lp = _ll(z, actor.mean(x), actor.logstd.clamp(-4, 1))
            values = v(x)
            future = 0. if terminal[-1] else v(torch.from_numpy(env.obs)[None])[0]
            adv = torch.empty_like(values)
            gae = 0.
            for t in reversed(range(length)):
                discount = 0. if terminal[t] else GAMMA
                delta = rewards[t] + discount * future - values[t]
                gae = delta + discount * .95 * gae
                adv[t] = gae
                future = values[t]
            returns = values + adv
            if length > 1:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        for _ in range(4):
            for idx in torch.randperm(length).split(64):
                ls = actor.logstd.clamp(-4, 1)
                diff = _ll(z[idx], actor.mean(x[idx]), ls) - old_lp[idx]
                if multi:
                    ratio, a = diff.exp(), adv[idx, None]
                else:
                    ratio, a = diff.sum(-1).exp(), adv[idx]
                clip = torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a)
                baseline_loss = F.mse_loss(v(x[idx]), returns[idx])
                entropy = (ls + .5 * (1 + _LOG_2PI)).sum()
                _update(opt, -clip.mean() + .5 * baseline_loss - .005 * entropy)


class _Twin(nn.Module):
    def __init__(self, fleet):
        super().__init__()
        self.first = _network(fleet * (OBS + 2))
        self.second = _network(fleet * (OBS + 2))

    def forward(self, x, a):
        joint = torch.cat((x, a), dim=-1).flatten(1)
        return self.first(joint).squeeze(-1), self.second(joint).squeeze(-1)


@torch.no_grad()
def _polyak(target, source):
    for p, q in zip(target.parameters(), source.parameters(), strict=True):
        p.lerp_(q, TAU)


def _off_policy(actor, env, rng, soft):
    """SAC with learned temperature, or TD3 with smoothed target and delayed actor."""
    fleet = env.fleet
    critic = _Twin(fleet)
    target_q = deepcopy(critic).requires_grad_(False)
    opt_actor = torch.optim.Adam(actor.parameters(), lr=LR)
    opt_q = torch.optim.Adam(critic.parameters(), lr=LR)
    if soft:
        log_alpha = torch.tensor(math.log(.1), requires_grad=True)
        opt_alpha = torch.optim.Adam([log_alpha], lr=LR)
        target_entropy = -2. * fleet
    else:
        target_actor = deepcopy(actor).requires_grad_(False)
    size = min(env.steps, 50_000)
    warmup = min(600, env.steps // 10)
    replay = [torch.empty((size,) + shape) for shape in
              [(fleet, OBS), (fleet, 2), (), (fleet, OBS), ()]]
    updates = 0
    while env.t < env.steps:
        x = torch.from_numpy(env.obs)
        index = env.t % size
        with torch.no_grad():
            if env.t < warmup:
                a = torch.empty((fleet, 2)).uniform_(-1., 1.)
            elif soft:
                a = actor.sac_sample(x[None])[0][0]
            else:
                a = (actor.mean(x).tanh() + .1 * torch.randn(fleet, 2)).clamp(-1., 1.)
            r, done, nx = env.advance(a.numpy())
            for buf, datum in zip(replay, (x, a, r, torch.from_numpy(nx), float(done)), strict=True):
                buf[index] = datum
        if env.t <= warmup:
            continue
        length = min(env.t, size)
        rows = torch.from_numpy(rng.integers(0, length, size=min(128, length)))
        s, a, r, next_s, terminal = [buf.index_select(0, rows) for buf in replay]
        with torch.no_grad():
            if soft:
                next_a, next_lp = actor.sac_sample(next_s)
                alpha = log_alpha.exp()
                backup = torch.minimum(*target_q(next_s, next_a)) - alpha * next_lp
            else:
                noise = (.2 * torch.randn_like(a)).clamp(-.5, .5)
                next_a = (target_actor.mean(next_s).tanh() + noise).clamp(-1., 1.)
                backup = torch.minimum(*target_q(next_s, next_a))
            target = r + GAMMA * (1 - terminal) * backup
        q1, q2 = critic(s, a)
        _update(opt_q, F.mse_loss(q1, target) + F.mse_loss(q2, target))
        updates += 1
        if not soft and updates % 2:
            continue
        critic.requires_grad_(False)
        if soft:
            action, lp = actor.sac_sample(s)
            loss = (alpha * lp - torch.minimum(*critic(s, action))).mean()
            _update(opt_alpha, -(log_alpha * (lp.detach() + target_entropy)).mean())
        else:
            loss = -critic(s, actor.mean(s).tanh())[0].mean()
        _update(opt_actor, loss)
        critic.requires_grad_(True)
        _polyak(target_q, critic)
        if not soft:
            _polyak(target_actor, actor)


def train(name, seed, steps, factory, device="cpu"):
    """Run exactly steps simulator decisions. Return just the final actor weights."""
    if torch.device(device).type != "cpu":
        raise ValueError("The revision RL controls use CPU workers")
    if name not in NAMES or isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 2:
        raise ValueError("Expected ppo, mappo, td3 or sac and at least 2 decisions")
    threads = torch.get_num_threads()
    try:
        if threads != 1:
            torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            env = _Stream(factory, int(steps))
            actor = _Actor(name)
            if name in ("ppo", "mappo"):
                _on_policy(actor, env, name == "mappo")
            else:
                _off_policy(actor, env, np.random.default_rng(seed), name == "sac")
            result = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in result.values()):
                raise FloatingPointError("Invalid actor weights at training exit")
            return result
    finally:
        if threads != 1:
            torch.set_num_threads(threads)
