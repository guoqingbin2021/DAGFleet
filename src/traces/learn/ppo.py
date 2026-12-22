import csv, numpy as np
from scipy.special import expit

N = 64
SEEDS = tuple(range(731, 736))
DRAWS = tuple(range(42, 47))
WIDTHS = (16, 64, 256, 1024)
SLOTS = 60
DIM = 14
BATCH = 8
UPDATES = 320
PERIOD = 32
assert N == 64


def snapshot(net):
    return tuple(p.detach().cpu().numpy().T.copy() for p in net.parameters())


def logits(o, weights):
    a, b, c, d, e, f = weights
    x = o @ a + b
    y = (x * expit(x)) @ c + d
    return ((y * expit(y)) @ e + f).ravel().astype(np.float64)


def write(folder, file, rows):
    path = folder / file
    part = path.with_suffix(".tmp")
    with part.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def tensor_update(model, results):
    import torch
    from system_model.rl import _update

    parts = [(i, p) for i, (_, _, p) in enumerate(results) if p is not None]
    if not parts:
        raise ValueError("No active decisions in entire rollout batch")
    idx = np.concatenate([i * SLOTS + np.array(p[0]) for i, p in parts])
    obs, act, old = [
        torch.from_numpy(np.concatenate([p[k] for _, p in parts])).to(model.device)
        for k in (1, 2, 3)
    ]
    value_obs = obs[:, :, -DIM:].mean(1)
    # Terminal values and values in slots without an action remain zero.
    # The recurrence still visits every slot, including gaps with no proposal.
    v = np.zeros((len(results), SLOTS + 1))
    with torch.no_grad():
        v[:, :-1].flat[idx] = model.critic(value_obs).ravel().cpu().numpy()
    delta = np.stack([r for _, r, _ in results]) + 0.95 * v[:, 1:] - v[:, :-1]
    for t in range(SLOTS - 2, -1, -1):
        delta[:, t] += 0.95 * 0.95 * delta[:, t + 1]
    gae = delta.ravel()[idx]
    returns = torch.as_tensor(
        gae + v[:, :-1].ravel()[idx], device=model.device, dtype=torch.float32
    )
    a = torch.as_tensor(gae, device=model.device, dtype=torch.float32)
    a = (a - a.mean()) / (a.std(unbiased=False) + 1.0e-8)
    act = act.long()
    old = old.float()
    losses = []
    for _ in range(4):
        perm = torch.randperm(len(obs), generator=model.shuffle).to(model.device)
        for j in perm.split(64):
            lp = model.actor(obs[j]).squeeze(-1).log_softmax(1)
            ratio = (lp.gather(1, act[j, None]).ravel() - old[j]).exp()
            value = model.critic(value_obs[j]).ravel()
            pg = -torch.minimum(ratio * a[j], ratio.clamp(0.8, 1.2) * a[j]).mean()
            vf = (value - returns[j]).square().mean()
            entropy = -(lp.exp() * lp).sum(1).mean()
            _update(model.opt, pg + 0.5 * vf - 0.005 * entropy)
            losses.append(torch.stack((pg, vf, entropy)).detach())
    pg, vf, entropy = torch.stack(losses).mean(0).cpu().tolist()
    return dict(actor_loss=pg, value_mse=vf, entropy=entropy, decisions=len(obs))
