from dataclasses import dataclass
import copy
import torch
import torch.nn.functional as F
from .models import LearnableLatents, MODELS


@dataclass
class TrainConfig:
    steps: int = 4000
    batch_size: int = 512
    lr_model: float = 2e-3
    lr_latent: float = 2e-2
    weight_decay: float = 1e-6
    seed: int = 0
    log_every: int = 250


def _sample_pairs(n, batch_size, generator, device):
    i = torch.randint(n, (batch_size,), generator=generator, device=device)
    j = torch.randint(n, (batch_size,), generator=generator, device=device)
    # avoid identical endpoints
    j = torch.where(j == i, (j + 1) % n, j)
    return i, j


def train_model(y, kind, config=TrainConfig(), model_kwargs=None):
    device = y.device
    n = len(y)
    torch.manual_seed(config.seed)
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)
    model = MODELS[kind](**model_kwargs).to(device)
    latents = LearnableLatents(n, seed=config.seed + 17).to(device)
    opt = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': config.lr_model},
        {'params': latents.parameters(), 'lr': config.lr_latent},
    ], weight_decay=config.weight_decay)
    gen = torch.Generator(device=device).manual_seed(config.seed + 123)
    history = []
    best = None
    best_loss = float('inf')
    for step in range(1, config.steps + 1):
        i, j = _sample_pairs(n, config.batch_size, gen, device)
        t = torch.rand(config.batch_size, generator=gen, device=device)
        y0, y1 = y[i], y[j]
        y_t = (1 - t[:, None]) * y0 + t[:, None] * y1
        target = y1 - y0
        x0, x1 = latents(i), latents(j)
        pred = model(y_t, t, x0, x1)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(latents.parameters()), 10.0)
        opt.step()
        if step % config.log_every == 0 or step == 1:
            val = float(loss.detach())
            history.append((step, val))
            if val < best_loss:
                best_loss = val
                best = (copy.deepcopy(model.state_dict()), copy.deepcopy(latents.state_dict()))
    if best is not None:
        model.load_state_dict(best[0])
        latents.load_state_dict(best[1])
    return model, latents, history


@torch.no_grad()
def fm_mse(y, model, latents, n_pairs=10000, seed=999, permute_latents=False):
    device = y.device
    gen = torch.Generator(device=device).manual_seed(seed)
    n = len(y)
    i, j = _sample_pairs(n, n_pairs, gen, device)
    t = torch.rand(n_pairs, generator=gen, device=device)
    y0, y1 = y[i], y[j]
    y_t = (1 - t[:, None]) * y0 + t[:, None] * y1
    x = latents()
    x0, x1 = x[i], x[j]
    if permute_latents:
        p = torch.randperm(n, generator=gen, device=device)
        x0, x1 = x[p[i]], x[p[j]]
    pred = model(y_t, t, x0, x1)
    return float(F.mse_loss(pred, y1-y0))
