import math
import torch


def make_five_petals(n_per_cluster=200, radius=2.0, radial_std=0.22,
                     angular_std=0.055, twist=1.15, seed=0, device='cpu'):
    """Five curved radial clusters ('petals') in R^2.

    Labels are used only for evaluation; training receives Y alone.
    """
    g = torch.Generator(device='cpu').manual_seed(seed)
    ys, labels = [], []
    for k in range(5):
        r = radius + radial_std * torch.randn(n_per_cluster, generator=g)
        eps = angular_std * torch.randn(n_per_cluster, generator=g)
        theta0 = 2 * math.pi * k / 5
        theta = theta0 + twist * (r - radius) + eps
        y = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
        ys.append(y)
        labels.append(torch.full((n_per_cluster,), k, dtype=torch.long))
    y = torch.cat(ys, 0)
    label = torch.cat(labels, 0)
    perm = torch.randperm(len(y), generator=g)
    return y[perm].to(device), label[perm].to(device)
