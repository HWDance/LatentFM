import torch
from torch import nn


class LearnableLatents(nn.Module):
    """One learnable scalar coordinate per training observation.

    Raw parameters are mapped to (0, 4) only to fix location/scale of the
    one-dimensional coordinate. This is a coordinate gauge, not a prior on x.
    """

    def __init__(self, n, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        init_x = 0.1 + 3.8 * torch.rand(n, generator=g)
        raw = torch.logit(init_x / 4.0)
        self.raw = nn.Parameter(raw)

    def forward(self, idx=None):
        x = 4.0 * torch.sigmoid(self.raw)
        return x if idx is None else x[idx]


class LinearAdditiveFM(nn.Module):
    """Translation cocycle with a(x)=A x, A in R^2."""

    def __init__(self):
        super().__init__()
        self.A = nn.Parameter(torch.randn(2) * 0.1)

    def forward(self, y_t, t, x0, x1):
        return (x1 - x0).unsqueeze(-1) * self.A


class AdditiveMLPFM(nn.Module):
    """Translation cocycle with nonlinear a:R->R^2.

    v(y_t,t|x,x') = a(x') - a(x).
    """

    def __init__(self, hidden=64, depth=3):
        super().__init__()
        layers = [nn.Linear(1, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 2)]
        self.a = nn.Sequential(*layers)

    def embed(self, x):
        return self.a(x.unsqueeze(-1))

    def forward(self, y_t, t, x0, x1):
        return self.embed(x1) - self.embed(x0)


class BlackBoxFM(nn.Module):
    """Unconstrained pair-conditioned MLP velocity field.

    Inputs are (y_t, t, x, x'). This is the high-capacity baseline where the
    network can use x and x' in an unrestricted manner.
    """

    def __init__(self, hidden=128, depth=4):
        super().__init__()
        layers = [nn.Linear(5, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, y_t, t, x0, x1):
        inp = torch.cat([y_t, t[:, None], x0[:, None], x1[:, None]], dim=1)
        return self.net(inp)


class NoLatentFM(nn.Module):
    """Black-box FM baseline that receives (y_t,t) but no latent coordinates."""

    def __init__(self, hidden=128, depth=4):
        super().__init__()
        layers = [nn.Linear(3, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, y_t, t, x0, x1):
        return self.net(torch.cat([y_t, t[:, None]], dim=1))


class _FiLMBlock(nn.Module):
    def __init__(self, hidden, cond_dim):
        super().__init__()
        self.linear = nn.Linear(hidden, hidden)
        self.film = nn.Linear(cond_dim, 2 * hidden)
        # Start close to an unconditional backbone while preserving a small
        # gradient path from the loss to the condition and then to x.
        nn.init.normal_(self.film.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film.bias)
        self.act = nn.SiLU()

    def forward(self, h, eta):
        z = self.linear(h)
        gamma, beta = self.film(eta).chunk(2, dim=-1)
        return self.act(z * (1.0 + gamma) + beta)


class BottleneckFiLMFM(nn.Module):
    """Expressive Y-space FM with a low-dimensional transport bottleneck.

    A scalar observation-specific latent x is first mapped to a learned state
    code a(x) in R^r.  The pair enters the large Y-space network only through

        eta(x,x') = a(x') - a(x) in R^r.

    eta FiLM-modulates every hidden block of an otherwise expressive MLP in
    (y_t,t). Thus the observation-space transformation can be nonlinear while
    the family of pairwise transformations must be compressed through r
    numbers. This conditioning construction is additive in code space; it does
    not by itself make the endpoint flow an exact cocycle.
    """

    def __init__(self, bottleneck_dim=4, hidden=128, depth=4, code_hidden=64):
        super().__init__()
        self.bottleneck_dim = int(bottleneck_dim)
        self.code = nn.Sequential(
            nn.Linear(1, code_hidden),
            nn.SiLU(),
            nn.Linear(code_hidden, code_hidden),
            nn.SiLU(),
            nn.Linear(code_hidden, self.bottleneck_dim),
        )
        self.input = nn.Linear(3, hidden)
        self.blocks = nn.ModuleList([
            _FiLMBlock(hidden, self.bottleneck_dim) for _ in range(depth)
        ])
        self.output = nn.Linear(hidden, 2)
        self.act = nn.SiLU()

    def state_code(self, x):
        # Recenter/rescale only for numerical conditioning; x itself remains in
        # the same (0,4) gauge used by every other method.
        return self.code(((x - 2.0) / 2.0).unsqueeze(-1))

    def pair_code(self, x0, x1):
        return self.state_code(x1) - self.state_code(x0)

    def forward(self, y_t, t, x0, x1):
        eta = self.pair_code(x0, x1)
        h = self.act(self.input(torch.cat([y_t, t[:, None]], dim=1)))
        for block in self.blocks:
            h = block(h, eta)
        return self.output(h)


MODELS = {
    'linear': LinearAdditiveFM,
    'additive_mlp': AdditiveMLPFM,
    'black_box': BlackBoxFM,
    'no_latent': NoLatentFM,
    'film': BottleneckFiLMFM,
}
