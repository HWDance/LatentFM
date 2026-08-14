import torch


@torch.no_grad()
def integrate_velocity(model, y0, x0, x1, n_steps=32):
    """RK4 integration of dy/dt = v(y,t|x0,x1), t in [0,1]."""
    y = y0.clone()
    dt = 1.0 / n_steps
    batch = len(y)
    for s in range(n_steps):
        t0 = torch.full((batch,), s * dt, device=y.device, dtype=y.dtype)
        tm = t0 + 0.5 * dt
        t1 = t0 + dt
        k1 = model(y, t0, x0, x1)
        k2 = model(y + 0.5 * dt * k1, tm, x0, x1)
        k3 = model(y + 0.5 * dt * k2, tm, x0, x1)
        k4 = model(y + dt * k3, t1, x0, x1)
        y = y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return y
