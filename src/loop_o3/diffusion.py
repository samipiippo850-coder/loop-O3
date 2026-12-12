"""The four denoiser architectures and the archived v-prediction DDIM sampler."""
import copy
import math
import torch
from torch import nn
import torch.nn.functional as F


class Denoiser(nn.Module):
    def __init__(self, kind="baseline", horizon=6, condition_width=56, width=128):
        super().__init__()
        if kind not in {"baseline", "single_residual", "shared_loop2", "independent2"}:
            raise ValueError(kind)
        self.kind = kind
        dim = horizon + horizon*condition_width + 16
        if kind == "baseline":
            self.net = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, horizon))
        else:
            self.input = nn.Linear(dim, width)
            self.block = nn.Linear(width, width)
            self.output = nn.Linear(width, horizon)
            if kind == "independent2":
                self.block2 = copy.deepcopy(self.block)

    def forward(self, x, t, condition):
        freq = torch.exp(torch.linspace(0, math.log(1000), 8, device=x.device))
        phase = t[:, None]*freq[None]
        joined = torch.cat([x, condition.flatten(1), phase.sin(), phase.cos()], 1)
        if self.kind == "baseline":
            return self.net(joined)
        h = F.silu(self.input(joined))
        h = h + .5*F.silu(self.block(h))
        if self.kind != "single_residual":
            block = self.block2 if self.kind == "independent2" else self.block
            h = h + .5*F.silu(block(h))
        return self.output(h)


def cosine_alpha_bar(device):
    u = torch.linspace(0, 1, 101, device=device)
    a = torch.cos((u+.008)/1.008*math.pi/2).square()
    return (a/a[0]).clamp_min(1e-5)


@torch.inference_mode()
def sample_residuals(model, condition, members=128, steps=20, alpha_bar=None):
    """Condition must already use training-only centering/scaling.

    Returns normalized residuals, not physical concentrations or calibrated samples.
    """
    if steps < 1 or 100 % steps or members < 1:
        raise ValueError("steps must divide 100; members must be positive")
    if model.training:
        raise ValueError("Call model.eval() before sampling")
    n, horizon, width = condition.shape
    c = condition[:, None].expand(-1, members, -1, -1).reshape(n*members, horizon, width)
    x = torch.randn(n*members, horizon, device=condition.device)
    a = cosine_alpha_bar(condition.device) if alpha_bar is None else alpha_bar
    stride = 100//steps
    for t in range(100, 0, -stride):
        previous = max(t-stride, 0)
        v = model(x, torch.full((len(x),), t/100, device=x.device), c)
        x0 = a[t].sqrt()*x-(1-a[t]).sqrt()*v
        eps = (1-a[t]).sqrt()*x+a[t].sqrt()*v
        x = a[previous].sqrt()*x0+(1-a[previous]).sqrt()*eps
    return x.reshape(n, members, horizon)
