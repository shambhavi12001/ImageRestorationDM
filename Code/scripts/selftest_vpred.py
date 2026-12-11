"""Correctness checks for the v-prediction option and its backward compatibility.

Run from the repo root:  python scripts/selftest_vpred.py

Uses stand-in networks that return the exact right answer ("oracles"), so that
each check isolates one piece of arithmetic: the v definition, the training
target, the sampler update for each parameterisation, and checkpoint
compatibility. Needs torch; runs on CPU in a few seconds.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.diffusion import GaussianDiffusion, uses_v
from src.models.unet import UNet
from src.sampling.ddim import SamplerConfig, ddim_sample, ddim_timesteps

results: list[tuple[bool, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    results.append((bool(cond), name, detail))


class Oracle(nn.Module):
    """Returns the exact network output for a known clean image x0."""

    def __init__(self, diffusion, x0, v: bool):
        super().__init__()
        self.register_buffer("v_param", torch.tensor(1.0 if v else 0.0))
        self.d, self.x0, self.v = diffusion, x0, v

    def forward(self, x, t, cond):
        a = self.d._gather(self.d.sqrt_alphas_cumprod, t, x.ndim)
        b = self.d._gather(self.d.sqrt_one_minus_alphas_cumprod, t, x.ndim)
        eps = (x - a * self.x0) / b
        return a * eps - b * self.x0 if self.v else eps


def old_ddim(model, diffusion, x_t, cond, timesteps):
    """The sampler as it was before v-prediction existed (eps only, eta 0)."""
    ab = diffusion.alphas_cumprod
    x = x_t
    for i, t in enumerate(timesteps):
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else -1
        ab_t = ab[t]
        ab_prev = ab[t_prev] if t_prev >= 0 else torch.ones_like(ab_t)
        tb = torch.full((x.shape[0],), t, dtype=torch.long)
        eps = model(x, tb, cond)
        x0 = ((x - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1.0, 1.0)
        if t_prev < 0:
            return x0
        eps_eff = (x - ab_t.sqrt() * x0) / (1.0 - ab_t).sqrt()
        x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps_eff
    return x


def main() -> int:
    torch.manual_seed(0)
    T = 1000
    d = GaussianDiffusion(T=T)
    x0 = (torch.rand(2, 3, 16, 16) * 1.6 - 0.8)
    noise = torch.randn_like(x0)
    t = torch.tensor([980, 300])
    x_t = d.q_sample(x0, t, noise)
    a = d._gather(d.sqrt_alphas_cumprod, t, 4)
    b = d._gather(d.sqrt_one_minus_alphas_cumprod, t, 4)
    v = a * noise - b * x0

    # 1. the v identities
    check("v: x0 = sqrt(ab) x_t - sqrt(1-ab) v", torch.allclose(a * x_t - b * v, x0, atol=1e-5),
          f"max err {(a * x_t - b * v - x0).abs().max():.1e}")
    check("v: eps = sqrt(1-ab) x_t + sqrt(ab) v", torch.allclose(b * x_t + a * v, noise, atol=1e-5),
          f"max err {(b * x_t + a * v - noise).abs().max():.1e}")

    # 2. training loss is zero for the right answer, in both modes
    for is_v in (False, True):
        m = Oracle(d, x0, is_v)
        loss = d.loss(m, x0, x0, t=t, noise=noise)
        check(f"loss is 0 for the exact {'v' if is_v else 'epsilon'} output", float(loss) < 1e-5,
              f"{float(loss):.1e}")
    wrong = Oracle(d, x0, False)          # an eps oracle but the flag says v
    wrong.v_param.fill_(1.0)
    check("loss is not 0 when the output means the other thing",
          float(d.loss(wrong, x0, x0, t=t, noise=noise)) > 1e-3)

    # 3. the x0 helper agrees with the definitions
    for is_v in (False, True):
        m = Oracle(d, x0, is_v)
        out = m(x_t, t, x0)
        est = d.x0_from_output(m, out, x_t, t)
        check(f"x0_from_output recovers x0 ({'v' if is_v else 'eps'})",
              torch.allclose(est, x0, atol=2e-3), f"max err {(est - x0).abs().max():.1e}")

    # 4. sampler: the oracle chain returns the clean image exactly
    cond = x0.clone()
    for is_v, t0 in ((True, 999), (False, 600)):
        m = Oracle(d, x0, is_v)
        ts = ddim_timesteps(t0, 20)
        a0 = d.alphas_cumprod[ts[0]]
        x_start = a0.sqrt() * cond + (1.0 - a0).sqrt() * torch.randn_like(x0)
        out, nfe = ddim_sample(m, d, x_start, cond, ts, cfg=SamplerConfig(clip_x0=True))
        check(f"sampler returns x0 from the oracle ({'v' if is_v else 'eps'}, t0={t0})",
              torch.allclose(out, x0, atol=2e-3), f"max err {(out - x0).abs().max():.1e}, nfe {nfe}")

    # 5. the epsilon path is unchanged by the new code
    net = UNet(image_size=32, base=16).eval()
    for p in net.parameters():
        p.data.normal_(0, 0.05)
    xs = torch.randn(2, 3, 32, 32)
    cs = torch.randn(2, 3, 32, 32)
    ts = ddim_timesteps(999, 20)
    new, _ = ddim_sample(net, d, xs, cs, ts, cfg=SamplerConfig(clip_x0=True))
    ref = old_ddim(net, d, xs, cs, ts)
    check("epsilon sampling is bit-identical to the old sampler", torch.equal(new, ref),
          f"max diff {(new - ref).abs().max():.1e}")

    # 6. checkpoints
    sd = {k: v_ for k, v_ in net.state_dict().items() if k != "v_param"}
    fresh = UNet(image_size=32, base=16)
    try:
        fresh.load_state_dict(sd)          # strict: an old checkpoint has no v_param
        ok = not uses_v(fresh)
    except Exception as e:                 # noqa: BLE001
        ok = False
        print("   load error:", e)
    check("an old (pre-v) checkpoint loads strictly and means epsilon", ok)

    vnet = UNet(image_size=32, base=16)
    vnet.v_param.fill_(1.0)
    again = UNet(image_size=32, base=16)
    again.load_state_dict(vnet.state_dict())
    check("v flag is saved and restored with the weights", uses_v(again))
    check("a deep copy (the EMA) keeps the flag", uses_v(copy.deepcopy(vnet)))
    check("a fresh network defaults to epsilon", not uses_v(UNet(image_size=32, base=16)))

    # 7. v network trains: loss goes down on a fixed batch
    torch.manual_seed(1)
    small = UNet(image_size=32, base=16)
    small.v_param.fill_(1.0)
    opt = torch.optim.Adam(small.parameters(), lr=1e-3)
    xb = torch.rand(4, 3, 32, 32) * 2 - 1
    tb = torch.tensor([50, 400, 800, 980])
    nb = torch.randn_like(xb)
    l0 = float(d.loss(small, xb, xb, t=tb, noise=nb).detach())
    for _ in range(40):
        opt.zero_grad()
        d.loss(small, xb, xb, t=tb, noise=nb).backward()
        opt.step()
    l1 = float(d.loss(small, xb, xb, t=tb, noise=nb).detach())
    check("v-prediction loss decreases under training", l1 < 0.6 * l0, f"{l0:.3f} -> {l1:.3f}")

    width = max(len(r[1]) for r in results)
    for ok, name, detail in results:
        print(f"  [{'ok  ' if ok else 'FAIL'}] {name:<{width}}  {detail}")
    n_ok = sum(r[0] for r in results)
    print(f"\n  {n_ok}/{len(results)} checks passed")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
