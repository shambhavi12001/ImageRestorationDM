"""Run ResShift's own inference_resshift.py on a Mac GPU ("mps") or on the CPU, and
optionally enter its chain part-way (the strength knob, START_HERE stage 7).

ResShift's code calls .cuda() everywhere and assumes an NVIDIA card. This wrapper does
NOT edit any ResShift file. For RS_DEVICE=mps or cpu it changes, in this one process only:

  * tensor.cuda() / module.cuda()        -> .to(<device>)
  * torch.load(map_location="cuda:0")    -> map_location="cpu" (then moved by the above)
  * ResShift's multi-GPU setup           -> one device, rank 0
  * torch.cuda.amp.autocast              -> full fp32 by default (RS_AMP=1: fp16 autocast on mps)
  * models.gaussian_diffusion._extract_into_tensor: casts its float64 schedule to float32
    BEFORE moving it to the device (Apple GPUs have no float64). The original casts to
    float32 right AFTER indexing, so the numbers are identical.
  * the autoencoder's attention is computed in slices of query rows (see below).
With RS_DEVICE=cuda none of these are applied: ResShift runs as upstream.

Strength (any device): RS_STEPS=k with 1 <= k <= 4 runs only the last k of ResShift's 4
steps. The chain is entered at step index k-1 from x_{k-1} = z_y + kappa*sqrt(eta_{k-1})*eps,
i.e. ResShift's own forward process q(x_t | x_0, y) with x_0 := z_y (the latent of the
bicubic upsample), the same idea as our strength knob with bicubic as the starting
point. k = 4 is exactly ResShift's prior_sample + full chain (same noise draws, same order),
so s = 1.0 reproduces the normal output bit for bit. NFE = k, strength s = k / 4.
Unset RS_STEPS: the normal full chain.

Back-projection (any device): RS_BP=1 applies our DDNM-style range-null-space correction
(src/data/torch_degradation.py, the same operator as the A/Av runs) inside ResShift's chain.
ResShift works in a latent space, so at every step the clean-image estimate z0_hat is decoded,
projected  x0 <- x0 - H^+(H x0 - y)  in pixel space, encoded again, and the step is redone with
that estimate (same noise draw). After the last step the decoded output gets one more pixel
projection, because the VQ autoencoder is lossy and the re-encode alone would not make the
output exactly consistent. RS_BP unset: ResShift as upstream.

Other switches: RS_SLICE_ATTN=1 (also on cuda) computes the autoencoder attention in slices of
query rows (same maths, much less memory for 1024 px images); RS_TIME_FILE=<path> appends the
GPU-synchronised seconds of every sample_func call (sampling only, no model loading), one number
per line.

Then it runs inference_resshift.py unchanged, with the same command line.

    cd <ResShift clone>
    RS_DEVICE=mps [RS_STEPS=2] python /path/to/resshift_on_device.py -i LR -o OUT --task bicsr ...
"""

from __future__ import annotations

import contextlib
import os
import runpy
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # unsupported op -> CPU, not a crash

import torch  # noqa: E402

DEVICE_NAME = os.environ.get("RS_DEVICE", "mps")
if DEVICE_NAME not in ("mps", "cpu", "cuda"):
    sys.exit(f"FATAL: RS_DEVICE must be mps, cpu or cuda, not {DEVICE_NAME!r}")
if DEVICE_NAME == "mps" and not torch.backends.mps.is_available():
    sys.exit("FATAL: RS_DEVICE=mps but this Mac/torch has no Apple GPU (torch.backends.mps "
             f"is_available() is False; torch {torch.__version__}).")
DEV = torch.device(DEVICE_NAME)
USE_AMP = os.environ.get("RS_AMP", "0") == "1" and DEVICE_NAME == "mps"
RS_STEPS = int(os.environ.get("RS_STEPS", "0") or 0)
RS_BP = os.environ.get("RS_BP", "0") == "1"
RS_SLICE = os.environ.get("RS_SLICE_ATTN", "0") == "1"
RS_TIME_FILE = os.environ.get("RS_TIME_FILE", "")

rs_dir = os.getcwd()
if not os.path.isfile(os.path.join(rs_dir, "inference_resshift.py")):
    sys.exit(f"FATAL: run this from the ResShift folder (no inference_resshift.py in {rs_dir})")
sys.path.insert(0, rs_dir)

import models.gaussian_diffusion as gd  # noqa: E402

# ------------------------------------------------------------------ device patches
if DEVICE_NAME != "cuda":

    def _tensor_cuda(self, device=None, non_blocking=False, **kwargs):
        return self.to(DEV, non_blocking=non_blocking)

    def _module_cuda(self, device=None):
        return self.to(DEV)

    torch.Tensor.cuda = _tensor_cuda
    torch.nn.Module.cuda = _module_cuda

    _orig_load = torch.load

    def _load(*args, **kwargs):
        ml = kwargs.get("map_location")
        if isinstance(ml, (str, torch.device)) and str(ml).startswith("cuda"):
            kwargs["map_location"] = "cpu"
        kwargs.setdefault("weights_only", False)   # ResShift's own released files, as upstream loads them
        return _orig_load(*args, **kwargs)

    torch.load = _load

    def _autocast(*args, **kwargs):
        if USE_AMP:
            return torch.autocast(device_type="mps", dtype=torch.float16)
        return contextlib.nullcontext()

    torch.cuda.amp.autocast = _autocast

    def _extract_into_tensor(arr, timesteps, broadcast_shape):
        res = torch.from_numpy(arr).float().to(device=timesteps.device)[timesteps]
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    gd._extract_into_tensor = _extract_into_tensor

    import sampler  # noqa: E402

    def _setup_dist(self, gpu_id=None):
        self.num_gpus = 1
        self.rank = 0

    sampler.BaseSampler.setup_dist = _setup_dist

# ------------------------------------------------------------------ attention in slices
if DEVICE_NAME != "cuda" or RS_SLICE:
    # The autoencoder's attention (AttnBlock) builds one (h*w) x (h*w) matrix. For an Urban100
    # image (latent 256x192) that is 2.4e9 entries, over the Mac GPU's 2^31 limit per tensor
    # ("MPSGraph does not support tensor dims larger than INT_MAX"). Softmax is taken per query
    # row, so computing the rows in slices gives the same result; small inputs fit in one slice
    # and run exactly as before. (On CUDA, ResShift uses xformers' exact attention here instead.)
    import ldm.modules.diffusionmodules.model as ldm_model  # noqa: E402

    ATTN_MAX_ELEMS = int(os.environ.get("RS_ATTN_MAX_ELEMS", str(2 ** 27)))

    def _attn_forward_sliced(self, x):
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        b, c, h, w = q.shape
        n = h * w
        q = q.reshape(b, c, n).permute(0, 2, 1)   # b, n, c
        k = k.reshape(b, c, n)                    # b, c, n
        v = v.reshape(b, c, n)                    # b, c, n
        step = max(1, ATTN_MAX_ELEMS // n)        # query rows per slice
        out = torch.empty_like(v)
        for s in range(0, n, step):
            w_ = torch.bmm(q[:, s:s + step], k) * (int(c) ** (-0.5))   # b, rows, n
            w_ = torch.nn.functional.softmax(w_, dim=2)
            out[:, :, s:s + step] = torch.bmm(v, w_.permute(0, 2, 1))  # b, c, rows
        return x + self.proj_out(out.reshape(b, c, h, w))

    ldm_model.AttnBlock.forward = _attn_forward_sliced


# ------------------------------------------------------------------ sampler patches
# Needed for: strength (RS_STEPS), back-projection (RS_BP), timing (RS_TIME_FILE).
_ORI = {"hw": None}     # LR size of the image being sampled, before ResShift pads it


def _get_op(h, w, device):
    """Our exact bicubic operator (the one the A/Av back-projection uses)."""
    repo = os.environ.get("FSR_REPO", "")
    if repo and repo not in sys.path:
        sys.path.append(repo)                     # appended: never shadows ResShift's own modules
    from src.data.torch_degradation import get_operator
    return get_operator(h, w, 4, device, torch.float32)


def _project_pixels(px, y):
    """px: decoded image (B,3,Hp*4,Wp*4) in [-1,1]; y: LR (B,3,Hp,Wp). Projects the unpadded part."""
    h, w = _ORI["hw"]
    px = px.float().clamp(-1, 1)
    core = px[:, :, :h * 4, :w * 4]
    op = _get_op(h * 4, w * 4, px.device)
    core = op.back_project(core, y[:, :, :h, :w].float()).clamp(-1, 1)
    out = px.clone()
    out[:, :, :h * 4, :w * 4] = core
    return out


def _bp_step(self, out, z_sample, t, y, first_stage_model):
    """Redo the step with a back-projected clean-image estimate (same noise draw)."""
    x0_lat = out["pred_xstart"]
    px = self.decode_first_stage(x0_lat, first_stage_model=first_stage_model)
    px = _project_pixels(px, y)
    z0 = self.encode_first_stage(px.to(z_sample.dtype), first_stage_model, up_sample=False)
    mean, _, _ = self.q_posterior_mean_variance(x_start=z0, x_t=z_sample, t=t)
    noise_term = out["sample"] - out["mean"]      # the noise this step already drew
    return {"sample": mean + noise_term, "pred_xstart": z0, "mean": mean}


if RS_STEPS or RS_BP:

    def _progressive(self, y, model, first_stage_model=None, noise=None, noise_repeat=False,
                     clip_denoised=True, denoised_fn=None, model_kwargs=None, device=None,
                     progress=False):
        K = RS_STEPS or self.num_timesteps
        if not 1 <= K <= self.num_timesteps:
            sys.exit(f"FATAL: RS_STEPS={K} but this model has {self.num_timesteps} steps")
        if device is None:
            device = next(model.parameters()).device
        z_y = self.encode_first_stage(y, first_stage_model, up_sample=True)
        if noise is None:
            noise = torch.randn_like(z_y)
        if noise_repeat:
            noise = noise[0, ].repeat(z_y.shape[0], 1, 1, 1)
        # x_{K-1} ~ q(x_t | x_0 = z_y, y = z_y) = z_y + kappa*sqrt(eta_t)*eps.
        # For K = num_timesteps this is exactly ResShift's prior_sample(z_y, noise).
        t0 = torch.tensor([K - 1] * z_y.shape[0], device=z_y.device).long()
        z_sample = z_y + gd._extract_into_tensor(self.kappa * self.sqrt_etas, t0, z_y.shape) * noise
        for i in list(range(K))[::-1]:
            t = torch.tensor([i] * y.shape[0], device=device)
            with torch.no_grad():
                out = self.p_sample(model, z_sample, z_y, t, clip_denoised=clip_denoised,
                                    denoised_fn=denoised_fn, model_kwargs=model_kwargs,
                                    noise_repeat=noise_repeat)
                if RS_BP:
                    out = _bp_step(self, out, z_sample, t, y, first_stage_model)
                yield out
                z_sample = out["sample"]

    gd.GaussianDiffusion.p_sample_loop_progressive = _progressive

if RS_BP:
    _orig_loop = gd.GaussianDiffusion.p_sample_loop

    def _loop_with_final_projection(self, y, model, *args, **kwargs):
        out = _orig_loop(self, y, model, *args, **kwargs)
        with torch.no_grad():
            return _project_pixels(out, y).to(out.dtype)

    gd.GaussianDiffusion.p_sample_loop = _loop_with_final_projection

if RS_BP or RS_TIME_FILE:
    import time as _time
    import sampler as _sampler  # noqa: E402
    _orig_sample_func = _sampler.ResShiftSampler.sample_func

    def _sample_func(self, y0, *args, **kwargs):
        _ORI["hw"] = tuple(y0.shape[2:])
        if not RS_TIME_FILE:
            return _orig_sample_func(self, y0, *args, **kwargs)
        if torch.cuda.is_available() and DEVICE_NAME == "cuda":
            torch.cuda.synchronize()
        t0 = _time.perf_counter()
        res = _orig_sample_func(self, y0, *args, **kwargs)
        if torch.cuda.is_available() and DEVICE_NAME == "cuda":
            torch.cuda.synchronize()
        with open(RS_TIME_FILE, "a") as fh:
            fh.write(f"{_time.perf_counter() - t0:.6f}\n")
        return res

    _sampler.ResShiftSampler.sample_func = _sample_func

print(f"[resshift_on_device] device={DEV} "
      f"precision={'fp16-autocast' if (USE_AMP or DEVICE_NAME == 'cuda') else 'fp32'} "
      f"steps={RS_STEPS or 'all (full chain)'} bp={int(RS_BP)} slice_attn={int(RS_SLICE)} "
      f"torch={torch.__version__}", flush=True)
sys.argv = ["inference_resshift.py"] + sys.argv[1:]
runpy.run_path(os.path.join(rs_dir, "inference_resshift.py"), run_name="__main__")
