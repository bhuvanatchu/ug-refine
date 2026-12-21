#!/usr/bin/env python
"""
UG-Refine: Uncertainty-Gated Test-Time Refinement for Feed-Forward Gaussian Splatting.

Stages (run in order):
  prepare      -> scan datasets, pick context/target views, write scenes.json
  cache        -> run AnySplat once per (scene, n_views), align target poses,
                  compute per-Gaussian uncertainty features, save to cache/
  train_heads  -> leave-one-dataset-out training of the uncertainty head (+ temperature)
  refine       -> run FF / FULL / RAND / GRAD / UG-Refine (+ ablations), evaluate
  analyze      -> paper tables (CSV + LaTeX) and figures (PDF + PNG)
  sensitivity  -> (revision) threshold sensitivity of the uncertainty head
  backbone_check -> (revision) fp16 vs fp32 and baseline-width check of the backbone

Backends: "anysplat" (real, needs CUDA + gsplat) or "mock" (tiny CPU smoke test).
Usage:  python ugrefine.py <stage> --config config.json [--shard i --nshards n]
"""
import argparse, json, math, os, random, sys, time, glob, traceback, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C0 = 0.28209479177387814  # SH DC constant
IMG_EXT = (".png", ".jpg", ".jpeg", ".JPG", ".PNG", ".JPEG")


# ----------------------------------------------------------------------------- utils
def load_cfg(path):
    with open(path) as f:
        return json.load(f)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def combo_key(c):
    return f"{c['dataset']}__{c['scene'].replace('/', '-')}__nv{c['nv']}"


# ----------------------------------------------------------------------------- images
def load_image(path, res):
    """Resize short side to `res`, centre-crop res x res. Returns [3,res,res] in [0,1]."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = res / min(w, h)
    im = im.resize((max(res, round(w * s)), max(res, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - res) // 2, (h - res) // 2
    im = im.crop((l, t, l + res, t + res))
    return torch.from_numpy(np.array(im)).float().permute(2, 0, 1) / 255.0


def load_images(paths, res):
    return torch.stack([load_image(p, res) for p in paths], 0)


# ----------------------------------------------------------------------------- geometry
def quat_to_rotmat(q):  # q [N,4] wxyz
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def rotmat_to_quat(R):  # R [N,3,3] -> wxyz
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.zeros(R.shape[0], 4, dtype=R.dtype, device=R.device)
    c1 = t > 0
    s = torch.sqrt(torch.clamp(t[c1] + 1.0, min=1e-12)) * 2
    q[c1, 0] = 0.25 * s
    q[c1, 1] = (m[c1, 2, 1] - m[c1, 1, 2]) / s
    q[c1, 2] = (m[c1, 0, 2] - m[c1, 2, 0]) / s
    q[c1, 3] = (m[c1, 1, 0] - m[c1, 0, 1]) / s
    r = ~c1
    c2 = r & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    s = torch.sqrt(torch.clamp(1.0 + m[c2, 0, 0] - m[c2, 1, 1] - m[c2, 2, 2], min=1e-12)) * 2
    q[c2, 0] = (m[c2, 2, 1] - m[c2, 1, 2]) / s
    q[c2, 1] = 0.25 * s
    q[c2, 2] = (m[c2, 0, 1] + m[c2, 1, 0]) / s
    q[c2, 3] = (m[c2, 0, 2] + m[c2, 2, 0]) / s
    c3 = r & ~c2 & (m[:, 1, 1] > m[:, 2, 2])
    s = torch.sqrt(torch.clamp(1.0 + m[c3, 1, 1] - m[c3, 0, 0] - m[c3, 2, 2], min=1e-12)) * 2
    q[c3, 0] = (m[c3, 0, 2] - m[c3, 2, 0]) / s
    q[c3, 1] = (m[c3, 0, 1] + m[c3, 1, 0]) / s
    q[c3, 2] = 0.25 * s
    q[c3, 3] = (m[c3, 1, 2] + m[c3, 2, 1]) / s
    c4 = r & ~c2 & ~c3
    s = torch.sqrt(torch.clamp(1.0 + m[c4, 2, 2] - m[c4, 0, 0] - m[c4, 1, 1], min=1e-12)) * 2
    q[c4, 0] = (m[c4, 1, 0] - m[c4, 0, 1]) / s
    q[c4, 1] = (m[c4, 0, 2] + m[c4, 2, 0]) / s
    q[c4, 2] = (m[c4, 1, 2] + m[c4, 2, 1]) / s
    q[c4, 3] = 0.25 * s
    return F.normalize(q, dim=-1)


def cov_to_scale_quat(cov, chunk=65536):
    """cov [N,3,3] -> scales [N,3], quats wxyz [N,4] (exact, convention-free; chunked to bound GPU memory)."""
    cov = 0.5 * (cov + cov.transpose(1, 2))
    scales, quats = [], []
    for i in range(0, cov.shape[0], chunk):
        c = cov[i:i + chunk].double()
        evals, evecs = torch.linalg.eigh(c)
        sc = torch.sqrt(torch.clamp(evals, min=1e-14)).float()
        Rm = evecs.float()
        Rm[torch.det(Rm) < 0, :, 2] *= -1
        scales.append(sc); quats.append(rotmat_to_quat(Rm))
        del c, evals, evecs
    return torch.cat(scales, 0), torch.cat(quats, 0)


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0],
                        -v[..., 1], v[..., 0], z], -1).reshape(*v.shape[:-1], 3, 3)


def se3_exp(xi):  # xi [N,6] (omega, t) -> [N,4,4] (first-order translation, fine for small deltas)
    w, t = xi[:, :3], xi[:, 3:]
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-8)[..., None]
    K = skew(w / th[..., 0])
    I = torch.eye(3, device=xi.device, dtype=xi.dtype).expand(xi.shape[0], 3, 3)
    R = I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)
    T = torch.eye(4, device=xi.device, dtype=xi.dtype).repeat(xi.shape[0], 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T


def align_joint_to_context(c2w_ctx, c2w_joint, nv, return_info=False):
    """Sim(3) mapping the joint-run frame onto the context-run frame, fitted on ALL context cameras:
    rotation = chordal mean of per-camera rotation offsets, scale/translation = least squares on centres."""
    Ra, Rb = c2w_ctx[:, :3, :3], c2w_joint[:nv, :3, :3]
    Ca, Cb = c2w_ctx[:, :3, 3], c2w_joint[:nv, :3, 3]
    M = (Ra @ Rb.transpose(1, 2)).sum(0)
    U, _, Vt = torch.linalg.svd(M)
    D = torch.eye(3, device=M.device, dtype=M.dtype)
    D[2, 2] = torch.sign(torch.det(U @ Vt))
    R = U @ D @ Vt
    ma, mb = Ca.mean(0), Cb.mean(0)
    xa, xb = Ca - ma, (R @ (Cb - mb).T).T
    s = float((xa * xb).sum() / (xb * xb).sum().clamp(min=1e-12)) if nv > 1 else 1.0
    t = ma - s * (R @ mb)
    out = c2w_joint.clone()
    out[:, :3, :3] = R @ c2w_joint[:, :3, :3]
    out[:, :3, 3] = (s * (R @ c2w_joint[:, :3, 3].T)).T + t
    if not return_info:
        return out
    ext = (Ca - ma).norm(dim=-1).max().clamp(min=1e-8)
    rot_err = torch.rad2deg(torch.arccos(((torch.einsum("nij,nij->n", out[:nv, :3, :3], Ra) - 1) / 2).clamp(-1, 1)))
    cen_err = (out[:nv, :3, 3] - Ca).norm(dim=-1) / ext
    return out, {"align_rot_err_deg": float(rot_err.mean()), "align_centre_err_rel": float(cen_err.mean()), "scale": s,
                 "_R": R, "_t": t}


def c2w_into_frame(c2w_main, R, s, t):
    """Inverse of the Sim(3) x_main = s R x_j + t applied to cameras: express main-frame cameras in frame j."""
    out = c2w_main.clone()
    out[:, :3, :3] = R.T @ c2w_main[:, :3, :3]
    out[:, :3, 3] = ((R.T @ (c2w_main[:, :3, 3] - t).T).T) / s
    return out


# ----------------------------------------------------------------------------- renderers
class GsplatRenderer:
    def __init__(self):
        from gsplat import rasterization
        self.rast = rasterization

    def __call__(self, means, quats, scales, opac, colors, viewmats, Ks, W, H,
                 sh_degree=None, mode="RGB", bg=None):
        rc, ra, meta = self.rast(
            means=means, quats=quats, scales=scales, opacities=opac, colors=colors,
            viewmats=viewmats, Ks=Ks, width=W, height=H, sh_degree=sh_degree,
            packed=False, render_mode=mode, backgrounds=bg)
        return rc, ra[..., 0], meta


class MockRenderer:
    """Tiny dense differentiable splatter for CPU smoke tests (isotropic footprints)."""

    def __call__(self, means, quats, scales, opac, colors, viewmats, Ks, W, H,
                 sh_degree=None, mode="RGB", bg=None):
        if sh_degree is not None:
            colors = torch.clamp_min(colors[:, 0, :] * C0 + 0.5, 0.0)
        Cn = viewmats.shape[0]
        ys, xs = torch.meshgrid(torch.arange(H, dtype=means.dtype) + 0.5,
                                torch.arange(W, dtype=means.dtype) + 0.5, indexing="ij")
        outs, alphas, pcs = [], [], []
        uvs = []
        for c in range(Cn):
            pc = (viewmats[c, :3, :3] @ means.T).T + viewmats[c, :3, 3]
            z = pc[:, 2].clamp(min=1e-3)
            uvs.append((Ks[c] @ (pc / z[:, None]).T).T[:, :2])
            pcs.append(pc)
        m2d = torch.stack(uvs, 0)                     # used below, so its .grad is populated
        for c in range(Cn):
            pc = pcs[c]
            z = pc[:, 2].clamp(min=1e-3)
            uv = m2d[c]
            sig = (Ks[c, 0, 0] * scales.mean(-1) / z).clamp(min=0.5)
            order = torch.argsort(z.detach())
            d2 = (xs[None] - uv[order, 0, None, None]) ** 2 + (ys[None] - uv[order, 1, None, None]) ** 2
            a = (opac[order, None, None] * torch.exp(-0.5 * d2 / sig[order, None, None] ** 2)).clamp(max=0.99)
            a = a * (pc[order, 2] > 1e-3).float()[:, None, None]
            T = torch.cumprod(torch.cat([torch.ones_like(a[:1]), 1 - a[:-1]], 0), 0)
            w = a * T
            feats = colors[order]
            img = torch.einsum("nhw,nd->hwd", w, feats)
            if mode in ("ED", "RGB+ED"):
                depth = torch.einsum("nhw,n->hw", w, z[order]) / w.sum(0).clamp(min=1e-6)
                img = depth[..., None] if mode == "ED" else torch.cat([img, depth[..., None]], -1)
            outs.append(img)
            alphas.append(w.sum(0))
        meta = {"means2d": m2d}
        return torch.stack(outs, 0), torch.stack(alphas, 0), meta


def make_renderer(cfg):
    return MockRenderer() if cfg["backend"] == "mock" else GsplatRenderer()


# ----------------------------------------------------------------------------- Gaussians container
GKEYS = ["means", "quats", "log_scales", "opac_logit", "sh"]


def g_render(R, G, sh_degree, vm, K, W, H, mode="RGB", colors=None):
    scales = torch.exp(G["log_scales"])
    opac = torch.sigmoid(G["opac_logit"])
    if colors is None:
        return R(G["means"], G["quats"], scales, opac, G["sh"], vm, K, W, H, sh_degree=sh_degree, mode=mode)
    return R(G["means"], G["quats"], scales, opac, colors, vm, K, W, H, sh_degree=None, mode=mode)


def g_to(G, device, dtype=torch.float32):
    return {k: v.to(device=device, dtype=dtype) for k, v in G.items()}


def g_select(G, mask):
    return {k: v[mask] for k, v in G.items()}


# ----------------------------------------------------------------------------- backends: feed-forward model
class AnySplatBackend:
    def __init__(self, cfg):
        sys.path.insert(0, cfg["anysplat_dir"])
        from src.model.model.anysplat import AnySplat
        self.model = AnySplat.from_pretrained(cfg.get("anysplat_weights", "lhjiang/anysplat")).to(dev()).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.dtype = getattr(torch, cfg.get("amp_dtype", "float16"))
        self.res = cfg["res"]

    @torch.no_grad()
    def infer(self, imgs, need_gaussians=True):  # imgs [V,3,H,W] in [0,1]
        x = imgs[None].to(dev())
        if self.dtype == torch.float32:
            g, pose = self.model.inference(x)
        else:
            with torch.autocast("cuda", dtype=self.dtype):
                g, pose = self.model.inference(x)
        self.last_raw = g if need_gaussians else None
        G, shd = self._gaussians(g) if need_gaussians else (None, None)
        del g
        E = pose["extrinsic"][0].float()
        K = pose["intrinsic"][0].float()
        if E.shape[-2] == 3:
            E = torch.cat([E, torch.tensor([0, 0, 0, 1.0], device=E.device).expand(E.shape[0], 1, 4)], 1)
        return G, shd, E, K

    def _gaussians(self, g):
        def first(*names):
            for n in names:
                if hasattr(g, n):
                    v = getattr(g, n)
                    return v[0] if v.dim() > 1 and v.shape[0] == 1 else v
            return None
        means = first("means").float()
        opac = first("opacities", "opacity").float().reshape(-1)
        harm = first("harmonics", "sh", "shs").float()           # [N,3,d_sh] (pixelSplat family)
        if harm.shape[-1] == 3 and harm.shape[-2] != 3:           # already [N,K,3]
            sh = harm
        else:
            sh = harm.permute(0, 2, 1).contiguous()               # -> [N,K,3]
        cov = first("covariances")
        cov = cov.float() if cov is not None else None
        shd = int(round(math.sqrt(sh.shape[1]))) - 1
        ok = torch.isfinite(means).all(-1) & torch.isfinite(opac) & torch.isfinite(sh).flatten(1).all(-1)
        if cov is not None:
            ok &= torch.isfinite(cov).flatten(1).all(-1)
        if not bool(ok.all()):
            print(f"  dropping {int((~ok).sum())} non-finite Gaussians")
            means, opac, sh = means[ok], opac[ok], sh[ok]
            cov = cov[ok] if cov is not None else None
        if cov is not None:
            scales, quats = cov_to_scale_quat(cov)
        else:  # fall back to scales + rotations (assume xyzw, convert to wxyz)
            scales = first("scales").float()
            r = first("rotations").float()
            if not bool(ok.all()):
                scales, r = scales[ok], r[ok]
            quats = F.normalize(torch.cat([r[:, 3:], r[:, :3]], -1), dim=-1)
        G = {"means": means, "quats": quats, "log_scales": torch.log(scales.clamp(min=1e-8)),
             "opac_logit": torch.logit(opac.clamp(1e-4, 1 - 1e-4)), "sh": sh}
        return G, shd


class MockBackend:
    """Synthetic 'feed-forward model': noisy copy of the GT Gaussians of a mock scene."""

    def __init__(self, cfg):
        self.cfg = cfg

    def infer(self, imgs, scene_gt, cam_idx):
        gt = scene_gt
        n = gt["means"].shape[0]
        g = torch.Generator().manual_seed(len(cam_idx) * 7 + int(cam_idx[0]))
        noise = torch.randn(n, 3, generator=g) * 0.08
        bad = torch.rand(n, generator=g) < 0.3          # 30% badly placed -> high uncertainty
        noise[bad] *= 5
        G = {"means": gt["means"] + noise, "quats": gt["quats"].clone(),
             "log_scales": gt["log_scales"].clone(), "opac_logit": gt["opac_logit"].clone(),
             "sh": gt["sh"] + 0.3 * torch.randn(gt["sh"].shape, generator=g) * bad[:, None, None]}
        c2w = torch.linalg.inv(gt["viewmats"][cam_idx])
        s = 1.0 + 0.1 * len(cam_idx)                     # arbitrary scale per run, like a real FF model
        c2w_s = c2w.clone()
        c2w_s[:, :3, 3] *= s
        K = gt["Ks"][cam_idx] / torch.tensor([gt["W"], gt["H"], 1.0])[None, :, None]  # normalised K
        return G, 0, c2w_s, K


# ----------------------------------------------------------------------------- mock dataset
def make_mock_dataset(root, n_scenes=3, n_frames=24, res=32):
    """Writes tiny PNG scenes + gt.pt so the full pipeline can be smoke-tested on CPU."""
    from PIL import Image
    R = MockRenderer()
    for s in range(n_scenes):
        d = Path(root) / f"scene{s}"
        (d / "images").mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(s)
        n = 150
        means = torch.cat([torch.rand(n, 2, generator=g) * 4 - 2, torch.rand(n, 1, generator=g) * 1.5 + 4], 1)
        G = {"means": means, "quats": F.normalize(torch.randn(n, 4, generator=g), dim=-1),
             "log_scales": torch.full((n, 3), math.log(0.12)), "opac_logit": torch.full((n,), 2.0),
             "sh": ((torch.rand(n, 1, 3, generator=g) - 0.5) / C0)}
        vms, Ks = [], []
        for i in range(n_frames):
            ang = (i / (n_frames - 1) - 0.5) * 0.6
            c2w = torch.eye(4)
            c2w[:3, :3] = torch.tensor([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
            c2w[:3, 3] = torch.tensor([math.sin(ang) * 1.5, 0, 0])
            vms.append(torch.linalg.inv(c2w))
            Ks.append(torch.tensor([[res * 1.0, 0, res / 2], [0, res * 1.0, res / 2], [0, 0, 1]]))
        vms, Ks = torch.stack(vms), torch.stack(Ks)
        with torch.no_grad():
            img, _, _ = g_render(R, G, 0, vms, Ks, res, res)
        for i in range(n_frames):
            Image.fromarray((img[i].clamp(0, 1).numpy() * 255).astype(np.uint8)).save(d / "images" / f"{i:03d}.png")
        torch.save({**G, "viewmats": vms, "Ks": Ks, "W": res, "H": res}, d / "gt.pt")
        pb = []
        for i in range(n_frames):
            c2w = torch.linalg.inv(vms[i]).numpy()
            Rl = np.stack([c2w[:3, 1], c2w[:3, 0], -c2w[:3, 2]], -1)   # OpenCV -> LLFF [down,right,back]
            p = np.concatenate([Rl, c2w[:3, 3:4], np.array([[res], [res], [Ks[i, 0, 0].item()]])], 1)
            pb.append(np.concatenate([p.reshape(-1), [1.0, 10.0]]))
        np.save(d / "poses_bounds.npy", np.array(pb))


# ----------------------------------------------------------------------------- stage: prepare
def find_scenes(root, img_dirs):
    scenes = []
    root = Path(root)
    if not root.exists():
        return scenes
    for d in sorted([root] + [p for p in root.rglob("*") if p.is_dir()]):
        if len(d.relative_to(root).parts) > 4:
            continue
        for sub in img_dirs:
            p = d / sub
            if p.is_dir():
                ims = sorted([x for x in p.iterdir() if x.suffix in IMG_EXT])
                if len(ims) >= 10:
                    scenes.append((str(d.relative_to(root)) or d.name, [str(x) for x in ims]))
                    break
    names = {s[0] for s in scenes}  # drop parents that only contain other scenes
    return [s for s in scenes if not any(n != s[0] and n.startswith(s[0] + "/") for n in names)]


def select_views(n, nv, span_frac, n_tgt):
    span = int(min(n - 1, max(nv + n_tgt, round(span_frac * (n - 1)))))
    start = (n - 1 - span) // 2
    ctx = sorted(set(int(round(x)) for x in np.linspace(start, start + span, nv)))
    cand = [i for i in range(start, start + span + 1) if i not in ctx]
    if len(cand) <= n_tgt:
        tgt = cand
    else:
        tgt = [cand[int(round(x))] for x in np.linspace(0, len(cand) - 1, n_tgt + 2)[1:-1]]
    return ctx, sorted(set(tgt))


# ----------------------------------------------------------------------------- ground-truth poses (OpenCV c2w)
def _crop_intrinsics(fx, fy, cx, cy, W, H, res):
    """Intrinsics after our loader: resize short side to `res`, centre-crop res x res."""
    s = res / min(W, H)
    Wn, Hn = max(res, round(W * s)), max(res, round(H * s))
    return [[fx * s, 0.0, cx * s - (Wn - res) // 2], [0.0, fy * s, cy * s - (Hn - res) // 2], [0.0, 0.0, 1.0]]


def read_poses_bounds(path, n_frames):
    """LLFF / Mip-NeRF 360 poses_bounds.npy -> list of (c2w 4x4 OpenCV, (fx,fy,cx,cy,W,H)) in sorted-image order."""
    arr = np.load(path)
    if arr.shape[0] != n_frames:
        return None
    P = arr[:, :15].reshape(-1, 3, 5)
    out = []
    for p in P:
        Rl, t, (h, w, f) = p[:, :3], p[:, 3], p[:, 4]
        Rc = np.stack([Rl[:, 1], Rl[:, 0], -Rl[:, 2]], -1)       # [down,right,back] -> [right,down,forward]
        c2w = np.eye(4); c2w[:3, :3] = Rc; c2w[:3, 3] = t
        out.append((c2w, (f, f, w / 2, h / 2, w, h)))
    return out


def read_colmap_bin(sparse_dir):
    """COLMAP images.bin + cameras.bin -> {image_name: (c2w 4x4 OpenCV, (fx,fy,cx,cy,W,H))}."""
    import struct
    nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
    cams = {}
    with open(Path(sparse_dir) / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            prm = struct.unpack("<" + "d" * nparams[model], f.read(8 * nparams[model]))
            if model in (0, 2, 3, 8, 9):          # single focal: f, cx, cy, ...
                fx = fy = prm[0]; cx, cy = prm[1], prm[2]
            else:                                  # fx, fy, cx, cy, ...
                fx, fy, cx, cy = prm[:4]
            cams[cid] = (fx, fy, cx, cy, w, h)
    out = {}
    with open(Path(sparse_dir) / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (ch := f.read(1)) != b"\x00":
                name += ch
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * npts, 1)
            Rw = quat_to_rotmat(torch.tensor([[qw, qx, qy, qz]], dtype=torch.float64))[0].numpy()
            w2c = np.eye(4); w2c[:3, :3] = Rw; w2c[:3, 3] = [tx, ty, tz]
            out[name.decode()] = (np.linalg.inv(w2c), cams[cid])
    return out


def load_gt_poses(scene_dir, frames, res):
    """Returns per-frame (c2w list, K list) or None. Tries poses_bounds.npy, then COLMAP sparse/0."""
    d = Path(scene_dir)
    recs = None
    if (d / "poses_bounds.npy").exists():
        pb = read_poses_bounds(d / "poses_bounds.npy", len(frames))
        if pb is not None:
            recs = pb
    if recs is None:
        for sp in (d / "sparse" / "0", d / "sparse"):
            if (sp / "images.bin").exists():
                cm = read_colmap_bin(sp)
                names = [Path(fr).name for fr in frames]
                if all(n in cm for n in names):
                    recs = [cm[n] for n in names]
                break
    if recs is None:
        return None
    c2ws = [r[0].tolist() for r in recs]
    Ks = [_crop_intrinsics(*r[1], res) for r in recs]
    return c2ws, Ks


def stage_prepare(cfg):
    combos = []
    for ds, dcfg in cfg["datasets"].items():
        scenes = find_scenes(dcfg["root"], dcfg.get("img_dirs", ["images_4", "images_8", "images"]))
        if dcfg.get("scenes"):
            scenes = [s for s in scenes if s[0].split("/")[-1] in dcfg["scenes"] or s[0] in dcfg["scenes"]]
        print(f"[prepare] {ds}: {len(scenes)} scenes -> {[s[0] for s in scenes]}")
        for name, frames in scenes:
            sdir = str(Path(dcfg["root"]) / name)
            gt = load_gt_poses(sdir, frames, cfg["res"]) if cfg.get("use_gt_poses", True) else None
            print(f"[prepare]   {name}: {len(frames)} frames, GT poses: {'yes' if gt else 'NO (joint-run fallback)'}")
            for nv in cfg["n_views"]:
                ctx, tgt = select_views(len(frames), nv, dcfg.get("span_frac", 1.0), cfg["n_targets"])
                if len(ctx) < nv or len(tgt) < 2:
                    continue
                cb = {"dataset": ds, "scene": name, "nv": nv, "scene_dir": sdir,
                      "ctx": [frames[i] for i in ctx], "tgt": [frames[i] for i in tgt],
                      "ctx_idx": ctx, "tgt_idx": tgt}
                if gt is not None:
                    cb["gt_c2w"] = [gt[0][i] for i in ctx + tgt]
                    cb["gt_K"] = [gt[1][i] for i in ctx + tgt]
                combos.append(cb)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    with open(Path(cfg["out_dir"]) / "scenes.json", "w") as f:
        json.dump(combos, f, indent=1)
    print(f"[prepare] {len(combos)} (scene, n_views) combinations written")
    return combos


# ----------------------------------------------------------------------------- uncertainty features
FEAT_NAMES = ["nvis", "opacity", "log_scale_max", "anisotropy", "log_depth",     # base   0-4
              "geo_abs_mean", "geo_std", "front_frac",                          # geo    5-7
              "pho_var", "pho_dc"]                                              # photo  8-9
FEAT_GROUPS = {"all": list(range(10)), "geo": [0, 1, 2, 3, 4, 5, 6, 7], "pho": [0, 1, 2, 3, 4, 8, 9]}


@torch.no_grad()
def compute_features(R, G, shd, vm, K, W, H, imgs, chunk=4, vis_thr=-0.05, front_thr=0.05):
    """Cross-view consistency features per Gaussian (no ensembles, one depth render per view)."""
    V, N = vm.shape[0], G["means"].shape[0]
    depths = []
    for i in range(0, V, chunk):
        d, _, _ = g_render(R, G, shd, vm[i:i + chunk], K[i:i + chunk], W, H, mode="ED")
        depths.append(d[..., 0])
    depth = torch.cat(depths, 0)                                     # [V,H,W]
    mu = G["means"]
    pc = torch.einsum("vij,nj->vni", vm[:, :3, :3], mu) + vm[:, None, :3, 3]   # [V,N,3]
    z = pc[..., 2]
    uv = torch.einsum("vij,vnj->vni", K, pc / z.clamp(min=1e-6)[..., None])[..., :2]
    grid = torch.stack([uv[..., 0] / W * 2 - 1, uv[..., 1] / H * 2 - 1], -1)[:, :, None, :]  # [V,N,1,2]
    inside = (z > 1e-3) & (grid[..., 0, 0].abs() < 1) & (grid[..., 0, 1].abs() < 1)
    Dz = F.grid_sample(depth[:, None], grid, align_corners=False, mode="bilinear")[:, 0, :, 0]  # [V,N]
    col = F.grid_sample(imgs.to(mu.device), grid, align_corners=False, mode="bilinear")[..., 0].permute(0, 2, 1)  # [V,N,3]
    rel = (Dz - z) / Dz.clamp(min=1e-6)                              # >0: in front of surface (floater)
    vis = inside & (rel > vis_thr) & (Dz > 1e-6)
    vf = vis.float()
    nvis = vf.sum(0)
    den = nvis.clamp(min=1)
    geo_abs = (rel.abs() * vf).sum(0) / den
    geo_std = torch.sqrt(((rel - (rel * vf).sum(0) / den) ** 2 * vf).sum(0) / den)
    front = ((rel > front_thr).float() * vf).sum(0) / den
    cmean = (col * vf[..., None]).sum(0) / den[:, None]
    pho_var = (((col - cmean) ** 2).mean(-1) * vf).sum(0) / den
    dc = (G["sh"][:, 0, :] * C0 + 0.5).clamp(0, 1)
    pho_dc = ((col - dc[None]).abs().mean(-1) * vf).sum(0) / den
    s = torch.exp(G["log_scales"])
    zc = z[0].clamp(min=1e-3)
    feats = torch.stack([
        nvis / V, torch.sigmoid(G["opac_logit"]), torch.log(s.max(-1).values + 1e-8),
        torch.log(s.max(-1).values / s.min(-1).values.clamp(min=1e-8)),
        torch.log(zc / zc.median()), geo_abs.clamp(max=5), geo_std.clamp(max=5), front,
        pho_var, pho_dc], -1)
    # unseen Gaussians: worst-case geometry/photo values
    unseen = nvis == 0
    feats[unseen, 5:7] = 5.0
    feats[unseen, 8:10] = 1.0
    return torch.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)


# ----------------------------------------------------------------------------- uncertainty head
class UncHead(nn.Module):
    def __init__(self, idx, hidden=64):
        super().__init__()
        self.idx = idx
        self.register_buffer("mu", torch.zeros(len(idx)))
        self.register_buffer("sd", torch.ones(len(idx)))
        self.register_buffer("temp", torch.ones(()))
        self.net = nn.Sequential(nn.Linear(len(idx), hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))
        self.log_bg = nn.Parameter(torch.tensor(-1.0))

    def forward(self, feats, calibrated=True):
        x = (feats[:, self.idx] - self.mu) / self.sd
        u = F.softplus(self.net(x)[:, 0]) + 1e-3
        return u * self.temp if calibrated else u

    def bg(self):
        return F.softplus(self.log_bg) + 1e-3


RENDER_ALPHA_THR = [0.1]   # coverage threshold of eq. (5); set from cfg["alpha_thr"]


def render_unc(R, G, u, vm, K, W, H, bg_val, alpha_thr=None):
    """Per-pixel Laplace scale b: opacity-normalised average of per-Gaussian u (bg where nothing is hit)."""
    out, alpha, _ = g_render(R, G, None, vm, K, W, H, colors=u[:, None].repeat(1, 3))
    s = (alpha / (alpha_thr or RENDER_ALPHA_THR[0])).clamp(0, 1)
    return s * out.mean(-1) / (alpha + 1e-4) + (1 - s) * bg_val + 1e-3   # [C,H,W]


def inv_softplus(y):
    y = float(max(y, 1e-6))
    return y + math.log(-math.expm1(-y))


def laplace_nll(e, b):
    return (e / b + torch.log(b)).mean()


# ----------------------------------------------------------------------------- metrics
def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10))).tolist()


def _gauss_win(ws=11, sigma=1.5, ch=3, device="cpu"):
    g = torch.exp(-((torch.arange(ws, device=device) - ws // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None]
    return g.expand(ch, 1, ws, ws).contiguous()


def ssim(a, b):  # [C,3,H,W]
    w = _gauss_win(device=a.device)
    mu1, mu2 = F.conv2d(a, w, groups=3), F.conv2d(b, w, groups=3)
    s11 = F.conv2d(a * a, w, groups=3) - mu1 ** 2
    s22 = F.conv2d(b * b, w, groups=3) - mu2 ** 2
    s12 = F.conv2d(a * b, w, groups=3) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return m.mean(dim=(1, 2, 3)).tolist()


def ssim_loss_map(a, b):  # single image [3,H,W], differentiable
    w = _gauss_win(device=a.device)
    a, b = a[None], b[None]
    mu1, mu2 = F.conv2d(a, w, groups=3, padding=5), F.conv2d(b, w, groups=3, padding=5)
    s11 = F.conv2d(a * a, w, groups=3, padding=5) - mu1 ** 2
    s22 = F.conv2d(b * b, w, groups=3, padding=5) - mu2 ** 2
    s12 = F.conv2d(a * b, w, groups=3, padding=5) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return 1 - (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))).mean()


class LPIPSMetric:
    def __init__(self):
        try:
            import lpips
            self.fn = lpips.LPIPS(net="vgg", verbose=False).to(dev()).eval()
        except Exception:
            self.fn = None

    @torch.no_grad()
    def __call__(self, a, b):
        if self.fn is None or a.shape[-1] < 32:
            return [float("nan")] * a.shape[0]
        return self.fn(a * 2 - 1, b * 2 - 1).flatten().tolist()


def sparsification(e, u, fracs):
    """Return (pred_curve, oracle_curve) of mean error after removing the top-f most uncertain pixels."""
    e, u = e.flatten(), u.flatten()
    n = e.numel()
    eo = torch.sort(e, descending=True).values
    ep = e[torch.argsort(u, descending=True)]
    cs_o, cs_p = torch.cumsum(eo.flip(0), 0).flip(0), torch.cumsum(ep.flip(0), 0).flip(0)
    pc, oc = [], []
    for f in fracs:
        k = min(int(f * n), n - 1)
        pc.append((cs_p[k] / (n - k)).item())
        oc.append((cs_o[k] / (n - k)).item())
    return pc, oc


def ause(pc, oc, fracs):
    p, o = np.array(pc) / pc[0], np.array(oc) / pc[0]
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(p - o, fracs))


def laplace_calibration(e, b, ps):
    cov = [float((e <= -b * math.log(1 - p)).float().mean()) for p in ps]
    return cov, float(np.mean(np.abs(np.array(cov) - np.array(ps))))


def spearman(e, u, n=50000):
    from scipy.stats import spearmanr
    e, u = e.flatten().cpu().numpy(), u.flatten().cpu().numpy()
    if e.size > n:
        idx = np.random.default_rng(0).choice(e.size, n, replace=False)
        e, u = e[idx], u[idx]
    return float(spearmanr(e, u).correlation)


# ----------------------------------------------------------------------------- stage: cache
def detect_convention(R, G, shd, E, Kraw, imgs, W, H):
    """Decide whether model extrinsics are c2w or w2c, and whether K is normalised."""
    K = Kraw.clone()
    if K[0, 0, 0] < 5:  # normalised intrinsics
        K[:, 0, :] *= W
        K[:, 1, :] *= H
    best = None
    for name, vm in (("c2w", torch.linalg.inv(E)), ("w2c", E)):
        with torch.no_grad():
            img, _, _ = g_render(R, G, shd, vm[:1], K[:1], W, H)
        err = (img[0].permute(2, 0, 1).clamp(0, 1) - imgs[:1].to(img.device)[0]).abs().mean().item()
        if best is None or err < best[1]:
            best = (name, err)
    return best[0], bool(Kraw[0, 0, 0] < 5)


def to_viewmats(E, Kraw, conv, W, H):
    vm = torch.linalg.inv(E) if conv["extr"] == "c2w" else E
    K = Kraw.clone()
    if conv["normK"]:
        K[:, 0, :] *= W
        K[:, 1, :] *= H
    return vm, K


def refine_target_poses(R, G, shd, vm, K, W, H, gt, steps, lr):
    """Coarse-to-fine photometric refinement of target cameras with FROZEN FF Gaussians
    (identical for all methods; standard protocol for pose-free feed-forward models)."""
    if steps <= 0:
        return vm
    Gd = {k: v.detach() for k, v in G.items()}
    for factor, n_it in ((4, steps), (2, steps // 2), (1, steps // 2)):
        w, h = W // factor, H // factor
        Ks = K.clone(); Ks[:, :2, :] /= factor
        tgt = F.interpolate(gt, size=(h, w), mode="area")
        xi = torch.zeros(vm.shape[0], 6, device=vm.device, requires_grad=True)
        opt = torch.optim.Adam([xi], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, n_it))
        best = (None, float("inf"))
        for _ in range(n_it):
            img, _, _ = g_render(R, Gd, shd, se3_exp(xi) @ vm, Ks, w, h)
            per = (img.permute(0, 3, 1, 2) - tgt).abs().mean(dim=(1, 2, 3))
            loss = per.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        vm = (se3_exp(xi.detach()) @ vm).detach()
    return vm


def scene_scale(vm_ctx, G):
    C = torch.linalg.inv(vm_ctx)[:, :3, 3]
    ext = (C - C.mean(0)).norm(dim=-1).max().item() * 1.1
    zc = ((vm_ctx[0, :3, :3] @ G["means"].T).T + vm_ctx[0, :3, 3])[:, 2]
    return max(ext, 0.1 * zc.median().abs().item(), 1e-3)


def feat_kw(cfg):
    return {"vis_thr": cfg.get("vis_thr", -0.05), "front_thr": cfg.get("front_thr", 0.05)}


def pose_mode(cfg, c):
    """joint   : Protocol A - target poses from a joint (context + target) run, Sim(3)-aligned.
       gt      : Protocol B - dataset (SfM) poses and intrinsics, Sim(3)-aligned to the predicted context cameras.
       gt_predK: Protocol C - dataset extrinsics, but the intrinsics PREDICTED for the context views; with
                 eval_pose_refine = False no held-out image is used before evaluation."""
    m = cfg.get("pose_mode")
    if m is None:
        m = "gt" if c.get("gt_c2w") is not None else "joint"
    if m in ("gt", "gt_predK") and c.get("gt_c2w") is None:
        return None
    return m


def backend_infer(cfg, backend, imgs, c, idx, need_gaussians=True):
    if cfg["backend"] == "mock":
        gt = torch.load(Path(c["scene_dir"]) / "gt.pt")
        return backend.infer(imgs, gt, idx)
    return backend.infer(imgs, need_gaussians=need_gaussians)


def cache_one(cfg, backend, R, c, conv, d, ensemble=False):
    """Run the backbone on one (scene, n_views) combination, place the held-out cameras, compute features.
    Returns (data dict for the cache file, summary dict)."""
    t0 = time.time()
    ctx_imgs = load_images(c["ctx"], cfg["res"]).to(d)
    tgt_imgs = load_images(c["tgt"], cfg["res"]).to(d)
    H = W = cfg["res"]
    mode = pose_mode(cfg, c)
    if mode is None:
        raise RuntimeError("no dataset poses for this scene (needed by pose_mode %s)" % cfg.get("pose_mode"))
    G, shd, E_ctx, K_ctx = backend_infer(cfg, backend, ctx_imgs, c, c["ctx_idx"])
    if mode == "joint":
        _, _, E_all, K_all = backend_infer(cfg, backend, torch.cat([ctx_imgs, tgt_imgs]), c, c["ctx_idx"] + c["tgt_idx"],
                                           need_gaussians=False)
    else:
        E_all, K_all = E_ctx, K_ctx
    G = g_to(G, d)
    E_ctx, K_ctx, E_all, K_all = [x.to(d).float() for x in (E_ctx, K_ctx, E_all, K_all)]
    if conv.get("extr") is None:
        extr, normK = detect_convention(R, G, shd, E_ctx, K_ctx, ctx_imgs, W, H)
        conv.update({"extr": extr, "normK": normK})
    vm_ctx, Kc = to_viewmats(E_ctx, K_ctx, conv, W, H)
    nv = c["nv"]
    if mode in ("gt", "gt_predK"):
        c2w_gt = torch.tensor(c["gt_c2w"], dtype=torch.float32, device=d)
        c2w_al, ainfo = align_joint_to_context(torch.linalg.inv(vm_ctx), c2w_gt, nv, return_info=True)
        if mode == "gt":
            Kt = torch.tensor(c["gt_K"], dtype=torch.float32, device=d)[nv:]
        else:   # same physical camera: use the mean intrinsics predicted for the context views
            Kt = Kc.mean(0, keepdim=True).repeat(len(c["tgt"]), 1, 1)
    else:
        vm_all, Ka = to_viewmats(E_all, K_all, conv, W, H)
        c2w_al, ainfo = align_joint_to_context(torch.linalg.inv(vm_ctx), torch.linalg.inv(vm_all), nv, return_info=True)
        Kt = Ka[nv:]
    ainfo.pop("_R", None); ainfo.pop("_t", None)
    ainfo["pose_source"] = mode
    vm_tgt0 = torch.linalg.inv(c2w_al[nv:])
    sc = scene_scale(vm_ctx, G)
    with torch.no_grad():
        r0, _, _ = g_render(R, G, shd, vm_tgt0, Kt, W, H)
    psnr_before = float(np.mean(psnr(r0.permute(0, 3, 1, 2).clamp(0, 1), tgt_imgs)))
    del r0
    vm_ref = refine_target_poses(R, G, shd, vm_tgt0, Kt, W, H, tgt_imgs, cfg["pose_refine_steps"], cfg["pose_refine_lr"])
    psnr_after = psnr_before
    if cfg["pose_refine_steps"] > 0:
        with torch.no_grad():
            r1, _, _ = g_render(R, G, shd, vm_ref, Kt, W, H)
        psnr_after = float(np.mean(psnr(r1.permute(0, 3, 1, 2).clamp(0, 1), tgt_imgs)))
        del r1
    vm_tgt = vm_ref if cfg.get("eval_pose_refine", True) else vm_tgt0
    feats = compute_features(R, G, shd, vm_ctx, Kc, W, H, ctx_imgs, **feat_kw(cfg))
    with torch.no_grad():
        rt, _, _ = g_render(R, G, shd, vm_tgt, Kt, W, H)
        rt = rt.permute(0, 3, 1, 2).clamp(0, 1)
        rc, _, _ = g_render(R, G, shd, vm_ctx, Kc, W, H)
        rc = rc.permute(0, 3, 1, 2).clamp(0, 1)
    err = (rt - tgt_imgs).abs().mean(1)                                  # [T,H,W]
    ens_std, n_members = None, 0
    if ensemble and nv >= cfg.get("ensemble_min_nv", 3):
        # leave-one-view-out ensemble: re-run the backbone without each context view, align its frame to the
        # main run on the shared context cameras, render the held-out views; uncertainty = per-pixel std
        renders = [rt]
        c2w_main = torch.linalg.inv(vm_ctx)
        c2w_tgt_main = torch.linalg.inv(vm_tgt)
        for j in range(nv):
            keep = [i for i in range(nv) if i != j]
            try:
                Gj, shdj, Ej, Kj = backend_infer(cfg, backend, ctx_imgs[keep], c, [c["ctx_idx"][i] for i in keep])
                Gj = g_to(Gj, d)
                vmj, _ = to_viewmats(Ej.to(d).float(), Kj.to(d).float(), conv, W, H)
                _, inf = align_joint_to_context(c2w_main[keep], torch.linalg.inv(vmj), nv - 1, return_info=True)
                c2w_t_j = c2w_into_frame(c2w_tgt_main, inf["_R"], inf["scale"], inf["_t"])
                with torch.no_grad():
                    rj, _, _ = g_render(R, Gj, shdj, torch.linalg.inv(c2w_t_j), Kt, W, H)
                renders.append(rj.permute(0, 3, 1, 2).clamp(0, 1))
                del Gj, rj
            except Exception as ex:
                print(f"[cache]   ensemble member {j} failed: {ex}")
        if len(renders) >= 3:
            ens_std = torch.stack(renders, 0).std(0).mean(1)                # [T,H,W]
            n_members = len(renders)
    data = {"G": {k: (v.half() if k not in ("means",) else v).cpu() for k, v in G.items()},
            "shd": shd, "vm_ctx": vm_ctx.cpu(), "K_ctx": Kc.cpu(), "vm_tgt": vm_tgt.cpu(),
            "K_tgt": Kt.cpu(), "W": W, "H": H, "feats": feats.half().cpu(), "err_ff": err.half().cpu(),
            "scale": sc, "combo": c, "align": ainfo, "tgt_psnr_before_pose_refine": psnr_before}
    if ens_std is not None:
        data["ens_std"] = ens_std.half().cpu()
    summ = {"key": combo_key(c), "n_gauss": int(G["means"].shape[0]),
            "ctx_psnr": float(np.mean(psnr(rc, ctx_imgs))), "tgt_psnr": float(np.mean(psnr(rt, tgt_imgs))),
            "tgt_psnr_before_pose_refine": psnr_before, "tgt_psnr_after_pose_refine": psnr_after,
            "ensemble_members": n_members, "time_s": time.time() - t0, **ainfo}
    return data, summ


def stage_cache(cfg, shard, nshards):
    combos = json.load(open(Path(cfg["out_dir"]) / cfg.get("scenes_file", "scenes.json")))[shard::nshards]
    R = make_renderer(cfg)
    backend = MockBackend(cfg) if cfg["backend"] == "mock" else AnySplatBackend(cfg)
    cache_dir = Path(cfg["cache_dir"]); cache_dir.mkdir(parents=True, exist_ok=True)
    conv_path = Path(cfg["out_dir"]) / "convention.json"
    conv = json.load(open(conv_path)) if conv_path.exists() else {}
    d = dev()
    for c in combos:
        out = cache_dir / f"{combo_key(c)}.pt"
        if out.exists():
            continue
        try:
            had = conv.get("extr") is not None
            data, summ = cache_one(cfg, backend, R, c, conv, d, ensemble=cfg.get("ensemble", False))
            if not had:
                json.dump(conv, open(conv_path, "w"))
                print(f"[cache] detected camera convention: {conv}")
            torch.save(data, out)
            print(f"[cache] {summ['key']}  N={summ['n_gauss']}  ctxPSNR={summ['ctx_psnr']:.2f}"
                  f"  tgtPSNR={summ['tgt_psnr']:.2f} (poses {summ['pose_source']}; before/after pose refine "
                  f"{summ['tgt_psnr_before_pose_refine']:.2f}/{summ['tgt_psnr_after_pose_refine']:.2f})"
                  f"  ctx-pose err {summ['align_rot_err_deg']:.2f} deg  ens={summ['ensemble_members']}"
                  f"  {summ['time_s']:.1f}s", flush=True)
            append_jsonl(str(Path(cfg["out_dir"]) / "results" / "cache_summary.jsonl"), summ)
            del data
        except Exception as ex:
            print(f"[cache] FAILED {combo_key(c)}: {ex}")
            traceback.print_exc()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def stage_sanity(cfg):
    """One scene end-to-end with the real backbone; writes sanity.png + sanity.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    combos = json.load(open(Path(cfg["out_dir"]) / "scenes.json"))
    c = next((x for x in combos if x["nv"] == 4), combos[0])
    R = make_renderer(cfg)
    d = dev()
    imgs = load_images(c["ctx"], cfg["res"]).to(d)
    W = H = cfg["res"]
    t0 = time.time()
    if cfg["backend"] == "mock":
        G, shd, E, K = MockBackend(cfg).infer(imgs, torch.load(Path(c["scene_dir"]) / "gt.pt"), c["ctx_idx"])
    else:
        be = AnySplatBackend(cfg)
        G, shd, E, K = be.infer(imgs)
        g = be.last_raw
        print("raw Gaussians fields:", {k: tuple(getattr(g, k).shape) for k in vars(g) if torch.is_tensor(getattr(g, k))})
    sync(); t_inf = time.time() - t0
    G = g_to(G, d); E, K = E.to(d).float(), K.to(d).float()
    nan = any(torch.isnan(v).any().item() for v in G.values())
    extr, normK = detect_convention(R, G, shd, E, K, imgs, W, H)
    vm, Kp = to_viewmats(E, K, {"extr": extr, "normK": normK}, W, H)
    with torch.no_grad():
        out, _, _ = g_render(R, G, shd, vm, Kp, W, H)
    out = out.permute(0, 3, 1, 2).clamp(0, 1)
    p = float(np.mean(psnr(out, imgs)))
    info = {"scene": combo_key(c), "n_gaussians": int(G["means"].shape[0]), "sh_degree": shd, "nan": nan,
            "camera_convention": extr, "normalised_K": normK, "context_psnr": p, "inference_s": t_inf,
            "gpu_mem_GB": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0}
    print(json.dumps(info, indent=1))
    n = imgs.shape[0]
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 4.6), squeeze=False)
    for i in range(n):
        ax[0, i].imshow(imgs[i].permute(1, 2, 0).cpu()); ax[0, i].set_title(f"input {i}", fontsize=8)
        ax[1, i].imshow(out[i].permute(1, 2, 0).cpu()); ax[1, i].set_title("render", fontsize=8)
        ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.suptitle(f"{combo_key(c)}   context PSNR = {p:.2f} dB", fontsize=9)
    fig.savefig(Path(cfg["out_dir"]) / "sanity.png", dpi=110, bbox_inches="tight")
    json.dump(info, open(Path(cfg["out_dir"]) / "sanity.json", "w"), indent=1)
    print("OK" if (p > 18 and not nan) else "WARNING: low PSNR or NaN - see troubleshooting")


# ----------------------------------------------------------------------------- stage: train heads
def load_cache(cfg, c):
    p = Path(cfg["cache_dir"]) / f"{combo_key(c)}.pt"
    return torch.load(p, map_location="cpu") if p.exists() else None


def folds(cfg):
    ds = list(cfg["datasets"].keys())
    if cfg.get("fold_mode", "lodo") == "lodo" and len(ds) > 1:
        return [(d, [x for x in ds if x != d]) for d in ds]
    return [(d, ds) for d in ds]   # single dataset: train/test on same dataset (scene-split inside)


def head_path(cfg, test_ds, variant):
    return Path(cfg["out_dir"]) / "heads" / f"head_{test_ds}_{variant}.pt"


def train_head(R, train, val, idx, cfg, d, alpha_thr=None, steps=None, log=""):
    """Laplace-NLL training of one uncertainty head + closed-form background and temperature."""
    seed_all(0)
    allf = torch.cat([p["feats"] for p in train], 0)
    head = UncHead(idx).to(d)
    head.mu.copy_(allf[:, idx].mean(0)); head.sd.copy_(allf[:, idx].std(0).clamp(min=1e-4))
    e_mean = float(np.mean([p["err"].mean().item() for p in train]))
    with torch.no_grad():   # start at the constant-uncertainty solution b = mean error
        head.net[-1].bias.fill_(inv_softplus(e_mean)); head.log_bg.fill_(inv_softplus(e_mean))
    opt = torch.optim.Adam(head.parameters(), lr=cfg["head_lr"])
    steps = steps or cfg["head_steps"]
    rng = random.Random(0)
    for it in range(steps):
        p = train[rng.randrange(len(train))]
        j = rng.randrange(p["vm"].shape[0])
        G = g_to(p["G"], d)
        u = head(p["feats"].to(d), calibrated=False)
        b = render_unc(R, G, u, p["vm"][j:j + 1].to(d), p["K"][j:j + 1].to(d), p["W"], p["H"], head.bg(), alpha_thr)
        loss = laplace_nll(p["err"][j:j + 1].to(d), b)
        opt.zero_grad(); loss.backward(); opt.step()
        if log and it % max(1, steps // 5) == 0:
            print(f"[heads] {log} it={it} nll={loss.item():.4f}", flush=True)
    # background scale: closed-form Laplace optimum (mean error) on pixels no Gaussian covers
    ebg = []
    with torch.no_grad():
        for p in train:
            G = g_to(p["G"], d)
            _, a, _ = g_render(R, G, None, p["vm"].to(d), p["K"].to(d), p["W"], p["H"],
                               colors=torch.ones(G["means"].shape[0], 3, device=d))
            m = a < 0.05
            if m.any():
                ebg.append(p["err"].to(d)[m].mean().item())
        if ebg:
            head.log_bg.fill_(inv_softplus(max(float(np.mean(ebg)), 2e-3) - 1e-3))
    # temperature: closed-form optimum of Laplace NLL, tau = mean(e/b)
    ratios = []
    with torch.no_grad():
        for p in (val or train):
            G = g_to(p["G"], d)
            u = head(p["feats"].to(d), calibrated=False)
            b = render_unc(R, G, u, p["vm"].to(d), p["K"].to(d), p["W"], p["H"], head.bg(), alpha_thr)
            ratios.append((p["err"].to(d) / b).mean().item())
    head.temp.fill_(float(np.mean(ratios)))
    return head


def head_pool(cfg, combos, test_ds, train_ds, nv_filter=None, feats_override=None):
    pool = []
    for c in combos:
        if c["dataset"] not in train_ds or (nv_filter and c["nv"] not in nv_filter):
            continue
        if test_ds in train_ds and cfg.get("head_scene_split", True):  # single-dataset mode: scene split
            if zlib.crc32(c["scene"].encode()) % 4 == 0:
                continue
        cc = load_cache(cfg, c)
        if cc is None:
            continue
        geom = {k: cc["G"][k].float() for k in ("means", "quats", "log_scales", "opac_logit")}
        f = feats_override[combo_key(c)] if feats_override is not None else cc["feats"].float()
        pool.append({"G": geom, "feats": f, "vm": cc["vm_tgt"], "K": cc["K_tgt"],
                     "W": cc["W"], "H": cc["H"], "err": cc["err_ff"].float()})
    random.Random(0).shuffle(pool)
    n_val = max(1, len(pool) // 5) if len(pool) > 2 else 0
    return pool[n_val:] or pool, pool[:n_val]


def stage_train_heads(cfg):
    R = make_renderer(cfg)
    d = dev()
    combos = json.load(open(Path(cfg["out_dir"]) / "scenes.json"))
    for test_ds, train_ds in folds(cfg):
        train, val = head_pool(cfg, combos, test_ds, train_ds)
        if not train:
            print(f"[heads] WARNING no cached training scenes for fold test={test_ds} (train datasets {train_ds}); "
                  f"check the cache logs")
            continue
        for variant in cfg["head_variants"]:
            head = train_head(R, train, val, FEAT_GROUPS[variant], cfg, d, log=f"test={test_ds} {variant}")
            hp = head_path(cfg, test_ds, variant); hp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": head.state_dict(), "idx": FEAT_GROUPS[variant]}, hp)
            print(f"[heads] saved {hp.name}  temperature={head.temp.item():.3f}")


def load_head(cfg, test_ds, variant):
    hp = head_path(cfg, test_ds, variant)
    if not hp.exists():
        return None
    ck = torch.load(hp, map_location="cpu")
    h = UncHead(ck["idx"])
    h.load_state_dict(ck["state"])
    return h.to(dev()).eval()


# ----------------------------------------------------------------------------- refinement (Algorithm 1)
def method_table(cfg):
    T, rho = cfg["refine_steps"], cfg["rho"]
    M = {
        "FF":        dict(steps=0),
        "FULL":      dict(gate="none"),
        "RAND":      dict(gate="random"),
        "GRAD":      dict(gate="grad"),
        "UG-Refine": dict(gate="unc", weight=True),                       # default: gate + weight
        "UG-Refine + SP": dict(gate="unc", weight=True, densify=True),     # with split/prune
    }
    abl = {
        "UG gate only":      dict(gate="unc"),
        "UG weight only":    dict(gate="none", weight=True),
        "UG gate + SP":      dict(gate="unc", densify=True),
        "UG (geo feats)":    dict(gate="unc", weight=True, head="geo"),
        "UG (photo feats)":  dict(gate="unc", weight=True, head="pho"),
    }
    for r in cfg["rho_sweep"]:
        abl[f"UG rho={r}"] = dict(gate="unc", weight=True, rho=r, sweep=True)
        abl[f"RAND rho={r}"] = dict(gate="random", rho=r, sweep=True)
    for name in cfg.get("main_methods_exclude", []):
        M.pop(name, None)
    for m in list(M.values()) + list(abl.values()):
        m.setdefault("steps", T); m.setdefault("rho", rho); m.setdefault("gate", "none")
        m.setdefault("weight", False); m.setdefault("densify", False); m.setdefault("head", "all")
        m.setdefault("sweep", False)
    return M, abl


def make_params(G):
    return {k: nn.Parameter(v.detach().clone()) for k, v in G.items()}


def make_opt(P, scale, cfg):
    lr = cfg["lr"]
    return torch.optim.Adam([
        {"params": [P["means"]], "lr": lr["means"] * scale},
        {"params": [P["quats"]], "lr": lr["quats"]},
        {"params": [P["log_scales"]], "lr": lr["scales"]},
        {"params": [P["opac_logit"]], "lr": lr["opacity"]},
        {"params": [P["sh"]], "lr": lr["sh"]}], eps=1e-15)


def gate_mask(kind, rho, u, gradacc, N, gen):
    k = max(1, int(rho * N))
    m = torch.zeros(N, dtype=torch.bool, device=u.device if u is not None else gradacc.device)
    if kind == "none" or rho >= 1.0:
        m[:] = True
    elif kind == "random":
        m[torch.randperm(N, generator=gen)[:k].to(m.device)] = True
    elif kind == "grad":
        m[torch.topk(gradacc, k).indices] = True
    elif kind == "unc":
        m[torch.topk(u, k).indices] = True
    return m


def split_prune(P, u, active, gradacc, cfg, gen):
    G = {k: v.detach() for k, v in P.items()}
    N = G["means"].shape[0]
    op = torch.sigmoid(G["opac_logit"])
    u_med = u.median()
    prune = (op < cfg["prune_opacity"]) & (u > u_med)
    act_u = u[active]
    thr_u = act_u.median() if act_u.numel() else u_med
    split = active & (gradacc > cfg["split_grad_thresh"]) & (u >= thr_u) & ~prune
    max_split = int(cfg["max_split_frac"] * N)
    if split.sum() > max_split:
        idx = torch.nonzero(split)[:, 0]
        keep = idx[torch.topk(gradacc[idx], max_split).indices]
        split = torch.zeros_like(split); split[keep] = True
    keep = ~(prune | split)
    newG = {k: v[keep] for k, v in G.items()}
    if split.any():
        s = torch.exp(G["log_scales"][split])
        Rm = quat_to_rotmat(G["quats"][split])
        kids = []
        for _ in range(2):
            off = torch.einsum("nij,nj->ni", Rm, s * torch.randn(s.shape, generator=gen).to(s.device))
            kids.append({"means": G["means"][split] + off, "quats": G["quats"][split],
                         "log_scales": G["log_scales"][split] - math.log(1.6),
                         "opac_logit": G["opac_logit"][split], "sh": G["sh"][split]})
        for kd in kids:
            newG = {k: torch.cat([newG[k], kd[k]], 0) for k in newG}
    return newG, int(split.sum()), int(prune.sum())


def evaluate(R, G, shd, vm, K, W, H, gt, lp):
    with torch.no_grad():
        img, _, _ = g_render(R, G, shd, vm, K, W, H)
        img = img.permute(0, 3, 1, 2).clamp(0, 1)
    return {"psnr": float(np.mean(psnr(img, gt))), "ssim": float(np.mean(ssim(img, gt))),
            "lpips": float(np.nanmean(lp(img, gt))) if lp else float("nan")}, img


def opt_state_mb(P):
    """Adam keeps two moment tensors per parameter: memory in MB for the parameters being optimised."""
    return 2 * sum(v.numel() for v in P.values()) * 4 / 2 ** 20


def run_method(R, cc, m, head, cfg, ctx_imgs, tgt_imgs, lp, seed):
    """Refinement with an optional active set. With cfg['sparse_opt'] the active Gaussians are separate leaf
    tensors (inactive ones are constants), so gradients and Adam states exist only for the active set. The
    updates are identical to zeroing the inactive gradients (Adam with zero gradient never moves a parameter)."""
    d = dev()
    gen = torch.Generator().manual_seed(seed)
    W, H, shd = cc["W"], cc["H"], cc["shd"]
    vm_c, K_c, vm_t, K_t = [cc[k].to(d) for k in ("vm_ctx", "K_ctx", "vm_tgt", "K_tgt")]
    G0 = g_to(cc["G"], d)
    ckpts = sorted(set([0] + [s for s in cfg["eval_steps"] if s <= m["steps"]] + [m["steps"]]))
    hist = []
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        mem0 = torch.cuda.memory_allocated()
    sync(); t0 = time.time()
    if m["steps"] == 0:
        r, img = evaluate(R, G0, shd, vm_t, K_t, W, H, tgt_imgs, lp)
        return [{**r, "step": 0, "time_s": 0.0, "n_gauss": G0["means"].shape[0]}], img
    P = make_params(G0)
    N = P["means"].shape[0]
    feats = cc["feats"].float().to(d)
    u = head(feats).detach() if head is not None else torch.rand(N, generator=gen).to(d)
    gradacc = torch.zeros(N, device=d); gradcnt = torch.zeros(N, device=d)
    active = None
    if m["gate"] != "grad":
        active = gate_mask(m["gate"], m["rho"], u, gradacc, N, gen)
    sparse = bool(cfg.get("sparse_opt", True)) and not m["densify"]
    base = idx = None                     # sparse mode: frozen full copy + active indices

    def to_sparse():
        nonlocal P, base, idx, opt
        idx = torch.nonzero(active)[:, 0]
        base = {k: v.detach().clone() for k, v in P.items()}
        old_grads = {k: (v.grad[idx].clone() if v.grad is not None else None) for k, v in P.items()}
        P = {k: nn.Parameter(base[k][idx].clone()) for k in base}
        for k, g in old_grads.items():
            P[k].grad = g
        opt = make_opt(P, cc["scale"], cfg)

    def full():
        if base is None:
            return P
        return {k: base[k].index_put((idx,), P[k]) for k in base}

    opt = None
    if sparse and active is not None and not bool(active.all()):
        to_sparse()
    else:
        opt = make_opt(P, cc["scale"], cfg)
    wmaps = None
    if m["weight"] and head is not None:
        with torch.no_grad():
            b = render_unc(R, G0, u, vm_c, K_c, W, H, head.bg() * head.temp)
            wmaps = 1 + cfg["unc_weight_alpha"] * b / b.mean(dim=(1, 2), keepdim=True)
    eval_time = 0.0
    nsplit = nprune = 0
    for step in range(m["steps"] + 1):
        if step in ckpts:
            sync(); te = time.time()
            Gf = {k: v.detach() for k, v in full().items()}
            r, img = evaluate(R, Gf, shd, vm_t, K_t, W, H, tgt_imgs, lp if step == m["steps"] else None)
            sync(); eval_time += time.time() - te
            hist.append({**r, "step": step, "time_s": time.time() - t0 - eval_time, "n_gauss": Gf["means"].shape[0]})
        if step == m["steps"]:
            break
        v = random.Random(seed * 100003 + step).randrange(vm_c.shape[0])
        out, _, meta = g_render(R, full(), shd, vm_c[v:v + 1], K_c[v:v + 1], W, H)
        if meta.get("means2d") is not None and meta["means2d"].requires_grad:
            meta["means2d"].retain_grad()
        pred = out[0].permute(2, 0, 1)
        l1 = (pred - ctx_imgs[v]).abs().mean(0)
        if wmaps is not None:
            l1 = l1 * wmaps[v]
        loss = (1 - cfg["ssim_lambda"]) * l1.mean() + cfg["ssim_lambda"] * ssim_loss_map(pred, ctx_imgs[v])
        opt.zero_grad(set_to_none=False)
        loss.backward()
        g2d = meta.get("means2d")
        if g2d is not None and g2d.grad is not None:
            gn = g2d.grad[0].norm(dim=-1) * 0.5 * max(W, H)
            gradacc += gn; gradcnt += (gn > 0).float()
        if m["gate"] == "grad" and active is None and step + 1 >= cfg["grad_warmup"]:
            active = gate_mask("grad", m["rho"], u, gradacc / gradcnt.clamp(min=1), N, gen)
            if sparse and not bool(active.all()):
                to_sparse()
        if active is None:              # warm-up of GRAD baseline: no updates yet
            continue
        if base is None and not bool(active.all()):
            for p in P.values():
                if p.grad is not None:
                    p.grad[~active] = 0
        opt.step()
        if m["densify"] and step > 0 and step % cfg["densify_every"] == 0 and step < m["steps"] - cfg["densify_every"] // 2:
            newG, ns, npn = split_prune(P, u, active, gradacc / gradcnt.clamp(min=1), cfg, gen)
            nsplit += ns; nprune += npn
            P = make_params(newG); opt = make_opt(P, cc["scale"], cfg)
            N = P["means"].shape[0]
            feats = compute_features(R, {k: v.detach() for k, v in P.items()}, shd, vm_c, K_c, W, H, ctx_imgs,
                                     **feat_kw(cfg))
            u = head(feats).detach() if head is not None else torch.rand(N, generator=gen).to(d)
            active = gate_mask(m["gate"], m["rho"], u, torch.zeros(N, device=d), N, gen)
            gradacc = torch.zeros(N, device=d); gradcnt = torch.zeros(N, device=d)
            if wmaps is not None:
                with torch.no_grad():
                    b = render_unc(R, {k: v.detach() for k, v in P.items()}, u, vm_c, K_c, W, H, head.bg() * head.temp)
                    wmaps = 1 + cfg["unc_weight_alpha"] * b / b.mean(dim=(1, 2), keepdim=True)
    hist[-1]["n_split"] = nsplit; hist[-1]["n_prune"] = nprune
    hist[-1]["opt_state_mb"] = opt_state_mb(P)
    hist[-1]["n_optimised"] = int(P["means"].shape[0])
    if torch.cuda.is_available():
        hist[-1]["peak_mem_gb"] = (torch.cuda.max_memory_allocated() - mem0) / 2 ** 30
    return hist, img


TAU_GRID = np.geomspace(1 / 8, 8, 49)


def sobel_mag(img):  # img [T,3,H,W] -> [T,H,W]
    g = img.mean(1, keepdim=True)
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=img.device)[None, None] / 8
    gx = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(g, (1, 1, 1, 1), mode="replicate"), kx.transpose(2, 3))
    return torch.sqrt(gx ** 2 + gy ** 2)[:, 0]


def uncertainty_eval(R, cc, heads, cfg, tgt_imgs):
    """AUSE / ECE / Spearman for our head variants and baselines on FF renders."""
    d = dev()
    W, H = cc["W"], cc["H"]
    G = g_to(cc["G"], d)
    vm, K = cc["vm_tgt"].to(d), cc["K_tgt"].to(d)
    e = cc["err_ff"].float().to(d)
    feats = cc["feats"].float().to(d)
    fr = cfg["ause_fracs"]
    ps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rows = []
    with torch.no_grad():
        cands = {}
        for name, h in heads.items():
            if h is None:
                continue
            braw = render_unc(R, G, h(feats, calibrated=False), vm, K, W, H, h.bg())
            cands[name] = (braw * h.temp, braw)
        for bname, ub in (("opacity (1-o)", 1 - torch.sigmoid(G["opac_logit"])),
                          ("view count 1/(n+1)", 1 / (feats[:, 0] * cc["vm_ctx"].shape[0] + 1)),
                          ("geo residual (raw)", feats[:, 5])):
            cands[bname] = (render_unc(R, G, ub, vm, K, W, H, ub.mean()), None)
        rt, alpha, _ = g_render(R, G, cc["shd"], vm, K, W, H)                   # FF render of the held-out views
        cover = (alpha / RENDER_ALPHA_THR[0]).clamp(0, 1)                         # same coverage rule as eq. (5)

        def with_cover(x):   # empty (uncovered) pixels get the 99th-percentile value of the map
            hi = torch.quantile(x.flatten()[torch.randperm(x.numel(), device=x.device)[:200000]], 0.99)
            return cover * x + (1 - cover) * hi
        edges = sobel_mag(rt.permute(0, 3, 1, 2).clamp(0, 1))
        cands["image edges (Sobel)"] = (edges, None)
        cands["image edges + coverage"] = (with_cover(edges), None)
        if cc.get("ens_std") is not None:
            ens = cc["ens_std"].float().to(d)
            cands["LOO ensemble std"] = (ens, None)
            cands["LOO ensemble + coverage"] = (with_cover(ens), None)
        cands["random"] = (torch.rand_like(e), None)
        for name, (b, braw) in cands.items():
            pc, oc = sparsification(e, b, fr)
            row = {"variant": name, "ause": ause(pc, oc, fr), "spearman": spearman(e, b), "curve_pred": pc,
                   "curve_oracle": oc}
            if braw is not None:
                cov_cal, ece_cal = laplace_calibration(e, b, ps)
                cov_raw, ece_raw = laplace_calibration(e, braw, ps)
                row.update({"ece_cal": ece_cal, "ece_raw": ece_raw, "cov_cal": cov_cal, "cov_raw": cov_raw,
                            "tau_global": float(heads[name].temp), "tau_opt": float((e / braw).mean()),
                            "cov_grid": [laplace_calibration(e, braw * t, ps)[0] for t in TAU_GRID]})
            rows.append(row)
    return rows, cands


def save_qual(cfg, c, imgs_dict):
    from PIL import Image
    qd = Path(cfg["out_dir"]) / "qual" / combo_key(c); qd.mkdir(parents=True, exist_ok=True)
    for k, v in imgs_dict.items():
        a = v.detach().float().cpu()
        if a.dim() == 3 and a.shape[0] == 3:
            a = a.permute(1, 2, 0)
        else:
            a = a.squeeze()
            a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        Image.fromarray((a.clamp(0, 1).numpy() * 255).astype(np.uint8)).save(qd / f"{k}.png")


def stage_refine(cfg, shard, nshards):
    combos = json.load(open(Path(cfg["out_dir"]) / "scenes.json"))[shard::nshards]
    R = make_renderer(cfg)
    d = dev()
    lp = LPIPSMetric()
    M, abl = method_table(cfg)
    res_path = Path(cfg["out_dir"]) / "results" / f"metrics_shard{shard}.jsonl"
    unc_path = Path(cfg["out_dir"]) / "results" / f"uncertainty_shard{shard}.jsonl"
    done = {(r["key"], r["method"], r["seed"]) for r in read_jsonl(res_path) if r.get("final")}
    udone = {r["key"] for r in read_jsonl(unc_path)}
    fold_of = {test: test for test, _ in folds(cfg)}
    qual_count = {}
    deadline = cfg.get("deadline_unix")
    for c in combos:
        if deadline and time.time() > deadline:
            print("[refine] deadline reached - stopping; run again (with the saved output) to continue", flush=True)
            break
        cc = load_cache(cfg, c)
        if cc is None:
            print(f"[refine] no cache for {combo_key(c)}, skipping"); continue
        key = combo_key(c)
        heads = {v: load_head(cfg, fold_of[c["dataset"]], v) for v in cfg["head_variants"]}
        ctx_imgs = load_images(c["ctx"], cfg["res"]).to(d)
        tgt_imgs = load_images(c["tgt"], cfg["res"]).to(d)
        if heads.get("all") is None:
            print(f"[refine] WARNING no uncertainty head for fold '{fold_of[c['dataset']]}' -> UG-Refine skipped for {key}")
        if key not in udone and heads.get("all") is not None:
            try:
                rows, cands = uncertainty_eval(R, cc, {"ours (calibrated)": heads.get("all"),
                                                       "ours geo-only": heads.get("geo"),
                                                       "ours photo-only": heads.get("pho")}, cfg, tgt_imgs)
                for r in rows:
                    append_jsonl(str(unc_path), {"key": key, "dataset": c["dataset"], "scene": c["scene"], "nv": c["nv"], **r})
            except Exception as ex:
                print(f"[refine] uncertainty eval FAILED {key}: {ex}"); traceback.print_exc()
        methods = dict(M)
        if c["nv"] in cfg["ablation_nviews"]:
            methods.update(abl)
        imgs_q = {}
        for mname, m in methods.items():
            if mname in M:
                seeds = cfg["seeds"]
            elif m["sweep"]:
                seeds = cfg.get("sweep_seeds", cfg["seeds"][:1])
            else:
                seeds = cfg.get("ablation_seeds", cfg["seeds"])
            if m["steps"] == 0:
                seeds = [0]
            for seed in seeds:
                if (key, mname, seed) in done:
                    continue
                if deadline and time.time() > deadline:
                    break
                seed_all(seed)
                head = heads.get(m["head"])
                if m["gate"] == "unc" and head is None:
                    print(f"[refine] missing head '{m['head']}' for {key}; run train_heads first"); continue
                try:
                    hist, img = run_method(R, cc, m, head if (m["gate"] == "unc" or m["weight"]) else None,
                                           cfg, ctx_imgs, tgt_imgs, lp, seed)
                except Exception as ex:
                    print(f"[refine] FAILED {key} {mname}: {ex}"); traceback.print_exc(); continue
                for i, h in enumerate(hist):
                    append_jsonl(str(res_path), {"key": key, "dataset": c["dataset"], "scene": c["scene"],
                                                 "nv": c["nv"], "method": mname, "seed": seed,
                                                 "final": i == len(hist) - 1, "rho": m["rho"], **h})
                f = hist[-1]
                print(f"[refine] {key:45s} {mname:18s} s{seed} PSNR={f['psnr']:.2f} SSIM={f['ssim']:.3f} "
                      f"LPIPS={f['lpips']:.3f} t={f['time_s']:.1f}s N={f['n_gauss']}", flush=True)
                if seed == 0 and mname in ("FF", "FULL", "UG-Refine"):
                    imgs_q[mname] = img[0]
        nq = qual_count.get(c["dataset"], 0)
        if c["nv"] == cfg["qual_nviews"] and nq < cfg["qual_per_dataset"] and len(imgs_q) == 3 and heads.get("all") is not None:
            with torch.no_grad():
                G = g_to(cc["G"], d)
                u = heads["all"](cc["feats"].float().to(d))
                b = render_unc(R, G, u, cc["vm_tgt"][:1].to(d), cc["K_tgt"][:1].to(d), cc["W"], cc["H"],
                               heads["all"].bg() * heads["all"].temp)
            save_qual(cfg, c, {"gt": tgt_imgs[0], "ff": imgs_q["FF"], "full": imgs_q["FULL"],
                               "ug": imgs_q["UG-Refine"], "uncertainty": b[0], "error_ff": cc["err_ff"][0].float()})
            qual_count[c["dataset"]] = nq + 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- revision: threshold sensitivity
def stage_sensitivity(cfg, shard, nshards):
    """Retrain the head (leave-one-dataset-out) with other thresholds in eqs. (2)-(5); report AUSE/Spearman."""
    settings = cfg.get("sens_settings", [])[shard::nshards]
    if not settings:
        return
    R = make_renderer(cfg); d = dev()
    combos = [c for c in json.load(open(Path(cfg["out_dir"]) / "scenes.json")) if c["nv"] in cfg.get("sens_nviews", [4])]
    outp = Path(cfg["out_dir"]) / "results" / f"sensitivity_shard{shard}.jsonl"
    done = {r["label"] for r in read_jsonl(outp)}
    fr = cfg["ause_fracs"]
    for st in settings:
        if st["label"] in done:
            continue
        t0 = time.time()
        kw = {"vis_thr": st.get("vis_thr", cfg.get("vis_thr", -0.05)), "front_thr": st.get("front_thr", cfg.get("front_thr", 0.05))}
        a_thr = st.get("alpha_thr", cfg.get("alpha_thr", 0.1))
        feats = {}
        for c in combos:
            cc = load_cache(cfg, c)
            if cc is None:
                continue
            ctx_imgs = load_images(c["ctx"], cfg["res"]).to(d)
            with torch.no_grad():
                feats[combo_key(c)] = compute_features(R, g_to(cc["G"], d), cc["shd"], cc["vm_ctx"].to(d), cc["K_ctx"].to(d),
                                                       cc["W"], cc["H"], ctx_imgs, **kw).float().cpu()
        cs = [c for c in combos if combo_key(c) in feats]
        for test_ds, train_ds in folds(cfg):
            train, val = head_pool(cfg, cs, test_ds, train_ds, feats_override=feats)
            if not train:
                continue
            head = train_head(R, train, val, FEAT_GROUPS["all"], cfg, d, alpha_thr=a_thr,
                              steps=cfg.get("sens_head_steps", cfg["head_steps"]))
            for c in cs:
                if c["dataset"] != test_ds:
                    continue
                cc = load_cache(cfg, c)
                with torch.no_grad():
                    G = g_to(cc["G"], d)
                    b = render_unc(R, G, head(feats[combo_key(c)].to(d), calibrated=False), cc["vm_tgt"].to(d),
                                   cc["K_tgt"].to(d), cc["W"], cc["H"], head.bg(), a_thr)
                    e = cc["err_ff"].float().to(d)
                    pc, oc = sparsification(e, b, fr)
                append_jsonl(str(outp), {"label": st["label"], **kw, "alpha_thr": a_thr, "key": combo_key(c),
                                         "dataset": c["dataset"], "ause": ause(pc, oc, fr), "spearman": spearman(e, b)})
        print(f"[sensitivity] {st['label']} done in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- revision: backbone check
class _NoAutocast:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __call__(self, f): return f


def stage_backbone_check(cfg, shard, nshards):
    """Feed-forward quality of the backbone under (i) float16 vs float32 and (ii) narrower camera baselines.
    Uses Protocol A (joint-run poses + pose refinement), like the main experiments."""
    jobs = []
    roots = {}
    for ds, dcfg in cfg["datasets"].items():
        roots[ds] = {name: frames for name, frames in find_scenes(dcfg["root"], dcfg.get("img_dirs", ["images"]))}
    bc = cfg.get("backbone_check", {})
    for ds, scene in bc.get("precision_scenes", []):
        for dt in ("float16", "float32"):
            jobs.append(("precision", dt, ds, scene, bc.get("precision_nv", 4), cfg["datasets"][ds].get("span_frac", 1.0)))
    for ds, spans in bc.get("spans", {}).items():
        for scene in roots.get(ds, {}):
            for sp in spans:
                jobs.append(("baseline", "float16", ds, scene, bc.get("span_nv", 8), sp))
    jobs = jobs[shard::nshards]
    outp = Path(cfg["out_dir"]) / "results" / f"backbone_check_shard{shard}.jsonl"
    done = {(r["test"], r["dtype"], r["dataset"], r["scene"], r["nv"], r["span"]) for r in read_jsonl(outp)}
    R = make_renderer(cfg); d = dev()
    conv_path = Path(cfg["out_dir"]) / "convention.json"
    conv = json.load(open(conv_path)) if conv_path.exists() else {}
    ccfg = dict(cfg, pose_mode="joint", eval_pose_refine=True)
    import contextlib
    orig = (torch.autocast, torch.amp.autocast, torch.cuda.amp.autocast)
    only = cfg.get("bb_only_dtype")          # the float32 jobs run in a separate process with a float32 copy of AnySplat
    for dt in ("float16", "float32"):
        if only and dt != only:
            continue
        todo = [j for j in jobs if j[1] == dt and j not in done]
        if not todo:
            continue
        if dt == "float32":
            torch.autocast = torch.amp.autocast = torch.cuda.amp.autocast = _NoAutocast
        backend = MockBackend(cfg) if cfg["backend"] == "mock" else AnySplatBackend(dict(cfg, amp_dtype=dt))
        for job in todo:
            test, _, ds, scene, nv, sp = job
            frames = roots[ds].get(scene)
            if frames is None:
                continue
            ctx, tgt = select_views(len(frames), nv, sp, cfg["n_targets"])
            c = {"dataset": ds, "scene": scene, "nv": nv, "scene_dir": str(Path(cfg["datasets"][ds]["root"]) / scene),
                 "ctx": [frames[i] for i in ctx], "tgt": [frames[i] for i in tgt], "ctx_idx": ctx, "tgt_idx": tgt}
            try:
                _, summ = cache_one(ccfg, backend, R, c, conv, d, ensemble=False)
            except Exception as ex:
                print(f"[backbone] FAILED {job}: {ex}"); traceback.print_exc(); continue
            row = {"test": test, "dtype": dt, "dataset": ds, "scene": scene, "nv": nv, "span": sp,
                   **{k: summ[k] for k in ("ctx_psnr", "tgt_psnr", "tgt_psnr_before_pose_refine", "align_rot_err_deg", "n_gauss")}}
            append_jsonl(str(outp), row)
            print(f"[backbone] {test:9s} {dt} {ds}/{scene} nv={nv} span={sp}: ctx {row['ctx_psnr']:.2f} tgt {row['tgt_psnr']:.2f}",
                  flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del backend
        torch.autocast, torch.amp.autocast, torch.cuda.amp.autocast = orig
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- stage: analyze (paper outputs)
def stage_analyze(cfg):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
    out = Path(cfg["out_dir"]); fig_dir = out / "paper" / "figures"; tab_dir = out / "paper" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True); tab_dir.mkdir(parents=True, exist_ok=True)
    rows = sum([read_jsonl(p) for p in glob.glob(str(out / "results" / "metrics_shard*.jsonl"))], [])
    urows = sum([read_jsonl(p) for p in glob.glob(str(out / "results" / "uncertainty_shard*.jsonl"))], [])
    summ = {}

    def save(fig, name):
        fig.savefig(fig_dir / f"{name}.pdf"); fig.savefig(fig_dir / f"{name}.png", dpi=300); plt.close(fig)

    def to_latex(t, name, caption):
        t.to_csv(tab_dir / f"{name}.csv")
        try:
            tex = t.to_latex(float_format="%.3f", caption=caption, label=f"tab:{name}", escape=True)
        except TypeError:
            tex = t.to_latex(float_format="%.3f", escape=True)
        (tab_dir / f"{name}.tex").write_text(tex)

    def wil(x):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if len(x) < 6 or np.allclose(x, 0):
            return float("nan")
        try:
            return float(wilcoxon(x).pvalue)
        except Exception:
            return float("nan")

    DS_NAME = {k: v.get("display", k) for k, v in cfg["datasets"].items()}
    COLORS = {"FF": "#878787", "FULL": "#378ADD", "RAND": "#BA7517", "GRAD": "#7F77DD", "UG-Refine": "#D85A30",
              "UG-Refine + SP": "#993C1D"}
    if rows:
        df = pd.DataFrame(rows)
        df = df.drop_duplicates(subset=["key", "method", "seed", "step"], keep="last")
        fin = df[df["final"]].copy()
        MAIN = [m for m in ["FF", "FULL", "RAND", "GRAD", "UG-Refine", "UG-Refine + SP"] if m in set(fin["method"])]
        REF = [m for m in MAIN if m != "FF"]
        base = df[(df["method"] == "FF")].groupby("key")["psnr"].mean()
        # ---- Table 1: per dataset, and macro (mean of the dataset means)
        num = [c for c in ["psnr", "ssim", "lpips", "time_s", "n_gauss", "peak_mem_gb", "opt_state_mb"] if c in fin]
        m = fin[fin["method"].isin(MAIN)].groupby(["dataset", "nv", "method", "scene"])[num].mean().reset_index()
        t1 = m.groupby(["dataset", "nv", "method"])[num].mean().reset_index()
        t1["method"] = pd.Categorical(t1["method"], MAIN, ordered=True)
        t1d = t1.copy(); t1d["dataset"] = t1d["dataset"].map(lambda x: DS_NAME.get(x, x))
        to_latex(t1d.sort_values(["dataset", "nv", "method"]).set_index(["dataset", "nv", "method"]),
                 "table1_main_results", "Held-out view quality per dataset (same 500-step budget).")
        mac = t1.groupby(["nv", "method"], observed=True)[num].mean()
        to_latex(mac, "table1_macro", "Mean of the three dataset means.")
        sd = fin[fin["method"].isin(MAIN)].groupby(["dataset", "nv", "method", "seed"])["psnr"].mean() \
            .groupby(["dataset", "nv", "method"]).std()
        sd.to_frame("psnr_std_over_seeds").to_csv(tab_dir / "table1_seed_std.csv")
        summ["max_seed_std_db"] = float(sd.max())
        # ---- paired per-configuration gains (seed-averaged)
        cur = df[df["method"].isin(REF)].groupby(["method", "step", "key"])["psnr"].mean().reset_index()
        cur["gain"] = cur["psnr"] - cur["key"].map(base)
        # ---- Fig: gain vs steps
        fig, ax = plt.subplots(figsize=(3.6, 2.5))
        for meth in REF:
            g = cur[cur["method"] == meth].groupby("step")["gain"].agg(["mean", "sem"]).reset_index()
            ax.plot(g["step"], g["mean"], marker="o", ms=3, lw=1.5, color=COLORS[meth], label=meth)
            ax.fill_between(g["step"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=COLORS[meth], alpha=0.15, lw=0)
        ax.axhline(0, color="#B3B3B3", lw=0.8, ls="--")
        ax.set_xlabel("refinement steps"); ax.set_ylabel("PSNR gain over FF (dB)"); ax.legend(frameon=False, fontsize=7)
        save(fig, "fig_steps")
        # ---- Table: gain at each budget + win rates + Wilcoxon tests
        t4m = cur.groupby(["method", "step"])["gain"].mean().unstack()
        t4s = cur.groupby(["method", "step"])["gain"].sem().unstack()
        t4 = (t4m.round(3).astype(str) + " +- " + t4s.round(3).astype(str)).reindex(REF)
        t4.columns = [f"{c} steps" for c in t4.columns]
        to_latex(t4, "table4_step_budget", "PSNR gain (dB) over FF at each budget, mean +- s.e.m. over configurations.")
        wide = cur.pivot_table(index=["key", "step"], columns="method", values="gain")
        nv_of = fin.drop_duplicates("key").set_index("key")["nv"]
        st_rows = []
        for a_, b_ in [("UG-Refine", "FULL"), ("UG-Refine", "GRAD"), ("UG-Refine", "RAND"), ("UG-Refine", "UG-Refine + SP"),
                       ("UG-Refine + SP", "FULL"), ("GRAD", "FULL")]:
            if not {a_, b_} <= set(wide.columns):
                continue
            for step in sorted(wide.index.get_level_values("step").unique()):
                if step == 0:
                    continue
                dd = (wide[a_] - wide[b_]).xs(step, level="step").dropna()
                for nvs in ["all"] + sorted(nv_of.unique().tolist()):
                    x = dd if nvs == "all" else dd[dd.index.map(nv_of) == nvs]
                    if not len(x):
                        continue
                    st_rows.append({"comparison": f"{a_} - {b_}", "step": step, "views": nvs, "n": len(x),
                                    "mean_diff_db": x.mean(), "win_rate": (x > 0).mean(), "wilcoxon_p": wil(x.values)})
        st = pd.DataFrame(st_rows)
        st.to_csv(tab_dir / "table_stats_refine.csv", index=False)
        # ---- rho sweep
        sw = fin[fin["method"].str.contains("rho=")].copy()
        if len(sw):
            sw["family"] = sw["method"].str.split(" ").str[0]
            mainpts = fin[fin["method"].isin(["UG-Refine", "RAND"]) & fin["nv"].isin(cfg["ablation_nviews"])].copy()
            mainpts["family"] = mainpts["method"].map({"UG-Refine": "UG", "RAND": "RAND"})
            sw = pd.concat([sw, mainpts], ignore_index=True)
            sw["gain"] = sw["psnr"] - sw["key"].map(base)
            extra = fin[fin["method"].isin(["FULL"]) & fin["nv"].isin(cfg["ablation_nviews"])]
            tr = sw.groupby(["family", "rho"])["gain"].agg(["mean", "sem", "count"])
            tr.to_csv(tab_dir / "table_rho_sweep.csv")
            fig, ax = plt.subplots(figsize=(3.4, 2.4))
            for fam, col in (("UG", COLORS["UG-Refine"]), ("RAND", COLORS["RAND"])):
                g = sw[sw["family"] == fam].groupby("rho")["gain"].agg(["mean", "sem"]).reset_index()
                ax.errorbar(g["rho"] * 100, g["mean"], yerr=g["sem"], marker="o", ms=3, capsize=2, color=col,
                            label="UG-Refine" if fam == "UG" else "random gating")
            if len(extra):
                ax.axhline((extra["psnr"] - extra["key"].map(base)).mean(), color=COLORS["FULL"], ls="--", lw=1,
                           label="FULL (100%)")
            rhos = sorted(sw["rho"].unique())
            ax.set_xscale("log"); ax.set_xticks([r * 100 for r in rhos]); ax.set_xticklabels([f"{r * 100:g}" for r in rhos])
            ax.minorticks_off(); ax.set_xlabel("active Gaussians ρ (%)"); ax.set_ylabel("PSNR gain over FF (dB)")
            ax.legend(frameon=False, fontsize=7)
            save(fig, "fig_rho_sweep")
        # ---- ablation (same seeds for every row)
        ab_names = ["FULL", "UG weight only", "UG gate only", "UG-Refine", "UG gate + SP", "UG-Refine + SP",
                    "UG (geo feats)", "UG (photo feats)"]
        ab = fin[fin["method"].isin(ab_names) & fin["nv"].isin(cfg["ablation_nviews"])]
        if len(ab):
            seeds_ok = set.intersection(*[set(ab[ab["method"] == n]["seed"]) for n in ab["method"].unique()])
            ab = ab[ab["seed"].isin(seeds_ok)]
            agg = {c: "mean" for c in ["psnr", "ssim", "lpips", "time_s"]}
            t2 = ab.groupby("method").agg(agg).reindex(ab_names).dropna(how="all")
            t2["n_seeds"] = len(seeds_ok)
            gk = ab.groupby(["method", "key"])["psnr"].mean().unstack(0)
            if "FULL" in gk:
                t2["diff_vs_FULL"] = [float((gk[n] - gk["FULL"]).mean()) if n in gk else np.nan for n in t2.index]
                t2["p_vs_FULL"] = [wil((gk[n] - gk["FULL"]).dropna().values) if n in gk and n != "FULL" else np.nan
                                   for n in t2.index]
            to_latex(t2, "table2_ablation", "Ablation at %s views (same seeds for every row)." % cfg["ablation_nviews"])
        # ---- memory / time
        mem_cols = [c for c in ["time_s", "peak_mem_gb", "opt_state_mb", "n_optimised", "n_gauss"] if c in fin]
        tm = fin[fin["method"].isin(REF)].groupby(["nv", "method"])[mem_cols].mean()
        to_latex(tm, "table_memory_time", "Refinement cost per scene on one T4 (500 steps).")
        # ---- per-dataset bar chart
        pdm = fin[fin["method"].isin(MAIN)].groupby(["dataset", "method"])["psnr"].mean().unstack()[MAIN]
        fig, ax = plt.subplots(figsize=(3.8, 2.4))
        x = np.arange(len(pdm.index)); w = 0.8 / len(pdm.columns)
        for i, meth in enumerate(pdm.columns):
            ax.bar(x + (i - (len(pdm.columns) - 1) / 2) * w, pdm[meth].values, w, color=COLORS[meth], label=meth)
        ax.set_xticks(x); ax.set_xticklabels([DS_NAME.get(v, v) for v in pdm.index])
        ax.set_ylabel("PSNR (dB)"); ax.set_ylim(max(0, np.nanmin(pdm.values) - 3), np.nanmax(pdm.values) + 1)
        ax.legend(frameon=False, fontsize=6, ncol=3)
        save(fig, "fig_psnr_by_dataset")
        # ---- per-configuration table (supplementary)
        pc_t = fin[fin["method"].isin(MAIN)].groupby(["dataset", "scene", "nv", "method"])["psnr"].mean().unstack()
        pc_t.to_csv(tab_dir / "tableS_per_config_psnr.csv")
        for meth in ("FULL", "RAND", "GRAD", "UG-Refine", "UG-Refine + SP"):
            if meth in set(cur["method"]):
                summ.setdefault("gain_by_steps", {})[meth] = {str(k): round(float(v), 4) for k, v in
                                                              cur[cur["method"] == meth].groupby("step")["gain"].mean().items()}
        # ---- qualitative grid
        qdirs = sorted(glob.glob(str(out / "qual" / "*")))
        if qdirs:
            from PIL import Image
            cols = [("gt", "ground truth"), ("ff", "FF (AnySplat)"), ("full", "FULL refine"), ("ug", "UG-Refine (ours)"),
                    ("uncertainty", "our uncertainty"), ("error_ff", "FF error")]
            fig, axs = plt.subplots(len(qdirs), len(cols), figsize=(1.25 * len(cols), 1.3 * len(qdirs)), squeeze=False)
            for i, qd in enumerate(qdirs):
                for j, (k, title) in enumerate(cols):
                    pth = Path(qd) / f"{k}.png"
                    ax = axs[i, j]; ax.axis("off")
                    if pth.exists():
                        im = np.asarray(Image.open(pth))
                        ax.imshow(im, cmap="magma" if im.ndim == 2 else None)
                    if i == 0:
                        ax.set_title(title, fontsize=6)
            save(fig, "fig_qualitative")
    # ---- uncertainty quality
    if urows:
        ud = pd.DataFrame(urows)
        ud["variant"] = ud["variant"].replace({"ours (calibrated)": "ours (all features)"})
        cols = [c for c in ["ause", "spearman", "ece_raw", "ece_cal"] if c in ud]
        t3 = ud.groupby("variant")[cols].mean().sort_values("ause")
        t3["n_configs"] = ud.groupby("variant")["key"].nunique()
        to_latex(t3, "table3_uncertainty", "Uncertainty quality on held-out views (all configurations).")
        if "LOO ensemble std" in set(ud["variant"]):
            ek = set(ud[ud["variant"] == "LOO ensemble std"]["key"])
            t3b = ud[ud["key"].isin(ek)].groupby("variant")[["ause", "spearman"]].mean().sort_values("ause")
            t3b["n_configs"] = len(ek)
            to_latex(t3b, "table3b_uncertainty_subset_ensemble", "Configurations where the ensemble exists (>= 3 views).")
        t3d = ud.pivot_table(index="variant", columns="dataset", values="ause", aggfunc="mean")
        t3d.to_csv(tab_dir / "table3c_ause_by_dataset.csv")
        t3n = ud.pivot_table(index="variant", columns="nv", values="ause", aggfunc="mean")
        t3n.to_csv(tab_dir / "table3d_ause_by_views.csv")
        ours = ud[ud["variant"] == "ours (all features)"].set_index("key")
        srows = []
        for vname in sorted(set(ud["variant"]) - {"ours (all features)"}):
            other = ud[ud["variant"] == vname].set_index("key")
            common = ours.index.intersection(other.index)
            if len(common):
                dlt = other.loc[common, "ause"] - ours.loc[common, "ause"]
                srows.append({"baseline": vname, "n": len(common), "ause_baseline": other.loc[common, "ause"].mean(),
                              "ause_ours": ours.loc[common, "ause"].mean(), "ours_better_rate": float((dlt > 0).mean()),
                              "wilcoxon_p": wil(dlt.values)})
        pd.DataFrame(srows).sort_values("ause_baseline").to_csv(tab_dir / "table_stats_uncertainty.csv", index=False)
        # ---- calibration: raw, global temperature (other datasets), in-domain leave-one-scene-out temperature
        cal = ud[ud["variant"] == "ours (all features)"].copy()
        if len(cal) and "cov_grid" in cal and cal["cov_grid"].notna().all():
            ps = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
            logg = np.log(TAU_GRID)
            ece_l, cov_l = [], []
            for _, r in cal.iterrows():
                oth = cal[(cal["dataset"] == r["dataset"]) & (cal["scene"] != r["scene"])]
                tau = float(np.exp(np.log(oth["tau_opt"]).mean())) if len(oth) else 1.0
                k = int(np.argmin(np.abs(logg - np.log(tau))))
                cv = np.array(r["cov_grid"][k]); cov_l.append(cv); ece_l.append(float(np.mean(np.abs(cv - ps))))
            cal["ece_loso"] = ece_l
            tc = pd.DataFrame({"ECE": [cal["ece_raw"].mean(), cal["ece_cal"].mean(), cal["ece_loso"].mean()]},
                              index=["raw head (no temperature)", "temperature from other datasets",
                                     "temperature from other scenes of the same dataset"])
            tc.loc[:, "n_configs"] = len(cal)
            to_latex(tc, "table_calibration", "Expected calibration error of the Laplace intervals.")
            tcd = cal.groupby("dataset")[["ece_raw", "ece_cal", "ece_loso"]].mean()
            tcd.to_csv(tab_dir / "table_calibration_by_dataset.csv")
            summ["ece"] = {"raw": float(cal["ece_raw"].mean()), "global": float(cal["ece_cal"].mean()),
                           "loso": float(cal["ece_loso"].mean())}
            fig, ax = plt.subplots(figsize=(2.7, 2.7))
            ax.plot([0, 1], [0, 1], ls="--", color="#878787", lw=1)
            ax.plot(ps, np.mean(np.stack(cal["cov_raw"].values), 0), marker="o", ms=3, color="#7F77DD", label="raw head")
            ax.plot(ps, np.mean(np.stack(cal["cov_cal"].values), 0), marker="o", ms=3, color="#D85A30",
                    label="τ from other datasets")
            ax.plot(ps, np.mean(np.stack(cov_l), 0), marker="o", ms=3, color="#1D9E75", label="τ from same dataset")
            ax.set_xlabel("expected coverage"); ax.set_ylabel("observed coverage"); ax.legend(frameon=False, fontsize=6)
            save(fig, "fig_reliability")
        # ---- sparsification curves
        fr = cfg["ause_fracs"]
        style = {"ours (all features)": ("#D85A30", "-", 2.0), "ours geo-only": ("#F0997B", "-", 1.2),
                 "ours photo-only": ("#993C1D", "-", 1.2), "LOO ensemble std": ("#E3A008", "-.", 1.2),
                 "LOO ensemble + coverage": ("#B07800", "-", 1.2), "image edges + coverage": ("#444444", "-", 1.2),
                 "image edges (Sobel)": ("#444444", "-.", 1.0), "opacity (1-o)": ("#7F77DD", "--", 1.0),
                 "view count 1/(n+1)": ("#1D9E75", "--", 1.0), "geo residual (raw)": ("#378ADD", "--", 1.0),
                 "random": ("#B3B3B3", ":", 1.0)}
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        orc = np.mean([np.array(r["curve_oracle"]) / r["curve_pred"][0] for r in urows], 0)
        for vname in [v for v in style if v in set(ud["variant"])]:
            grp = ud[ud["variant"] == vname]
            cv = np.mean([np.array(r) / r[0] for r in grp["curve_pred"]], 0)
            col, ls, lw = style[vname]
            ax.plot(np.array(fr) * 100, cv, lw=lw, ls=ls, color=col, label=vname)
        ax.plot(np.array(fr) * 100, orc, lw=1.2, ls="--", color="black", label="oracle")
        ax.set_xlabel("pixels removed (%)"); ax.set_ylabel("normalised mean error")
        ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        save(fig, "fig_sparsification")
        # per-configuration supplementary table of AUSE
        ud.pivot_table(index=["dataset", "scene", "nv"], columns="variant", values="ause").to_csv(tab_dir / "tableS_per_config_ause.csv")
        summ["ause"] = t3["ause"].round(4).to_dict()
    # ---- cache diagnostics (protocol)
    cs = read_jsonl(str(out / "results" / "cache_summary.jsonl"))
    if cs:
        cdf = pd.DataFrame(cs).drop_duplicates("key", keep="last")
        cdf["dataset"] = cdf["key"].str.split("__").str[0]
        cdf["nv"] = cdf["key"].str.extract(r"nv(\d+)$").astype(int)
        colsd = [c for c in ["ctx_psnr", "tgt_psnr", "tgt_psnr_before_pose_refine", "tgt_psnr_after_pose_refine",
                             "align_rot_err_deg", "ensemble_members", "time_s"] if c in cdf]
        cdf.groupby(["dataset", "nv"])[colsd].mean().to_csv(tab_dir / "table_protocol_diagnostics.csv")
        summ["protocol_mean_tgt_psnr"] = float(cdf["tgt_psnr"].mean())
    # ---- backbone check
    bb = sum([read_jsonl(p) for p in glob.glob(str(out / "results" / "backbone_check_shard*.jsonl"))], [])
    if bb:
        bdf = pd.DataFrame(bb)
        pr = bdf[bdf["test"] == "precision"]
        if len(pr):
            tp = pr.pivot_table(index=["dataset", "scene"], columns="dtype", values=["ctx_psnr", "tgt_psnr"])
            tp.loc[("mean", ""), :] = tp.mean()
            tp.to_csv(tab_dir / "table_backbone_precision.csv")
        bl = bdf[bdf["test"] == "baseline"]
        if len(bl):
            bl.groupby(["dataset", "span"])[["ctx_psnr", "tgt_psnr", "tgt_psnr_before_pose_refine", "align_rot_err_deg"]] \
              .agg(["mean", "count"]).to_csv(tab_dir / "table_backbone_baseline.csv")
    # ---- threshold sensitivity
    se = sum([read_jsonl(p) for p in glob.glob(str(out / "results" / "sensitivity_shard*.jsonl"))], [])
    if se:
        sdf = pd.DataFrame(se)
        ts = sdf.groupby(["label", "vis_thr", "front_thr", "alpha_thr"])[["ause", "spearman"]].mean().reset_index()
        ts["n_configs"] = sdf.groupby("label")["key"].nunique().reindex(ts["label"]).values
        ts.to_csv(tab_dir / "table_sensitivity.csv", index=False)
    (out / "paper").mkdir(exist_ok=True)
    (out / "paper" / "headline_numbers.json").write_text(json.dumps(summ, indent=2, default=float))
    print("[analyze] figures:", sorted(os.listdir(fig_dir)))
    print("[analyze] tables:", sorted(os.listdir(tab_dir)))


# ----------------------------------------------------------------------------- stage: real-world demo (own photos)
def find_images(d):
    return sorted([str(p) for p in Path(d).rglob("*") if p.suffix in IMG_EXT], key=lambda p: Path(p).name)


def find_head_file(cfg, dc):
    cands = [dc.get("head_path")] if dc.get("head_path") else []
    cands += sorted(glob.glob(str(Path(cfg["out_dir"]) / "heads" / "head_*_all.pt")))
    cands += sorted(glob.glob("/kaggle/input/**/heads/head_*_all.pt", recursive=True))
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def stage_demo(cfg):
    """Own photo sequence (no GT poses): split the path into segments, 4 context views each,
    in-between photos as held-out views. Produces fig9_realworld + table5_realworld."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dc = cfg["demo"]
    out = Path(cfg["out_dir"])
    frames = find_images(dc["dir"])
    if len(frames) < 10:
        print(f"[demo] only {len(frames)} photos found in {dc['dir']}"); return
    K = max(1, int(dc.get("segments", 3)))
    L = len(frames) // K
    combos = []
    for k in range(K):
        lo, hi = k * L, (len(frames) if k == K - 1 else (k + 1) * L)
        fr = frames[lo:hi]
        ctx, tgt = select_views(len(fr), dc.get("nv", 4), 1.0, dc.get("n_targets", 6))
        combos.append({"dataset": "demo", "scene": f"{dc.get('short', 'demo')}_part{k + 1}", "nv": dc.get("nv", 4),
                       "scene_dir": str(dc["dir"]), "ctx": [fr[i] for i in ctx], "tgt": [fr[i] for i in tgt],
                       "ctx_idx": [lo + i for i in ctx], "tgt_idx": [lo + i for i in tgt]})
    print(f"[demo] {len(frames)} photos -> {K} segments of ~{L}; context/targets per segment: "
          f"{[(len(c['ctx']), len(c['tgt'])) for c in combos]}")
    json.dump(combos, open(out / "demo_scenes.json", "w"), indent=1)
    dcfg = dict(cfg, cache_dir=str(out / "cache_demo"), scenes_file="demo_scenes.json")
    stage_cache(dcfg, 0, 1)
    hf = find_head_file(cfg, dc)
    if hf is None:
        print("[demo] no uncertainty head found (head_*_all.pt). Add the main run's output as notebook input."); return
    print(f"[demo] using uncertainty head {hf}")
    ck = torch.load(hf, map_location="cpu")
    head = UncHead(ck["idx"]); head.load_state_dict(ck["state"]); head = head.to(dev()).eval()
    R = make_renderer(cfg); d = dev(); lp = LPIPSMetric()
    M, _ = method_table(cfg)
    rows, urows, figrows = [], [], []
    for c in combos:
        cc = load_cache(dcfg, c)
        if cc is None:
            print(f"[demo] cache failed for {c['scene']}"); continue
        ctx_imgs = load_images(c["ctx"], cfg["res"]).to(d)
        tgt_imgs = load_images(c["tgt"], cfg["res"]).to(d)
        imgs = {}
        for mname in ("FF", "FULL", "UG-Refine"):
            seed_all(0)
            m = M[mname]
            hist, img = run_method(R, cc, m, head if (m["gate"] == "unc" or m["weight"]) else None, cfg, ctx_imgs,
                                   tgt_imgs, lp, 0)
            f = hist[-1]
            rows.append({"segment": c["scene"], "method": mname, "psnr": f["psnr"], "ssim": f["ssim"],
                         "lpips": f["lpips"], "time_s": f["time_s"], "n_gauss": f["n_gauss"],
                         "pose_align_rot_err_deg": cc.get("align", {}).get("align_rot_err_deg")})
            imgs[mname] = img
            print(f"[demo] {c['scene']:28s} {mname:10s} PSNR={f['psnr']:.2f} SSIM={f['ssim']:.3f} LPIPS={f['lpips']:.3f}")
        ur, _ = uncertainty_eval(R, cc, {"ours (calibrated)": head}, cfg, tgt_imgs)
        for r in ur:
            urows.append({"segment": c["scene"], "variant": r["variant"], "ause": r["ause"], "spearman": r["spearman"]})
        with torch.no_grad():
            G = g_to(cc["G"], d)
            u = head(cc["feats"].float().to(d))
            b = render_unc(R, G, u, cc["vm_tgt"].to(d), cc["K_tgt"].to(d), cc["W"], cc["H"], head.bg() * head.temp)
        e = cc["err_ff"].float()
        j = int(torch.argsort(e.mean(dim=(1, 2)))[e.shape[0] // 2])          # median-difficulty target view
        figrows.append({"name": c["scene"], "ctx": ctx_imgs.cpu(), "gt": tgt_imgs[j].cpu(),
                        "FF": imgs["FF"][j].cpu(), "FULL": imgs["FULL"][j].cpu(), "UG": imgs["UG-Refine"][j].cpu(),
                        "unc": b[j].cpu(), "err": e[j]})
    if not rows:
        return
    import pandas as pd
    tab = out / "paper" / "tables"; figd = out / "paper" / "figures"
    tab.mkdir(parents=True, exist_ok=True); figd.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    t5 = df.pivot_table(index="segment", columns="method", values=["psnr", "ssim", "lpips"]).round(3)
    t5.loc["mean"] = t5.mean()
    t5.to_csv(tab / "table5_realworld.csv")
    try:
        (tab / "table5_realworld.tex").write_text(t5.to_latex(float_format="%.3f",
            caption=f"Real-world capture ({dc.get('name', 'own photos')}): held-out view quality.", label="tab:realworld"))
    except TypeError:
        (tab / "table5_realworld.tex").write_text(t5.to_latex(float_format="%.3f"))
    ud = pd.DataFrame(urows)
    ud.groupby("variant")[["ause", "spearman"]].mean().sort_values("ause").round(3).to_csv(tab / "table5b_realworld_uncertainty.csv")
    # ---- figure: one row per segment
    def show(ax, x, cmap=None):
        a = x.float()
        if a.dim() == 3:
            ax.imshow(a.permute(1, 2, 0).clamp(0, 1).numpy())
        else:
            ax.imshow(((a - a.min()) / (a.max() - a.min() + 1e-8)).numpy(), cmap=cmap)
        ax.axis("off")
    cols = ["context views (4)", "held-out photo", "FF (AnySplat)", "FULL refine", "UG-Refine (ours)", "our uncertainty", "FF error"]
    fig, axs = plt.subplots(len(figrows), len(cols), figsize=(1.45 * len(cols), 1.55 * len(figrows)), squeeze=False)
    for i, r in enumerate(figrows):
        strip = torch.cat([F.interpolate(r["ctx"], scale_factor=0.5, mode="area")[k] for k in range(r["ctx"].shape[0])], 2)
        grid = torch.cat([torch.cat([strip[:, :, : strip.shape[2] // 2]], 2), torch.cat([strip[:, :, strip.shape[2] // 2:]], 2)], 1) \
            if r["ctx"].shape[0] == 4 else strip
        show(axs[i, 0], grid); show(axs[i, 1], r["gt"]); show(axs[i, 2], r["FF"]); show(axs[i, 3], r["FULL"])
        show(axs[i, 4], r["UG"]); show(axs[i, 5], r["unc"], "magma"); show(axs[i, 6], r["err"], "magma")
        axs[i, 0].text(-0.08, 0.5, r["name"].split("_")[-1], transform=axs[i, 0].transAxes, rotation=90,
                       va="center", ha="right", fontsize=6)
    for j, t in enumerate(cols):
        axs[0, j].set_title(t, fontsize=6)
    fig.savefig(figd / "fig9_realworld.pdf", bbox_inches="tight"); fig.savefig(figd / "fig9_realworld.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(t5.to_string())
    print(ud.groupby("variant")[["ause", "spearman"]].mean().sort_values("ause").round(3).to_string())


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "sanity", "cache", "train_heads", "refine", "analyze", "demo", "mockdata",
                                      "sensitivity", "backbone_check"])
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    RENDER_ALPHA_THR[0] = cfg.get("alpha_thr", 0.1)
    seed_all(0)
    if a.stage == "mockdata":
        for ds, dc in cfg["datasets"].items():
            make_mock_dataset(dc["root"], res=cfg["res"])
    elif a.stage == "prepare":
        stage_prepare(cfg)
    elif a.stage == "sanity":
        stage_sanity(cfg)
    elif a.stage == "cache":
        stage_cache(cfg, a.shard, a.nshards)
    elif a.stage == "train_heads":
        stage_train_heads(cfg)
    elif a.stage == "refine":
        stage_refine(cfg, a.shard, a.nshards)
    elif a.stage == "analyze":
        stage_analyze(cfg)
    elif a.stage == "demo":
        stage_demo(cfg)
    elif a.stage == "sensitivity":
        stage_sensitivity(cfg, a.shard, a.nshards)
    elif a.stage == "backbone_check":
        stage_backbone_check(cfg, a.shard, a.nshards)
