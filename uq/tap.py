from dataclasses import dataclass
from functools import cached_property
import numpy as np


@dataclass
class Internals:
    Z: np.ndarray
    B: np.ndarray
    attn: np.ndarray
    gate: np.ndarray
    peaks: np.ndarray
    peak_vals: np.ndarray
    k_star: float
    m_star: float

    @cached_property
    def Delta(self): return self.Z - self.B

    @cached_property
    def H(self): return 1.0 / (1.0 + np.exp(-np.clip(self.Z, -40.0, 40.0)))


def _find(root, names):
    import torch.nn as nn
    for name in names:
        cur, ok = root, True
        for part in name.split("."):
            if not hasattr(cur, part):
                ok = False
                break
            cur = getattr(cur, part)
        if ok and isinstance(cur, nn.Module):
            return cur
    return None


def _topk_peaks(prob, ksize, k):
    import torch
    import torch.nn.functional as F
    pad = ksize // 2
    mask = prob == F.max_pool2d(prob, ksize, stride=1, padding=pad)
    mask[..., :pad, :] = False; mask[..., -pad:, :] = False
    mask[..., :, :pad] = False; mask[..., :, -pad:] = False
    masked = torch.where(mask, prob, torch.full_like(prob, -1.0))
    B, C, H, W = prob.shape
    flat = masked.reshape(B, C, -1)
    vals, idx = flat.topk(min(k, flat.shape[-1]), dim=-1)
    coords = torch.stack([(idx % W).float(), (idx // W).float()], dim=-1)
    return coords, vals.clamp_min(0.0)


class ModelTap:
    def __init__(self, model, cfg):
        self.model, self.cfg, self.buf, self._handles = model.eval(), cfg, {}, []
        self.mdd = _find(model, ["mdd", "mdd_module", "motion"])
        self.head = _find(model, ["head", "decode_head"])
        if self.head is None:
            raise RuntimeError("не найдена голова декодера")
        self.sig = _find(self.head, ["final_sigmoid", "sigmoid", "act"])
        self.fusion = _find(self.head, ["fusion_layer", "fusion"])
        self.k_star = self.m_star = float("nan")

        def save(key):
            def hook(mod, inp, out): self.buf[key] = out.detach()
            return hook

        if self.mdd is not None:
            self._handles.append(self.mdd.register_forward_hook(save("attn")))
        if self.fusion is not None:
            self._handles.append(self.fusion.register_forward_hook(save("B")))
        if self.sig is not None:
            self._handles.append(self.sig.register_forward_pre_hook(
                lambda mod, inp: self.buf.__setitem__("Z", inp[0].detach())))
        self._read_motion_params()

    def _read_motion_params(self):
        if self.mdd is None:
            return
        a, b = getattr(self.mdd, "a", None), getattr(self.mdd, "b", None)
        if a is None or b is None:
            for n, p in self.mdd.named_parameters():
                a = p if n.endswith("a") else a
                b = p if n.endswith("b") else b
        if a is None or b is None:
            return
        self.k_star = 5.0 / (0.45 * abs(np.tanh(float(a.detach().cpu()))) + 1e-6)
        self.m_star = 0.6 * np.tanh(float(b.detach().cpu()))

    def __call__(self, x):
        import torch
        with torch.no_grad():
            self.buf.clear()
            out = self.model(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if "Z" in self.buf:
                Z = self.buf["Z"]
            else:
                pr = out.clamp(1e-6, 1 - 1e-6)
                Z = torch.log(pr / (1 - pr))
            B = self.buf.get("B", Z)
            attn = self.buf.get("attn")
            if attn is None:
                attn = torch.zeros(Z.shape[0], 4, Z.shape[2], Z.shape[3], device=Z.device)
            coords, vals = _topk_peaks(torch.sigmoid(Z), self.cfg.data.peak_ksize,
                                       self.cfg.data.n_top_peaks)
            Zn, Bn, An = (t.float().cpu().numpy() for t in (Z, B, attn))
            cn, vn = coords.cpu().numpy(), vals.cpu().numpy()
            res = []
            for i in range(Z.shape[0]):
                gate = np.ones_like(Zn[i])
                gate[1], gate[2] = An[i, 0], An[i, 2]
                res.append(Internals(Zn[i], Bn[i], An[i], gate, cn[i], vn[i],
                                     self.k_star, self.m_star))
            return res

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []