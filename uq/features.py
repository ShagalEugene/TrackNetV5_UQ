import numpy as np
from scipy import ndimage as ndi
from .geometry import to_original, normalize_det, regularize_eigh, aniso_shape

EPS = 1e-8
BLOB_KEYS = ("detected", "n_blobs", "blob_area", "area_ratio", "blob_r", "blob_ecc",
             "blob_ang", "blob_peak", "blob_peak2", "cx", "cy", "wcx", "wcy",
             "blob_cxx", "blob_cyy", "blob_cxy")


def _clip(v, lo, hi): return max(lo, min(hi, v))


def _win(a, i, j, R):
    H, W = a.shape
    return a[max(0, i - R):min(H, i + R + 1), max(0, j - R):min(W, j + R + 1)]


def _components(mask):
    lab, _ = ndi.label(mask, np.ones((3, 3), bool))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        sub = lab[sl] == i
        if not sub.any():
            continue
        yy, xx = np.mgrid[sl[0].start:sl[0].stop, sl[1].start:sl[1].stop]
        x, y = xx[sub].astype(float), yy[sub].astype(float)
        dx, dy = x - x.mean(), y - y.mean()
        full = np.zeros(mask.shape, bool); full[sl] = sub
        out.append(dict(area=float(sub.sum()), cx=float(x.mean()), cy=float(y.mean()),
                        cxx=float((dx * dx).mean()), cyy=float((dy * dy).mean()),
                        cxy=float((dx * dy).mean()), mask=full))
    return out


def blob_stats(prob, thr=127):
    out = {k: np.nan for k in BLOB_KEYS}
    out.update(detected=0, n_blobs=0, blob_area=0.0, blob_r=0.0, blob_peak=0.0)
    comps = _components((prob * 255.0).astype(np.uint8) > thr)
    out["n_blobs"] = len(comps)
    if not comps:
        return out
    comps.sort(key=lambda c: c["area"], reverse=True)
    c0 = comps[0]
    out.update(blob_area=c0["area"], blob_r=float(np.sqrt(c0["area"] / np.pi)),
               cx=c0["cx"], cy=c0["cy"], detected=1,
               blob_cxx=c0["cxx"], blob_cyy=c0["cyy"], blob_cxy=c0["cxy"])
    sel = c0["mask"]
    out["blob_peak"] = float(prob[sel].max())
    if len(comps) > 1:
        c1 = comps[1]
        out.update(area_ratio=c0["area"] / (c1["area"] + 1e-9),
                   blob_peak2=float(prob[c1["mask"]].max()))
    ev, V = np.linalg.eigh(np.array([[c0["cxx"], c0["cxy"]], [c0["cxy"], c0["cyy"]]]))
    if ev.min() > 1e-9:
        out["blob_ecc"] = float(np.sqrt(ev.max() / ev.min()))
        out["blob_ang"] = float(np.degrees(np.arctan2(V[1, 1], V[0, 1])))
    ww = prob * sel
    s = float(ww.sum())
    if s > 1e-9:
        yy, xx = np.mgrid[0:prob.shape[0], 0:prob.shape[1]]
        out["wcx"] = float((xx * ww).sum() / s)
        out["wcy"] = float((yy * ww).sum() / s)
    return out


def subpixel_peak(Z, cx, cy):
    H, W = Z.shape
    j, i = _clip(int(round(cx)), 0, W - 1), _clip(int(round(cy)), 0, H - 1)
    dx = dy = 0.0
    ok = True
    if 1 <= j <= W - 2:
        fm, f0, fp = Z[i, j - 1], Z[i, j], Z[i, j + 1]
        den = fm - 2 * f0 + fp
        dx = _clip(0.5 * (fm - fp) / den, -0.5, 0.5) if den < -EPS else 0.0
        ok &= den < -EPS
    else:
        ok = False
    if 1 <= i <= H - 2:
        fm, f0, fp = Z[i - 1, j], Z[i, j], Z[i + 1, j]
        den = fm - 2 * f0 + fp
        dy = _clip(0.5 * (fm - fp) / den, -0.5, 0.5) if den < -EPS else 0.0
        ok &= den < -EPS
    else:
        ok = False
    return j + dx, i + dy, int(ok)


def curvature_shape(Z, i, j, cfg, sx, sy):
    info = dict(curv_tr=np.nan, curv_det=np.nan, curv_cond=np.nan,
                curv_aniso=np.nan, curv_ok=0)
    H, W = Z.shape
    if not (1 <= i <= H - 2 and 1 <= j <= W - 2):
        return np.eye(2), info
    c = Z[i, j]
    zxx = Z[i, j - 1] - 2 * c + Z[i, j + 1]
    zyy = Z[i - 1, j] - 2 * c + Z[i + 1, j]
    zxy = (Z[i + 1, j + 1] - Z[i + 1, j - 1] - Z[i - 1, j + 1] + Z[i - 1, j - 1]) / 4.0
    A = np.array([[-zxx, -zxy], [-zxy, -zyy]], float)
    inv, cond = regularize_eigh(A, cfg.eig_floor, cfg.cond_max)
    if inv is None:
        return np.eye(2), info
    info.update(curv_tr=float(np.trace(A)), curv_det=float(np.linalg.det(A)),
                curv_cond=cond, curv_aniso=float(np.sqrt(max(cond, 1.0))), curv_ok=1)
    return to_original(inv, sx, sy), info


def motion_direction(attn, slot, i, j, R, k_star, m_star):
    ch = (0, 1) if slot in (0, 1) else (2, 3)
    Ap, Am = _win(attn[ch[0]], i, j, R), _win(attn[ch[1]], i, j, R)
    base = 1.0 / (1.0 + np.exp(k_star * m_star)) if np.isfinite(k_star) else 0.0
    wp, wm = np.maximum(Ap - base, 0.0), np.maximum(Am - base, 0.0)
    sp, sm = float(wp.sum()), float(wm.sum())
    mu = float(wp.mean() + wm.mean()) if wp.size else 0.0
    if sp < 1e-6 or sm < 1e-6:
        return np.array([1.0, 0.0]), mu, 0.0, 0.0
    yy, xx = np.mgrid[0:Ap.shape[0], 0:Ap.shape[1]]
    cp = np.array([(xx * wp).sum() / sp, (yy * wp).sum() / sp])
    cm = np.array([(xx * wm).sum() / sm, (yy * wm).sum() / sm])
    u = cp - cm
    n = float(np.linalg.norm(u))
    if n < 1e-6:
        return np.array([1.0, 0.0]), mu, 0.0, 0.0
    return u / n, mu, n, float(min(sp, sm) / max(sp, sm, EPS))


def blob_shape(bl, sx, sy):
    C = np.array([[bl["blob_cxx"], bl["blob_cxy"]], [bl["blob_cxy"], bl["blob_cyy"]]], float)
    return to_original(normalize_det(C), sx, sy) if np.isfinite(C).all() else np.eye(2)


def slot_features(it, slot, meta, cfg):
    Z, B, D, H = it.Z[slot], it.B[slot], it.Delta[slot], it.H[slot]
    sx, sy = meta["sx"], meta["sy"]
    px, py = float(it.peaks[slot, 0, 0]), float(it.peaks[slot, 0, 1])
    fx, fy, ok = subpixel_peak(Z, px, py)
    j, i = int(round(px)), int(round(py))
    R, scfg = cfg.data.win_radius, cfg.shape
    S_curv, curv_info = curvature_shape(Z, i, j, scfg, sx, sy)
    u, mu, unorm, bal = motion_direction(it.attn, slot, i, j, R, it.k_star, it.m_star)
    rho = _clip(1.0 + scfg.kappa * mu, 1.0, scfg.rho_max)
    S_mdd = to_original(aniso_shape(u, rho), sx, sy)
    bl = blob_stats(H, cfg.center.threshold)
    S_blob = blob_shape(bl, sx, sy)
    d_off, b_off = float(np.median(D)), float(np.median(B))
    Dg, Bg = D - d_off, B - b_off
    Zp, Bp, Dp, Hp = (_win(a, i, j, R) for a in (Z, Bg, Dg, H))
    nb, nd = float(np.linalg.norm(Bp)), float(np.linalg.norm(Dp))
    bi, bj = np.unravel_index(int(np.argmax(Bp)), Bp.shape)
    zi, zj = np.unravel_index(int(np.argmax(Zp)), Zp.shape)
    s_mean = float(np.mean([sx, sy]))
    tot = float(Hp.sum()) + EPS
    pr = Hp / tot
    ent = float(-(pr * np.log(pr + EPS)).sum() / np.log(max(Hp.size, 2)))
    mass_top = float(np.sort(Hp.ravel())[-max(1, Hp.size // 20):].sum() / tot)
    v = it.peak_vals[slot]
    has2 = len(v) > 1 and v[1] > EPS
    dloc, bloc = float(Dg[i, j]), float(Bg[i, j])
    f = dict(
        pred_x=fx * sx, pred_y=fy * sy, argmax_x=px * sx, argmax_y=py * sy,
        subpix_dx=fx - px, subpix_dy=fy - py, subpix_ok=ok,
        peak_prob=float(v[0]), peak_logit=float(Z[i, j]), maxprob=float(H.max()),
        hm_entropy=ent, hm_mass_top=mass_top,
        top12_ratio=float(v[0] / v[1]) if has2 else np.nan,
        n_modes=int((v > 0.5 * max(v[0], EPS)).sum()),
        second_dist=float(np.hypot(it.peaks[slot, 1, 0] - px,
                                   it.peaks[slot, 1, 1] - py)) * s_mean if has2 else np.nan,
        mdd_mu=mu, mdd_unorm=unorm, mdd_bal=bal, mdd_rho=rho,
        mdd_ux=float(u[0]), mdd_uy=float(u[1]),
        gate_at_peak=float(it.gate[slot, i, j]),
        gate_mean=float(_win(it.gate[slot], i, j, R).mean()),
        res_r=nd / (nb + EPS), res_shift=float(np.hypot(bj - zj, bi - zi)) * s_mean,
        res_share=abs(dloc) / (abs(bloc) + abs(dloc) + EPS),
        delta_abs=abs(dloc), draft_abs=abs(bloc), delta_offset=d_off)
    for tag, S in (("curv", S_curv), ("blob", S_blob), ("mdd", S_mdd)):
        f[f"S_{tag}_xx"], f[f"S_{tag}_yy"], f[f"S_{tag}_xy"] = \
            float(S[0, 0]), float(S[1, 1]), float(S[0, 1])
    f.update(curv_info); f.update(bl)
    if bl["detected"]:
        dxc, dyc = bl["cx"] - fx, bl["cy"] - fy
        f["cent_lag_net"] = float(np.hypot(dxc, dyc))
        f["cent_lag_par"] = float(dxc * u[0] + dyc * u[1])
        f["cent_lag_perp"] = float(-dxc * u[1] + dyc * u[0])
        f["cent_vs_wcent"] = float(np.hypot(bl["cx"] - bl["wcx"], bl["cy"] - bl["wcy"]))
    else:
        for k in ("cent_lag_net", "cent_lag_par", "cent_lag_perp", "cent_vs_wcent"):
            f[k] = np.nan
    return f


def source_shapes(df):
    out = np.empty((3, len(df), 2, 2), float)
    for a, tag in enumerate(("curv", "blob", "mdd")):
        out[a, :, 0, 0] = df[f"S_{tag}_xx"].to_numpy(float)
        out[a, :, 1, 1] = df[f"S_{tag}_yy"].to_numpy(float)
        out[a, :, 0, 1] = out[a, :, 1, 0] = df[f"S_{tag}_xy"].to_numpy(float)
    out[~np.isfinite(out).all(axis=(2, 3))] = np.eye(2)
    return out