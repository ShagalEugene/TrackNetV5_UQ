import numpy as np
from .geometry import Regions, normalize_det, assemble, mahalanobis
from .features import source_shapes
from .scales import build_scale, resolve_columns, fit_shape_weights, ScaleModel
from . import conformal as cp


def centers_of(df, cfg):
    sx, sy = df.sx.to_numpy(float), df.sy.to_numpy(float)
    kind = cfg.center.kind
    if kind == "centroid":
        X, Y = df.cx.to_numpy(float) * sx, df.cy.to_numpy(float) * sy
    elif kind == "wcentroid":
        X, Y = df.wcx.to_numpy(float) * sx, df.wcy.to_numpy(float) * sy
    elif kind == "argmax":
        X, Y = df.argmax_x.to_numpy(float), df.argmax_y.to_numpy(float)
    else:
        X, Y = df.pred_x.to_numpy(float), df.pred_y.to_numpy(float)
    bad = ~(np.isfinite(X) & np.isfinite(Y))
    if bad.any():
        sub = cfg.center.fallback == "subpix"
        fx = df.pred_x.to_numpy(float) if sub else df.argmax_x.to_numpy(float)
        fy = df.pred_y.to_numpy(float) if sub else df.argmax_y.to_numpy(float)
        X[bad], Y[bad] = fx[bad], fy[bad]
    return np.stack([X, Y], 1), bad


def weights_of(cfg):
    w = np.asarray(cfg.shape.weights, float)
    return w / max(w.sum(), 1e-12)


def shape_of(df, cfg, weights):
    if cfg.shape.kind == "iso":
        return np.tile(np.eye(2), (len(df), 1, 1))
    S = source_shapes(df)
    if cfg.shape.kind in ("curv", "blob", "mdd"):
        return normalize_det(S[{"curv": 0, "blob": 1, "mdd": 2}[cfg.shape.kind]])
    return normalize_det(np.tensordot(weights, S, axes=(0, 0)))


def target_col(cfg):
    return "r" if cfg.scale.target == "radial" else "err"


def visible(df, cfg):
    d = df[df.vis == 1].copy().reset_index(drop=True)
    C, fb = centers_of(d, cfg)
    G = d[["gt_x", "gt_y"]].to_numpy(float)
    d["cx_used"], d["cy_used"] = C[:, 0], C[:, 1]
    d["center_fallback"] = fb.astype(int)
    d["err"] = np.hypot(*(C - G).T)
    d["r"] = mahalanobis(G, C, shape_of(d, cfg, weights_of(cfg)))
    return d


def build_regions(cfg, fit, cal, tst, alpha=None, seed=0, cols=None):
    alpha = float(cfg.calib.alpha if alpha is None else alpha)
    info = dict(alpha=alpha, calib=cfg.calib.kind, shape=cfg.shape.kind, scale=cfg.scale.kind,
                center=cfg.center.kind, n_fit=len(fit), n_cal=len(cal), n_test=len(tst))
    Ct, _ = centers_of(tst, cfg)
    Gt = tst[["gt_x", "gt_y"]].to_numpy(float)
    if cfg._fixed_radius:
        r = np.full(len(tst), float(cfg.eval.fixed_radius_px))
        return Regions(Ct, np.eye(2), r, dict(info, kind="fixed")), info

    Cf, _ = centers_of(fit, cfg)
    Cc, _ = centers_of(cal, cfg)
    Gf = fit[["gt_x", "gt_y"]].to_numpy(float)
    Gc = cal[["gt_x", "gt_y"]].to_numpy(float)
    cols = resolve_columns(cfg.scale.features, set(fit.columns)) if cols is None else list(cols)
    info["n_features"] = len(cols)
    tgt = target_col(cfg)
    w = weights_of(cfg)
    if cfg.shape.kind == "mix" and cfg.shape.optimize:
        prov = build_scale(cfg.scale, cols, seed).fit(fit, fit[tgt].to_numpy(float))
        w, wi = fit_shape_weights(source_shapes(fit), Cf, Gf, prov.predict(fit),
                                  cfg.shape.opt_l2, weights_of(cfg))
        info["weights"] = np.round(w, 4).tolist()
        info["weight_fit_nit"] = wi["nit"]
    shape_f = shape_of(fit, cfg, w)
    shape_c = shape_of(cal, cfg, w)
    shape_t = shape_of(tst, cfg, w)

    if cfg.calib.kind == "cqr":
        q_level = float(1.0 - alpha if cfg.calib.cqr_quantile is None else cfg.calib.cqr_quantile)
        base_f = mahalanobis(Gf, Cf, shape_f)
        base_c = mahalanobis(Gc, Cc, shape_c)
        qm = ScaleModel(cols, cfg.scale, seed=seed, mode="quantile",
                        quantile=q_level).fit(fit, base_f)
        hi_c, hi_t = qm.predict(cal), qm.predict(tst)
        delta = cp.cqr_calibration(base_c, hi_c, alpha)
        info["cqr_quantile"] = q_level
        info["cqr_shift"] = float(delta)
        return Regions(Ct, shape_t, hi_t + delta, info), info

    sm = build_scale(cfg.scale, cols, seed).fit(fit, fit[tgt].to_numpy(float))
    sig_c = assemble(shape_c, sm.predict(cal))
    sig_t = assemble(shape_t, sm.predict(tst))
    if cfg.calib.kind == "none":
        return Regions(Ct, sig_t, np.full(len(tst), cp.chi2_radius(alpha)),
                       dict(info, kind="chi2")), info

    sc = mahalanobis(Gc, Cc, sig_c)
    st = mahalanobis(Gt, Ct, sig_t)
    if cfg.calib.kind == "weighted":
        weights = cp.covariate_shift_weights(cal[cols].to_numpy(float),
                                             tst[cols].to_numpy(float), cfg.calib.clip_q, seed)
        bank = cp.ScoreBank(sc, weights)
        info["n_eff"] = cp.n_eff(weights)
        return Regions(Ct, sig_t, np.full(len(tst), bank.quantile(alpha)), info), info
    bank = cp.ScoreBank(sc)
    if cfg.calib.kind == "aci":
        r, alphas, errs = cp.aci_radii(bank, st, alpha, cfg.calib.gamma)
        info.update(alpha_first=float(alphas[0]), alpha_last=float(alphas[-1]),
                    aci_miss_rate=float(errs.mean()))
        return Regions(Ct, sig_t, r, info), info
    if cfg.calib.kind == "mondrian":
        edges = cp.strata_edges(cal, cfg.calib.strata, cfg.calib.n_bins)
        gc, gt = cp.assign_strata(cal, edges), cp.assign_strata(tst, edges)
        banks = cp.mondrian_banks(sc, gc, cfg.calib.min_stratum)
        r = np.array([banks.get(str(g), banks["*"]).quantile(alpha) for g in gt])
        info["n_strata"] = len(banks) - 1
        return Regions(Ct, sig_t, r, info), info
    q = bank.quantile(alpha)
    info["q"] = float(q)
    return Regions(Ct, sig_t, np.full(len(tst), q), info), info