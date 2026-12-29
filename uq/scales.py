import numpy as np

FEATURE_GROUPS = {
    "prob":  ["peak_prob", "peak_logit", "maxprob", "hm_entropy", "hm_mass_top",
              "top12_ratio", "n_modes", "second_dist"],
    "curv":  ["curv_tr", "curv_det", "curv_cond", "curv_aniso", "curv_ok",
              "subpix_dx", "subpix_dy", "subpix_ok"],
    "mdd":   ["mdd_mu", "mdd_unorm", "mdd_bal", "mdd_rho", "gate_at_peak", "gate_mean"],
    "delta": ["res_r", "res_shift", "res_share", "delta_abs", "draft_abs", "delta_offset"],
    "blob":  ["blob_area", "blob_r", "blob_ecc", "blob_ang", "area_ratio", "n_blobs",
              "blob_peak", "blob_peak2", "detected",
              "cent_lag_net", "cent_lag_par", "cent_lag_perp", "cent_vs_wcent"],
    "mimo":  ["ctx_n", "ctx_spread", "ctx_var_tr", "ctx_prob_std",
              "ctx_gate_std", "ctx_slot_mix"],
}


def resolve_columns(groups, available):
    cols = []
    for g in groups:
        cols += [c for c in FEATURE_GROUPS.get(g, []) if c in available]
    return list(dict.fromkeys(cols))


def group_of(cols):
    return {c: g for g, cs in FEATURE_GROUPS.items() for c in cs if c in cols}


def _backend():
    try:
        import lightgbm as lgb
        return "lgb", lgb.LGBMRegressor
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return "hgb", HistGradientBoostingRegressor


class ConstScale:
    kind = "const"

    def __init__(self, value=1.0): self.value = float(value)
    def fit(self, df, target): return self
    def predict(self, df): return np.full(len(df), self.value)
    def importance(self): return {}


class ScaleModel:
    def __init__(self, columns, cfg, seed=0, mode="mean", quantile=0.9):
        self.cols, self.cfg, self.seed = list(columns), cfg, seed
        self.mode, self.quantile = mode, float(quantile)
        self.kind, self.cls = _backend()
        self.model, self.fallback = None, 1.0

    def _make(self):
        c = self.cfg
        if self.kind == "lgb":
            kw = dict(n_estimators=c.n_estimators, learning_rate=c.lr, num_leaves=c.num_leaves,
                      min_child_samples=c.min_child_samples, subsample=0.9,
                      colsample_bytree=0.9, reg_lambda=1.0, random_state=self.seed, verbose=-1)
            if self.mode == "quantile":
                kw.update(objective="quantile", alpha=self.quantile)
            return self.cls(**kw)
        kw = dict(max_iter=c.n_estimators, learning_rate=c.lr, max_depth=c.max_depth,
                  l2_regularization=1.0, random_state=self.seed)
        if self.mode == "quantile":
            kw.update(loss="quantile", quantile=self.quantile)
        return self.cls(**kw)

    def fit(self, df, target):
        y = np.asarray(target, float)
        if self.mode == "mean":
            y = np.log1p(np.maximum(y, 0.0))
        good = np.isfinite(y)
        if good.any():
            m = float(np.median(y[good]))
            self.fallback = float(np.expm1(m)) if self.mode == "mean" else m
        if good.sum() < 50 or not self.cols:
            self.model = None
            return self
        self.model = self._make()
        self.model.fit(df[self.cols][good], y[good])
        return self

    def predict(self, df):
        floor = float(self.cfg.floor)
        if self.model is None:
            return np.full(len(df), max(self.fallback, floor))
        raw = self.model.predict(df[self.cols])
        val = np.expm1(raw) if self.mode == "mean" else raw
        return np.maximum(val, floor)

    def importance(self):
        if self.model is None or self.kind != "lgb":
            return {}
        return dict(zip(self.cols, map(float, self.model.feature_importances_)))


def build_scale(cfg, columns, seed=0, quantile=None):
    if cfg.kind == "const":
        return ConstScale(cfg.const)
    if cfg.kind not in ("mean", "quantile"):
        raise ValueError(f"неизвестный режим масштаба {cfg.kind!r}")
    q = float(cfg.quantile if quantile is None else quantile)
    return ScaleModel(columns, cfg, seed=seed,
                      mode="quantile" if cfg.kind == "quantile" else "mean",
                      quantile=q)


def fit_shape_weights(shapes, centers, gt, scales, l2=0.0, x0=(1/3, 1/3, 1/3)):
    from scipy.optimize import minimize
    from .geometry import normalize_det, mahalanobis
    S, sc = np.asarray(shapes, float), np.asarray(scales, float)
    eye = np.eye(2)[None]

    def objective(w):
        cov = (sc ** 2)[:, None, None] * normalize_det(np.tensordot(w, S, axes=(0, 0))) + 1e-6 * eye
        val = float(np.mean(mahalanobis(gt, centers, cov) ** 2))
        return val + l2 * float(np.sum((w - 1.0 / 3.0) ** 2)) if l2 > 0 else val

    res = minimize(objective, np.asarray(x0, float), method="SLSQP", bounds=[(0.0, 1.0)] * 3,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 120, "ftol": 1e-8})
    w = res.x if res.success and np.all(np.isfinite(res.x)) else np.asarray(x0, float)
    w = np.maximum(w, 0.0)
    return w / max(w.sum(), 1e-12), dict(success=bool(res.success), nit=int(res.nit))