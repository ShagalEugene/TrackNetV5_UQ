import numpy as np
from scipy.stats import chi2

EPS = 1e-12


def chi2_radius(alpha, dof=2):
    return float(np.sqrt(chi2.ppf(1.0 - alpha, dof)))


class ScoreBank:
    def __init__(self, scores, weights=None):
        s = np.asarray(scores, float).ravel()
        ok = np.isfinite(s)
        s = s[ok]
        w = None if weights is None else np.maximum(np.asarray(weights, float).ravel()[ok], 0.0)
        o = np.argsort(s, kind="mergesort")
        self.s, self.n = s[o], len(s)
        if w is None or w.sum() <= 0:
            self.cw, self.w_test = np.arange(1, self.n + 1, dtype=float), 1.0
        else:
            self.cw, self.w_test = np.cumsum(w[o]), float(w[o].mean())
        self.total = float(self.cw[-1] if self.n else 0.0) + self.w_test

    def quantile(self, alpha):
        if not self.n:
            return np.inf
        idx = int(np.searchsorted(self.cw, (1.0 - alpha) * self.total, side="left"))
        return float(self.s[idx]) if idx < self.n else np.inf


def n_eff(weights):
    w = np.asarray(weights, float)
    return float(w.sum() ** 2 / max(float((w ** 2).sum()), EPS))


def strata_edges(df, columns, n_bins):
    edges = {}
    for col, nb in zip(columns, n_bins):
        if nb <= 1 or col not in df.columns:
            edges[col] = np.array([])
        else:
            qs = np.linspace(0, 1, nb + 1)[1:-1]
            edges[col] = np.unique(np.nanquantile(df[col].to_numpy(float), qs))
    return edges


def assign_strata(df, edges):
    bins = [np.digitize(np.nan_to_num(df[c].to_numpy(float) if c in df.columns
                                      else np.zeros(len(df))), e).astype(str)
            for c, e in edges.items()]
    if not bins:
        return np.array(["all"] * len(df))
    return np.array(["|".join(t) for t in zip(*bins)])


def mondrian_banks(scores, groups, min_n):
    banks = {"*": ScoreBank(scores)}
    for g in np.unique(groups):
        m = groups == g
        if int(m.sum()) >= min_n:
            banks[str(g)] = ScoreBank(scores[m])
    return banks


def covariate_shift_weights(cal_X, tgt_X, clip_q=0.99, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cal_X, tgt_X = np.asarray(cal_X, float), np.asarray(tgt_X, float)
    if cal_X.ndim != 2 or cal_X.shape[1] == 0 or len(tgt_X) == 0:
        return np.ones(len(cal_X))
    X = np.vstack([cal_X, tgt_X])
    y = np.r_[np.zeros(len(cal_X)), np.ones(len(tgt_X))]
    clf = HistGradientBoostingClassifier(max_depth=4, max_iter=200,
                                         learning_rate=0.06, random_state=seed).fit(X, y)
    p = np.clip(clf.predict_proba(cal_X)[:, 1], 1e-4, 1 - 1e-4)
    w = (p / (1 - p)) * (len(cal_X) / max(len(tgt_X), 1))
    return w if clip_q >= 1.0 else np.clip(w, 0.0, float(np.quantile(w, clip_q)))


def aci_radii(bank, test_scores, alpha_target, gamma):
    a = float(alpha_target)
    radii, alphas, errs = [], [], []
    for st in np.asarray(test_scores, float):
        q = bank.quantile(a)
        alphas.append(a); radii.append(q)
        miss = not (st <= q)
        errs.append(miss)
        a = float(np.clip(a + gamma * (alpha_target - float(miss)), 1e-6, 1 - 1e-6))
    return np.array(radii), np.array(alphas), np.array(errs, bool)


def cqr_calibration(base_cal, pred_hi_cal, alpha):
    return ScoreBank(np.asarray(base_cal, float) - np.asarray(pred_hi_cal, float)).quantile(alpha)