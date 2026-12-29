import numpy as np

EPS = 1e-12


def _rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    sa, ranks, i, n = a[order], np.empty(len(a)), 0, len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > EPS else np.nan


def spearman(x, y): return pearson(_rankdata(x), _rankdata(y))


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(np.maximum(p * (1 - p) / n + z * z / (4 * n * n), 0)) / den
    return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def summarize(reg, df):
    gt = df[["gt_x", "gt_y"]].to_numpy(float)
    cov, area = reg.covers(gt), reg.areas()
    med = float(np.median(area))
    return dict(coverage=float(cov.mean()), area_med=med, area_mean=float(area.mean()),
                r_eq=float(np.sqrt(med / np.pi)),
                radius_med=float(np.median(reg.radius))), cov, area


def rc_curve(reg, df, tau=4.0):
    gt = df[["gt_x", "gt_y"]].to_numpy(float)
    area = np.asarray(reg.areas(), float)
    errs = np.linalg.norm(gt - reg.center, axis=1)
    ok = np.isfinite(errs) & ~np.isnan(area)
    a, miss = area[ok], (errs[ok] > tau).astype(float)
    m = len(a)
    if not m:
        return np.array([]), np.array([]), np.nan
    o = np.argsort(a, kind="mergesort")
    a, miss = a[o], miss[o]
    k = np.arange(1, m + 1)
    new = np.r_[True, ~np.isclose(a[1:], a[:-1], rtol=1e-12, atol=0.0)]
    gid = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    sizes = np.bincount(gid)
    tot = np.bincount(gid, weights=miss)
    before = np.r_[0.0, np.cumsum(tot)[:-1]]
    exp_cum = before[gid] + (k - starts[gid]) * (tot / sizes)[gid]
    risk = exp_cum / k
    return k / m, risk, float(risk.mean())


def oracle_area(reg, df, level=0.95):
    s = reg.scores(df[["gt_x", "gt_y"]].to_numpy(float))
    s = s[np.isfinite(s)]
    if not len(s):
        return np.nan
    q = float(np.quantile(s, level, method="higher"))
    return float(np.median(np.pi * q ** 2 * np.sqrt(np.maximum(np.linalg.det(reg.cov), EPS))))


def reliability(conf, y, n_bins=10):
    conf = np.clip(np.asarray(conf, float), 0, 1)
    y = np.asarray(y, float)
    ok = np.isfinite(conf) & np.isfinite(y)
    conf, y = conf[ok], y[ok]
    if not len(conf):
        return dict(n=0, ece=np.nan, mce=np.nan, brier=np.nan, bias=np.nan)
    idx = np.clip(np.searchsorted(np.linspace(0, 1, n_bins + 1), conf, "right") - 1, 0, n_bins - 1)
    bc, ba, bn = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            bc.append(conf[m].mean()); ba.append(y[m].mean()); bn.append(int(m.sum()))
    bc, ba, bn = np.array(bc), np.array(ba), np.array(bn, float)
    lo, hi = wilson(ba * bn, bn)
    gap = np.abs(ba - bc)
    keep = bn >= 5
    return dict(bin_conf=bc, bin_acc=ba, bin_count=bn, bin_lo=lo, bin_hi=hi,
                ece=float(((bn / bn.sum()) * gap).sum()),
                mce=float(gap[keep].max() if keep.any() else gap.max()),
                brier=float(np.mean((conf - y) ** 2)),
                bias=float(conf.mean() - y.mean()), n=len(conf))