import numpy as np
import pandas as pd
from .metrics import wilson

SCORES = ("sigma", "r_eq", "area", "peak")
MODES = ("accuracy", "retention")


def scores_of(reg, df, kind="sigma"):
    if kind == "sigma":
        return np.sqrt(reg.base_areas() / np.pi)
    if kind == "r_eq":
        return np.sqrt(reg.areas() / np.pi)
    if kind == "area":
        return reg.areas()
    if kind == "peak":
        return 1.0 - df.peak_prob.to_numpy(float)
    raise ValueError(f"неизвестный тип оценки {kind!r}; есть: {SCORES}")


def errors_of(reg, df):
    return np.linalg.norm(df[["gt_x", "gt_y"]].to_numpy(float) - reg.center, axis=1)


def _clean(scores, errs):
    s, e = np.asarray(scores, float).ravel(), np.asarray(errs, float).ravel()
    ok = np.isfinite(s) & np.isfinite(e)
    return s[ok], e[ok]


def prefix_curve(scores, errs, tau=4.0):
    s, e = _clean(scores, errs)
    o = np.argsort(s, kind="mergesort")
    s, e = s[o], e[o]
    m = len(s)
    if not m:
        return dict(t=np.array([]), keep=np.array([], int), valid=np.array([], bool), n=0)
    miss = (e > tau).astype(float)
    k = np.arange(1, m + 1)
    cum = np.cumsum(miss)
    tot = float(cum[-1])
    rej = m - k
    lo, hi = wilson(k - cum, k)
    return dict(t=s, keep=k, n=m, retention=k / m, accuracy=1.0 - cum / k, risk=cum / k,
                acc_lo=lo, acc_hi=hi,
                error_recall=np.divide(tot - cum, tot, out=np.zeros(m), where=tot > 0),
                reject_precision=np.divide(tot - cum, rej, out=np.full(m, np.nan), where=rej > 0),
                valid=np.r_[s[:-1] < s[1:], True])


def at_threshold(scores, errs, t, tau=4.0, covers=None):
    s, e = _clean(scores, errs)
    m = len(s)
    keep = s <= t
    nk, nr = int(keep.sum()), int((~keep).sum())
    miss = e > tau
    ek, er = int((miss & keep).sum()), int((miss & ~keep).sum())
    et = ek + er
    lo, hi = wilson(nk - ek, nk) if nk else (np.nan, np.nan)
    out = dict(threshold=float(t), n=m, n_kept=nk, retention=nk / m if m else np.nan,
               accuracy=(nk - ek) / nk if nk else np.nan,
               risk=ek / nk if nk else np.nan,
               acc_lo=float(lo), acc_hi=float(hi),
               reject_rate=nr / m if m else np.nan,
               error_recall=er / et if et else np.nan,
               reject_precision=er / nr if nr else np.nan,
               err_med=float(np.median(e[keep])) if nk else np.nan,
               err_mae=float(np.mean(e[keep])) if nk else np.nan,
               err_rmse=float(np.sqrt(np.mean(e[keep] ** 2))) if nk else np.nan)
    if covers is not None:
        cv = np.asarray(covers, bool).ravel()
        out["cov_kept"] = float(cv[keep].mean()) if nk else np.nan
    return out


def choose_threshold(cal_scores, cal_errs, mode="accuracy", target=0.95, tau=4.0,
                     min_retention=0.2, min_kept=50, z=1.96, on_fail="best"):
    if mode == "retention":
        s, _ = _clean(cal_scores, cal_errs)
        t = float(np.quantile(s, target)) if len(s) else np.nan
        return dict(t=t, certified=bool(len(s)))
    c = prefix_curve(cal_scores, cal_errs, tau)
    if not c["n"]:
        return dict(t=np.nan, certified=False)
    ok = c["valid"] & (c["retention"] >= min_retention) & (c["keep"] >= min_kept)
    crit = c["acc_lo"] if z > 0 else c["accuracy"]
    hit = ok & (crit >= target)
    if hit.any():
        return dict(t=float(c["t"][np.flatnonzero(hit)[0]]), certified=True)
    if on_fail == "best" and ok.any():
        idx = np.flatnonzero(ok)
        return dict(t=float(c["t"][idx[np.argmax(crit[idx])]]), certified=False)
    return dict(t=np.nan, certified=False)


def evaluate(folds, thresholds=None, mode=None, targets=None, tau=4.0,
             min_retention=0.2, min_kept=50, z=1.96, on_fail="best"):
    rows = []
    for f in folds:
        if thresholds is not None:
            plan = [(t, float(t), True) for t in thresholds]
        else:
            plan = []
            for lab in targets:
                ch = choose_threshold(f["cal_scores"], f["cal_errs"], mode, lab, tau,
                                      min_retention, min_kept, z, on_fail)
                plan.append((lab, ch["t"], ch["certified"]))
        for lab, t, cert in plan:
            if t is None or np.isnan(t):
                rows.append(dict(fold=f["fold"], target=lab, threshold=np.nan, certified=False,
                                 n=len(f["test_scores"]), n_kept=0))
                continue
            r = at_threshold(f["test_scores"], f["test_errs"], t, tau, f.get("test_covers"))
            rc = at_threshold(f["cal_scores"], f["cal_errs"], t, tau)
            rows.append(dict(fold=f["fold"], target=lab, certified=cert, **r,
                             cal_accuracy=rc["accuracy"], cal_retention=rc["retention"]))
    return pd.DataFrame(rows)


AGG = dict(retention=("retention", "mean"), retention_std=("retention", "std"),
           accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
           acc_lo=("acc_lo", "mean"), risk=("risk", "mean"),
           reject_rate=("reject_rate", "mean"),
           error_recall=("error_recall", "mean"), error_recall_std=("error_recall", "std"),
           reject_precision=("reject_precision", "mean"),
           err_med=("err_med", "mean"), err_rmse=("err_rmse", "mean"),
           threshold=("threshold", "mean"), threshold_std=("threshold", "std"),
           cal_accuracy=("cal_accuracy", "mean"), cal_retention=("cal_retention", "mean"),
           cov_kept=("cov_kept", "mean"),
           certified=("certified", "min"), n_kept=("n_kept", "sum"), n=("n", "sum"))


def macro(per_fold):
    cols = {k: v for k, v in AGG.items() if v[0] in per_fold.columns}
    return per_fold.groupby("target", sort=False).agg(**cols).reset_index()