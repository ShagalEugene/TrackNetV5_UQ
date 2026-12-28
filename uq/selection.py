import copy, time
import numpy as np
import pandas as pd
from .scales import build_scale, resolve_columns, group_of


def radial_loss(y, pred, mode="mean", q=0.9):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if mode == "quantile":
        d = y - pred
        return np.maximum(q * d, (q - 1.0) * d)
    return np.abs(np.log1p(np.maximum(y, 0)) - np.log1p(np.maximum(pred, 0)))


def permutation_importance(model, df, cols, target, repeats=5, seed=0):
    gof = group_of(cols)
    y = df[target].to_numpy(float)
    X = df[cols]
    base = float(radial_loss(y, model.predict(X)).mean())
    rng = np.random.default_rng(seed)
    units = [(c, [c], "feature", gof[c]) for c in cols]
    units += [(g, [c for c in cols if gof[c] == g], "group", g) for g in sorted(set(gof.values()))]
    recs = []
    for name, cs, kind, g in units:
        raw = {c: df[c].to_numpy() for c in cs}
        vals = []
        for _ in range(repeats):
            perm = rng.permutation(len(df))
            Xp = X.copy()
            for c in cs:
                Xp[c] = raw[c][perm]
            vals.append(float(radial_loss(y, model.predict(Xp)).mean()) - base)
        recs.append(dict(name=name, kind=kind, group=g, imp=float(np.mean(vals)),
                         imp_std=float(np.std(vals, ddof=1)) if repeats > 1 else 0.0))
    mdi = model.importance()
    for r in recs:
        r["mdi"] = float(mdi.get(r["name"], np.nan)) if r["kind"] == "feature" else np.nan
    return pd.DataFrame(recs), base


def correlation_clusters(corr, thr):
    cols = list(corr.columns)
    dist = 1.0 - corr.fillna(0.0).abs().to_numpy()
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2
    try:
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        lab = fcluster(linkage(squareform(dist, checks=False), method="average"),
                       t=1.0 - thr, criterion="distance")
    except Exception:
        lab = np.arange(len(cols))
    return {c: int(l) for c, l in zip(cols, lab)}


def select_features(fit, cal, cfg, seed=0, target="r"):
    cols = [c for c in resolve_columns(cfg.scale.features, set(fit.columns))
            if pd.api.types.is_numeric_dtype(fit[c])]
    scfg = copy.deepcopy(cfg.scale)
    scfg.kind = "mean"
    t0 = time.perf_counter()
    model = build_scale(scfg, cols, seed).fit(fit, fit[target].to_numpy(float))
    fit_sec = time.perf_counter() - t0
    imp, base = permutation_importance(model, cal, cols, target, cfg.select.repeats, seed)
    pool = pd.concat([fit, cal], ignore_index=True)
    corr = pool[cols].corr(method="spearman")
    clusters = correlation_clusters(corr, cfg.select.corr)
    imp_of = imp[imp.kind == "feature"].set_index("name").imp.to_dict()
    const = {c for c in cols if pool[c].nunique(dropna=False) <= 1}
    live = [c for c in cols if c not in const]
    keep, dec = [], []
    for cl in sorted(set(clusters[c] for c in live)):
        members = sorted([c for c in live if clusters[c] == cl],
                         key=lambda c: -imp_of.get(c, -np.inf))
        best = members[0]
        keep.append(best)
        for c in members:
            dec.append(dict(feature=c, group=group_of(cols)[c], cluster=cl,
                            imp=imp_of.get(c, np.nan),
                            rho_keeper=float(corr.loc[c, best]) if c != best else 1.0,
                            keeper=best,
                            verdict="keep" if c == best else f"drop:redundant->{best}"))
    for c in sorted(const):
        dec.append(dict(feature=c, group=group_of(cols)[c], cluster=-1,
                        imp=imp_of.get(c, np.nan), rho_keeper=np.nan, keeper="",
                        verdict="drop:constant"))
    if len(keep) < cfg.select.min_features:
        extra = sorted([c for c in live if c not in keep], key=lambda c: -imp_of.get(c, -np.inf))
        keep += extra[:cfg.select.min_features - len(keep)]
        for d in dec:
            if d["feature"] in keep:
                d["verdict"] = "keep"
    keep = [c for c in cols if c in set(keep)]
    pairs = []
    for i, ci in enumerate(cols):
        for cj in cols[i + 1:]:
            rho = float(corr.loc[ci, cj])
            if np.isfinite(rho) and abs(rho) >= cfg.select.corr:
                a, b = (ci, cj) if imp_of.get(ci, -np.inf) >= imp_of.get(cj, -np.inf) else (cj, ci)
                pairs.append(dict(f1=ci, f2=cj, rho=rho, keep=a, drop=b))
    return dict(cols_full=cols, cols_pruned=keep, importance=imp, decisions=pd.DataFrame(dec),
                corr=corr, pairs=pd.DataFrame(pairs, columns=["f1", "f2", "rho", "keep", "drop"]),
                base_loss=base, fit_sec=fit_sec, backend=getattr(model, "kind", "const"))


def forest_report(fit, cal, tst, cols_full, cols_pruned, cfg, seed=0, target="r"):
    from .metrics import spearman
    scfg = copy.deepcopy(cfg.scale)
    scfg.kind = "mean"
    rows = []
    for name, cs in (("full", cols_full), ("pruned", cols_pruned)):
        t0 = time.perf_counter()
        m = build_scale(scfg, cs, seed).fit(fit, fit[target].to_numpy(float))
        sec = time.perf_counter() - t0
        for split, d in (("cal", cal), ("test", tst)):
            y = d[target].to_numpy(float)
            p = m.predict(d[cs])
            ly, lp = np.log1p(np.maximum(y, 0)), np.log1p(np.maximum(p, 0))
            sst = float(((ly - ly.mean()) ** 2).sum())
            rows.append(dict(variant=name, split=split, n_features=len(cs), n_train=len(fit),
                             n_eval=len(d), fit_sec=sec,
                             mae=float(np.abs(y - p).mean()),
                             rmse=float(np.sqrt(((y - p) ** 2).mean())),
                             rho=spearman(p, y),
                             r2_log=1.0 - float(((ly - lp) ** 2).sum()) / max(sst, 1e-12)))
    return pd.DataFrame(rows)