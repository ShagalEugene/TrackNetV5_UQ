import copy, importlib, json, re, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ORDER, make_config
from .scales import FEATURE_GROUPS
from . import methods, metrics, selection, rejection

SUBDIRS = ("features", "forests", "results", "calibration")

RU = {
    "fixed_circle": "Фиксированный круг",
    "iso_split": "Изотропное раздельное КП",
    "laplace_chi2": "Лаплас (квантиль $\\chi^2_2$)",
    "laplace_split": "Лаплас (конформный)",
    "mean_split": "Изотропный адаптивный масштаб",
    "ours": "Раздельная конформная калибровка",
    "ours_opt": "Оптимизация весов формы",
    "ours_cqr": "Конформная квантильная регрессия",
    "ours_mondrian": "Стратифицированный",
    "ours_weighted": "Взвешенная конформная калибровка",
    "ours_aci": "Адаптивный онлайн-вывод",
    "shape_curv": "Форма по кривизне",
    "shape_blob": "Форма по связной компоненте",
    "shape_mdd": "Форма по направлению движения",
}


def ru(name): return RU.get(name, name)


def load_model(cfg, factory):
    import torch
    mod, fn = factory.split(":")
    f = getattr(importlib.import_module(mod), fn)
    try:
        m = f(str(cfg.checkpoint), cfg.device)
    except TypeError:
        m = f()
    m.load_state_dict(torch.load(cfg.checkpoint, map_location="cpu", weights_only=True))
    dev = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    return m.to(dev).eval()


def preset_cfg(base, preset):
    spec = make_config(preset)
    cfg = copy.deepcopy(base)
    cfg.center.kind, cfg.shape = spec.center.kind, spec.shape
    cfg.scale.kind, cfg.calib = spec.scale.kind, spec.calib
    cfg._fixed_radius = spec._fixed_radius
    return cfg


def iter_folds(df, cfg):
    ev = cfg.eval
    if ev.scheme == "lomo":
        matches = sorted(df.match.unique())
        for m in matches:
            pool = [x for x in matches if x != m]
            if len(pool) < 2:
                continue
            rng = np.random.default_rng(ev.seed + zlib.crc32(str(m).encode()) % 1000)
            order = list(rng.permutation(pool))
            n_cal = max(1, int(ev.n_cal_matches))
            cal_m, fit_m = order[:n_cal], order[n_cal:]
            if not fit_m:
                continue
            mv = df.match.to_numpy()
            ti = np.flatnonzero(mv == m)
            ci = np.flatnonzero(np.isin(mv, cal_m))
            fi = np.flatnonzero(np.isin(mv, fit_m))
            if min(len(ti), len(ci), len(fi)) >= 30:
                yield str(m), fi, ci, ti
    elif ev.scheme == "random":
        groups = (df.match.astype(str) + "/" + df.rally.astype(str)).to_numpy()
        uniq = np.unique(groups)
        perm = np.random.default_rng(ev.seed).permutation(uniq)
        n = max(1, int(round(len(uniq) * ev.random_test_frac)))
        sel = lambda gs: np.flatnonzero(np.isin(groups, gs))
        ti, ci, fi = sel(perm[:n]), sel(perm[n:2 * n]), sel(perm[2 * n:])
        if min(len(ti), len(ci), len(fi)) >= 30:
            yield "random", fi, ci, ti
    else:
        raise ValueError(f"неизвестная схема {ev.scheme!r}")


def _fmt(x, n):
    return "—" if x is None or not np.isfinite(x) else f"{float(x):.{n}f}".replace(".", ",")


def _tex(df, path, **kw):
    try:
        s = df.to_latex(escape=False, na_rep="—", **kw)
        s = re.sub(r"(?<=\d),(?=\d)", "{,}", s)
        Path(path).write_text(s, encoding="utf-8")
    except Exception:
        pass


def table_main(s, presets, alphas):
    rows = []
    for p in presets:
        d = s[s.preset == p]
        if not len(d):
            continue
        row = {"Метод": ru(p)}
        for a in sorted(alphas):
            r = d[np.isclose(d.alpha, a)]
            g = lambda k: float(r[k].iloc[0]) if len(r) else np.nan
            row[(a, "Покр.")] = _fmt(g("coverage"), 3)
            row[(a, "Площ., пкс2")] = _fmt(g("area_med"), 2)
            row[(a, "r_eq, пкс")] = _fmt(g("r_eq"), 2)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Метод")
    df.columns = pd.MultiIndex.from_tuples([(f"alpha={_fmt(a, 2)}", lab) for a, lab in df.columns])
    return df


def table_forest_delta(res):
    a = res[res.uses_forest == 1]
    if not len(a):
        return pd.DataFrame()
    w = a.pivot_table(index=["scheme", "preset", "fold", "alpha"], columns="forest",
                      values=["coverage", "area_med"])
    w.columns = [f"{x}_{y}" for x, y in w.columns]
    w["d_coverage"] = w.coverage_pruned - w.coverage_full
    w["d_area_pct"] = 100 * (w.area_med_pruned - w.area_med_full) / w.area_med_full
    return (w.reset_index().groupby(["scheme", "preset", "alpha"])
            .agg(coverage_full=("coverage_full", "mean"), coverage_pruned=("coverage_pruned", "mean"),
                 d_coverage=("d_coverage", "mean"), d_coverage_std=("d_coverage", "std"),
                 area_full=("area_med_full", "mean"), area_pruned=("area_med_pruned", "mean"),
                 d_area_pct=("d_area_pct", "mean"), d_area_pct_std=("d_area_pct", "std"))
            .reset_index())


def analyze(cfg, frames, presets=None, schemes=("lomo",)):
    out = cfg.out_dir
    for s in SUBDIRS:
        (out / s).mkdir(parents=True, exist_ok=True)
    presets = list(presets or ORDER)
    alphas = tuple(cfg.eval.alphas)
    cfgs = {p: preset_cfg(cfg, p) for p in presets}
    views = {p: methods.visible(frames, cfgs[p]) for p in presets}
    ref_p = "ours" if "ours" in presets else presets[0]
    ref, tgt = views[ref_p], methods.target_col(cfgs[ref_p])
    pd.DataFrame([(g, c) for g, cs in FEATURE_GROUPS.items() for c in cs],
                 columns=["group", "feature"]).to_csv(out / "features" / "feature_list.csv", index=False)

    rows, rank_rows, imp_rows, dec_rows, pair_rows, forest_rows, sel_rows = [], [], [], [], [], [], []
    corr_acc, rc_acc = [], {}
    for scheme in schemes:
        cfg.eval.scheme = scheme
        rej_folds = []
        for fi, (fold, fit_i, cal_i, tst_i) in enumerate(iter_folds(ref, cfg)):
            seed = cfg.eval.seed + 1000 * fi
            fit, cal, tst = (ref.iloc[ix].reset_index(drop=True) for ix in (fit_i, cal_i, tst_i))
            sel = selection.select_features(fit, cal, cfg, seed, tgt)
            key = dict(scheme=scheme, fold=fold)
            imp_rows += [dict(**key, **r) for r in sel["importance"].to_dict("records")]
            dec_rows += [dict(**key, **r) for r in sel["decisions"].to_dict("records")]
            pair_rows += [dict(**key, **r) for r in sel["pairs"].to_dict("records")]
            forest_rows += [dict(**key, **r) for r in selection.forest_report(
                fit, cal, tst, sel["cols_full"], sel["cols_pruned"], cfg, seed, tgt).to_dict("records")]
            sel_rows.append(dict(**key, n_full=len(sel["cols_full"]), n_pruned=len(sel["cols_pruned"]),
                                 base_loss=sel["base_loss"], fit_sec=sel["fit_sec"],
                                 backend=sel["backend"],
                                 dropped=";".join(c for c in sel["cols_full"] if c not in sel["cols_pruned"])))
            corr_acc.append(sel["corr"])
            print(f"[{scheme}/{fold}] признаков {len(sel['cols_full'])} -> {len(sel['cols_pruned'])}")
            for p in presets:
                pcfg, d = cfgs[p], views[p]
                f2, c2, t2 = (d.iloc[ix].reset_index(drop=True) for ix in (fit_i, cal_i, tst_i))
                uses = pcfg.scale.kind != "const" and not pcfg._fixed_radius
                for vname, cols in (("full", sel["cols_full"]), ("pruned", sel["cols_pruned"])):
                    if vname == "pruned" and not uses:
                        continue
                    for a in alphas:
                        reg, info = methods.build_regions(pcfg, f2, c2, t2, alpha=a, seed=seed, cols=cols)
                        s, cov, area = metrics.summarize(reg, t2)
                        row = dict(scheme=scheme, preset=p, forest=vname, fold=fold, alpha=a,
                                   uses_forest=int(uses), n_features=len(cols), **s)
                        row.update({k: v for k, v in info.items()
                                    if isinstance(v, (int, float, str, bool)) and k not in row})
                        rows.append(row)
                        if np.isclose(a, cfg.eval.rc_alpha):
                            frac, risk, auc = metrics.rc_curve(reg, t2)
                            rank_rows.append(dict(scheme=scheme, preset=p, forest=vname, fold=fold,
                                                  rc_auc=auc, oracle95=metrics.oracle_area(reg, t2)))
                            rc_acc.setdefault((scheme, p, vname), []).append((frac, risk))
                        if p == ref_p and vname == "full" and np.isclose(a, cfg.eval.rc_alpha):
                            reg_c, _ = methods.build_regions(pcfg, f2, c2, c2, alpha=a, seed=seed, cols=cols)
                            rej_folds.append(dict(
                                fold=fold,
                                cal_scores=rejection.scores_of(reg_c, c2, "sigma"),
                                cal_errs=rejection.errors_of(reg_c, c2),
                                test_scores=rejection.scores_of(reg, t2, "sigma"),
                                test_errs=rejection.errors_of(reg, t2),
                                test_covers=reg.covers(t2[["gt_x", "gt_y"]].to_numpy(float))))
        _save_rejection(out / "rejection" / scheme, rej_folds, cfg.eval.tol_px)
    res, rank = pd.DataFrame(rows), pd.DataFrame(rank_rows)
    agg = (res.groupby(["scheme", "preset", "forest", "alpha"])
           .agg(coverage=("coverage", "mean"), coverage_std=("coverage", "std"),
                area_med=("area_med", "mean"), area_std=("area_med", "std"),
                area_mean=("area_mean", "mean"), r_eq=("r_eq", "mean"),
                n_features=("n_features", "mean"), n_test=("n_test", "sum"),
                uses_forest=("uses_forest", "max")).reset_index())
    agg["gap"] = agg.coverage - (1 - agg.alpha)
    rk = (rank.groupby(["scheme", "preset", "forest"])
          .agg(rc_auc=("rc_auc", "mean"), rc_auc_std=("rc_auc", "std"),
               oracle95=("oracle95", "mean"), oracle95_std=("oracle95", "std")).reset_index())
    delta = table_forest_delta(res)
    imp, dec = pd.DataFrame(imp_rows), pd.DataFrame(dec_rows)
    forests, sels = pd.DataFrame(forest_rows), pd.DataFrame(sel_rows)
    main_scheme = schemes[0]
    _save_forests(out, imp, dec, pd.DataFrame(pair_rows), forests, sels, corr_acc, main_scheme)
    _save_results(out, res, agg, rk, delta, presets, alphas, rc_acc, cfg)
    rel = _save_calibration(out, ref, cfg)
    _report(out, agg, rk, forests, sels, delta, rel, main_scheme)
    return res, agg


def _save_forests(out, imp, dec, pairs, forests, sels, corr_acc, scheme):
    d = out / "forests"
    imp.to_csv(d / "importance_per_fold.csv", index=False)
    dec.to_csv(d / "selection_per_fold.csv", index=False)
    pairs.to_csv(d / "correlated_pairs.csv", index=False)
    forests.to_csv(d / "forest_metrics_per_fold.csv", index=False)
    sels.to_csv(d / "selection_sizes.csv", index=False)
    f = imp[(imp.scheme == scheme) & (imp.kind == "feature")].copy()
    f["rank"] = f.groupby("fold").imp.rank(ascending=False, method="min")
    keep = dec.groupby("feature").verdict.apply(lambda s: float((s == "keep").mean()))
    summ = (f.groupby("name").agg(group=("group", "first"), imp_mean=("imp", "mean"),
                                  imp_std=("imp", "std"), imp_min=("imp", "min"),
                                  imp_max=("imp", "max"), mdi=("mdi", "mean"),
                                  rank_mean=("rank", "mean")).reset_index()
            .sort_values("imp_mean", ascending=False).reset_index(drop=True))
    summ["keep_freq"] = summ.name.map(keep)
    summ["verdict"] = np.where(summ.keep_freq >= 0.5, "keep", "drop")
    summ.to_csv(d / "importance_summary.csv", index=False)
    g = imp[(imp.scheme == scheme) & (imp.kind == "group")].copy()
    base = sels[sels.scheme == scheme].set_index("fold").base_loss.replace(0.0, np.nan)
    g["imp_pct"] = 100.0 * g["imp"] / g["fold"].map(base)
    gsumm = (g.groupby("name").agg(imp_mean=("imp_pct", "mean"),
                                   imp_std=("imp_pct", "std"),
                                   imp_abs=("imp", "mean"))
             .reset_index().sort_values("imp_mean", ascending=False).reset_index(drop=True))
    _tex(gsumm, d / "tab_importance_groups.tex", index=False)
    gsumm.to_csv(d / "importance_groups.csv", index=False)
    fm = (forests[forests.scheme == scheme].groupby(["variant", "split"])
          .agg(n_features=("n_features", "mean"), mae=("mae", "mean"), mae_std=("mae", "std"),
               rmse=("rmse", "mean"), rho=("rho", "mean"), r2_log=("r2_log", "mean"),
               fit_sec=("fit_sec", "mean")).reset_index())
    fm.to_csv(d / "forest_metrics_summary.csv", index=False)
    corr = sum(c.reindex(index=summ.name, columns=summ.name).fillna(0)
               for c in corr_acc) / max(len(corr_acc), 1)
    corr.to_csv(d / "correlation_matrix.csv")
    _tex(summ.head(20)[["name", "group", "imp_mean", "imp_std", "rank_mean", "keep_freq", "verdict"]],
         d / "tab_importance_top.tex", index=False)
    _tex(fm, d / "tab_forest_metrics.tex", index=False)


def _save_results(out, res, agg, rk, delta, presets, alphas, rc_acc, cfg):
    d = out / "results"
    res.to_csv(d / "per_fold_all.csv", index=False)
    agg.to_csv(d / "summary_all.csv", index=False)
    rk.to_csv(d / "rank_all.csv", index=False)
    delta.to_csv(d / "forest_delta_all.csv", index=False)
    for sch in agg.scheme.unique():
        sd = d / sch; sd.mkdir(exist_ok=True)
        s = agg[agg.scheme == sch]
        res[res.scheme == sch].to_csv(sd / "per_fold.csv", index=False)
        s.to_csv(sd / "summary.csv", index=False)
        full = s[s.forest == "full"]
        pruned = s[(s.forest == "pruned") & (s.uses_forest == 1)]
        t = table_main(full, presets, alphas)
        t.to_csv(sd / "table_main.csv"); _tex(t, sd / "table_main.tex", multicolumn=True)
        if len(pruned):
            tp = table_main(pruned, presets, alphas)
            tp.to_csv(sd / "table_main_pruned.csv")
            _tex(tp, sd / "table_main_pruned.tex", multicolumn=True)
        r = rk[(rk.scheme == sch) & (rk.forest == "full")].set_index("preset")
        ps = [p for p in presets if p in r.index]
        tr = pd.DataFrame({"Метод": [ru(p) for p in ps],
                           "RC-AUC": [_fmt(r.loc[p, "rc_auc"], 4) for p in ps],
                           "A95_or, пкс2": [_fmt(r.loc[p, "oracle95"], 2) for p in ps]})
        tr.to_csv(sd / "table_rank.csv", index=False); _tex(tr, sd / "table_rank.tex", index=False)
        ab = full[np.isclose(full.alpha, cfg.eval.rc_alpha) &
                  full.preset.isin(["mean_split", "shape_curv", "shape_blob", "shape_mdd", "ours"])]
        ta = pd.DataFrame({"Конфигурация формы": [ru(p) for p in ab.preset],
                           "Покр.": [_fmt(v, 3) for v in ab.coverage],
                           "Откл. покр.": [_fmt(v, 4) for v in ab.gap],
                           "Площ., пкс2": [_fmt(v, 2) for v in ab.area_med]})
        ta.to_csv(sd / "table_ablation.csv", index=False)
        _tex(ta, sd / "table_ablation.tex", index=False)
        pf = res[(res.scheme == sch) & (res.forest == "full") &
                 np.isclose(res.alpha, cfg.eval.rc_alpha) & res.preset.isin(["iso_split", "ours"])]
        if len(pf):
            w = pf.pivot_table(index="fold", columns="preset", values=["coverage", "area_med"])
            order = [(v, p) for p in ("iso_split", "ours") if (v0 := "coverage") and
                     ("coverage", p) in w.columns for v in ("coverage", "area_med")]
            tm = pd.DataFrame({(ru(p), "Покр." if v == "coverage" else "Площ., пкс2"):
                               [_fmt(x, 3 if v == "coverage" else 2) for x in w[(v, p)]]
                               for v, p in order}, index=w.index)
            tm.columns = pd.MultiIndex.from_tuples(tm.columns)
            tm.loc["Среднее"] = [_fmt(w[c].mean(), 3 if c[0] == "coverage" else 2) for c in order]
            tm.loc["Ст. откл."] = [_fmt(w[c].std(), 3 if c[0] == "coverage" else 2) for c in order]
            tm.to_csv(sd / "table_by_match.csv")
            _tex(tm, sd / "table_by_match.tex", multicolumn=True)
        dl = delta[(delta.scheme == sch) & np.isclose(delta.alpha, cfg.eval.rc_alpha)]
        if len(dl):
            td = pd.DataFrame({"Метод": [ru(p) for p in dl.preset],
                               "Покр. полный": [_fmt(v, 3) for v in dl.coverage_full],
                               "Покр. усеч.": [_fmt(v, 3) for v in dl.coverage_pruned],
                               "Δ покр.": [_fmt(v, 4) for v in dl.d_coverage],
                               "Площ. полный": [_fmt(v, 2) for v in dl.area_full],
                               "Площ. усеч.": [_fmt(v, 2) for v in dl.area_pruned],
                               "Δ площ., %": [_fmt(v, 1) for v in dl.d_area_pct]})
            td.to_csv(sd / "table_forest.csv", index=False)
            _tex(td, sd / "table_forest.tex", index=False)
        grid = np.linspace(0, 1, 200)
        curves = {}
        for (sc, p, v), lst in rc_acc.items():
            if sc != sch or v != "full" or p not in ("iso_split", "laplace_split",
                                                     "mean_split", "ours", "ours_cqr"):
                continue
            rs = np.array([np.interp(grid, fr, rk_) for fr, rk_ in lst])
            curves[p] = (grid, rs.mean(0), rs.std(0))
        if curves:
            pd.DataFrame([dict(preset=p, frac=float(x), risk=float(m), risk_std=float(s2))
                          for p, (g_, m_, s_) in curves.items()
                          for x, m, s2 in zip(g_, m_, s_)]).to_csv(sd / "risk_coverage_curves.csv",
                                                                   index=False)


def _save_calibration(out, ref, cfg):
    hit = (ref.err.to_numpy(float) <= cfg.eval.tol_px).astype(float)
    rel = metrics.reliability(ref.peak_prob.to_numpy(float), hit)
    rel["rho_peak_err"] = metrics.spearman(ref.peak_prob, ref.err)
    (out / "calibration" / "reliability_peak.json").write_text(json.dumps(
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rel.items()},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[калибровка пика] ECE={rel['ece']:.4f} MCE={rel['mce']:.4f} "
          f"rho(peak, err)={rel['rho_peak_err']:.3f}")
    return rel

def table_rejection(mc, label):
    rows = []
    for _, x in mc.iterrows():
        rows.append({
            label: _fmt(x.target, 2) if np.isfinite(x.target) else "без отбраковки",
            "Порог, пкс": _fmt(x.threshold, 2),
            "Принято": _fmt(x.retention, 3),
            "Точность": _fmt(x.accuracy, 3),
            "Точность (ниж. гр.)": _fmt(x.acc_lo, 3),
            "Отсев промахов": _fmt(x.error_recall, 3),
            "Точность отсева": _fmt(x.reject_precision, 3),
            "Мед. ошибка, пкс": _fmt(x.err_med, 2)})
    return pd.DataFrame(rows).set_index(label)


def _save_rejection(d, folds, tau):
    if not folds:
        return
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    specs = [("grid", "Порог $\\hat\\sigma$, пкс", dict(thresholds=[1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, np.inf])),
             ("acc", "Целевая точность", dict(mode="accuracy", targets=[0.95, 0.98, 0.99])),
             ("keep", "Целевая доля принятых", dict(mode="retention", targets=[0.9, 0.8, 0.7, 0.5]))]
    for tag, label, kw in specs:
        pf = rejection.evaluate(folds, tau=tau, **kw)
        mc = rejection.macro(pf)
        pf.to_csv(d / f"{tag}_per_fold.csv", index=False)
        mc.to_csv(d / f"{tag}_macro.csv", index=False)
        t = table_rejection(mc, label)
        t.to_csv(d / f"table_{tag}.csv")
        _tex(t, d / f"table_{tag}.tex")
    print(f"[отбраковка] {len(folds)} фолдов -> {d}")


def _report(out, agg, rk, forests, sels, delta, rel, scheme):
    s = agg[(agg.scheme == scheme) & (agg.forest == "full")].set_index(["preset", "alpha"])
    r = rk[(rk.scheme == scheme) & (rk.forest == "full")].set_index("preset")
    get = lambda p, a, k: float(s.loc[(p, a), k]) if (p, a) in s.index else np.nan
    fm = forests[forests.scheme == scheme].groupby(["variant", "split"]).mean(numeric_only=True)
    sl = sels[sels.scheme == scheme]
    L = [f"# Результаты эксперимента ({scheme.upper()})", "",
         "## 1. Данные и протокол",
         f"Фолдов: {len(sl)}. Статистика набора: features/dataset_stats.csv.", "",
         "## 2. Отбор признаков (два леса)",
         f"Полный набор: {int(sl.n_full.max())}; усечённый (среднее по фолдам): "
         f"{sl.n_pruned.mean():.1f}. См. forests/importance_summary.csv, selection_per_fold.csv.", "",
         "## 3. Качество модели масштаба", fm.round(4).to_string(), "",
         "## 4. Основные метрики (alpha=0.05 и 0.01)"]
    for p in ORDER:
        if (p, 0.05) in s.index:
            L.append(f"- {ru(p)}: покрытие {get(p,0.05,'coverage'):.3f} "
                     f"(откл. {get(p,0.05,'gap'):+.4f}), площадь {get(p,0.05,'area_med'):.2f} пкс2; "
                     f"при alpha=0.01 — {get(p,0.01,'coverage'):.3f} / {get(p,0.01,'area_med'):.2f}")
    L += ["", "## 5. Ранговые метрики"]
    for p in r.index:
        L.append(f"- {ru(p)}: RC-AUC {r.loc[p,'rc_auc']:.4f}; "
                 f"A95_or {r.loc[p,'oracle95']:.2f} пкс2")
    L += ["", "## 6. Эффект усечения набора признаков (alpha=0.05)"]
    for _, x in delta[(delta.scheme == scheme) & np.isclose(delta.alpha, 0.05)].iterrows():
        L.append(f"- {ru(x.preset)}: Δпокрытия {x.d_coverage:+.4f}, "
                 f"Δплощади {x.d_area_pct:+.1f}% ({x.area_full:.2f} -> {x.area_pruned:.2f} пкс2)")
    L += ["", "## 7. Калибровка пиковой уверенности",
          f"ECE={rel['ece']:.4f}, MCE={rel['mce']:.4f}, Brier={rel['brier']:.4f}, "
          f"rho(peak, err)={rel['rho_peak_err']:.3f}."]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[отчёт] {out / 'report.md'}")


def run(cfg, factory="model_factory:load_trained", presets=None, schemes=("lomo",), refresh=False):
    from .data import extract_slots, aggregate_frames, dataset_stats
    for s in SUBDIRS:
        (cfg.out_dir / s).mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.out_dir / "config.json")
    if refresh or not cfg.frames_path.exists():
        model = load_model(cfg, factory)
        frames = aggregate_frames(extract_slots(model, cfg), cfg)
    else:
        frames = pd.read_parquet(cfg.frames_path)
        print(f"[данные] кэш {cfg.frames_path}")
    dataset_stats(frames).to_csv(cfg.out_dir / "features" / "dataset_stats.csv", index=False)
    return analyze(cfg, frames, presets, schemes)