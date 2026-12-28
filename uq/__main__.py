import argparse
from pathlib import Path
from .config import UQConfig, PRESETS
from .pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Оценка неопределённости локализации мяча (TrackNetV5)")
    ap.add_argument("--data-dir", default="./volleyball_dataset")
    ap.add_argument("--checkpoint", default="./work_dirs/best_model.pth")
    ap.add_argument("--factory", default="model_factory:load_trained")
    ap.add_argument("--out", default="uq_out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--scheme", default="lomo", choices=["lomo", "random", "both"])
    ap.add_argument("--alphas", default="0.20,0.10,0.05,0.01")
    ap.add_argument("--presets", default="")
    ap.add_argument("--corr", type=float, default=0.90)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-cal-matches", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh", action="store_true", help="пересчитать признаки заново")
    a = ap.parse_args()
    cfg = UQConfig()
    cfg.data.data_dir = Path(a.data_dir)
    cfg.checkpoint, cfg.out_dir = Path(a.checkpoint), Path(a.out)
    cfg.device, cfg.batch_size, cfg.num_workers = a.device, a.batch_size, a.num_workers
    cfg.eval.alphas = tuple(float(x) for x in a.alphas.split(","))
    cfg.eval.n_cal_matches, cfg.eval.seed = a.n_cal_matches, a.seed
    cfg.select.corr, cfg.select.repeats = a.corr, a.repeats
    presets = [p for p in a.presets.split(",") if p in PRESETS] if a.presets else None
    schemes = ("lomo", "random") if a.scheme == "both" else (a.scheme,)
    run(cfg, a.factory, presets, schemes, a.refresh)


if __name__ == "__main__":
    main()