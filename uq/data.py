import re
from pathlib import Path
import numpy as np
import pandas as pd

SLOTS = ("prev", "current", "next")


def parse_ids(rel):
    parts = Path(str(rel)).parts
    m = re.search(r"(\d+)", Path(str(rel)).stem)
    return (parts[0] if parts else "unknown",
            parts[1] if len(parts) > 1 else "unknown",
            int(m.group(1)) if m else -1)


def load_csv(cfg):
    dfs = []
    for c in cfg.data.csv_paths:
        p = Path(c)
        p = p if p.is_absolute() else cfg.data.data_dir / p
        d = pd.read_csv(p)
        d["_src_csv"] = p.name
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    df["_row"] = np.arange(len(df))
    return df


def read_image(path, net_hw):
    import cv2
    H, W = net_hw
    img = cv2.imread(str(path))
    missing = img is None
    if missing:
        img, oh, ow = np.zeros((H, W, 3), np.uint8), H, W
    else:
        oh, ow = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (W, H)), (oh, ow), int(missing)


class Triplets:
    def __init__(self, cfg):
        self.cfg = cfg
        self.df = load_csv(cfg)
        self.H, self.W = cfg.data.net_hw

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        import torch
        r = self.df.iloc[i]
        rels = [r["path_prev"], r["path"], r["path_next"]]
        imgs, sizes, miss = [], [], []
        for rel in rels:
            im, sz, ms = read_image(self.cfg.data.data_dir / str(rel), (self.H, self.W))
            imgs.append(im); sizes.append(sz); miss.append(ms)
        x = np.concatenate(imgs, axis=2).transpose(2, 0, 1).astype(np.float32) / 255.0
        meta = []
        for s, slot in enumerate(SLOTS):
            oh, ow = sizes[s]
            sx, sy = ow / self.W, oh / self.H
            gx = float(r.get(f"x_{slot}", 0.0) or 0.0)
            gy = float(r.get(f"y_{slot}", 0.0) or 0.0)
            match, rally, fid = parse_ids(rels[s])
            meta.append(dict(
                row=int(r["_row"]), slot=s, slot_name=slot, frame=str(rels[s]),
                match=match, rally=rally, frame_id=fid, orig_h=oh, orig_w=ow, sx=sx, sy=sy,
                gt_x=gx, gt_y=gy, gt_x_net=gx / sx, gt_y_net=gy / sy,
                vis=int(float(r.get(f"visibility_{slot}", 0.0) or 0.0) > 0.5),
                status=str(r.get(f"status_{slot}", "")), missing=int(miss[s]),
                src_csv=str(r["_src_csv"])))
        return torch.from_numpy(x), meta


def collate(batch):
    import torch
    return torch.stack([b[0] for b in batch], 0), [m for b in batch for m in b[1]]


def extract_slots(model, cfg):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from .tap import ModelTap
    from .features import slot_features
    ds = Triplets(cfg)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                    num_workers=cfg.num_workers, collate_fn=collate)
    dev = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model = model.to(dev).eval()
    tap = ModelTap(model, cfg)
    rows = []
    for x, metas in tqdm(dl, desc="признаки"):
        for b, it in enumerate(tap(x.to(dev))):
            for slot in range(3):
                meta = metas[b * 3 + slot]
                rows.append({**meta, **slot_features(it, slot, meta, cfg)})
    tap.close()
    df = pd.DataFrame(rows)
    df.to_parquet(cfg.slots_path, index=False)
    print(f"[данные] {len(df)} слотов -> {cfg.slots_path}")
    return df


def aggregate_frames(df, cfg):
    recs = []
    for _, g in df.groupby("frame", sort=False):
        P = g[["pred_x", "pred_y"]].to_numpy(float)
        n = len(P)
        tr = float(((P - P.mean(0)) ** 2).sum() / (n - 1)) / 2.0 if n >= 2 else 0.0
        canon = g[g.slot == cfg.data.canonical_slot]
        if not len(canon):
            canon = g.loc[[g.peak_prob.idxmax()]]
        r = canon.iloc[0].to_dict()
        r.update(ctx_n=n, ctx_spread=float(np.sqrt(max(tr, 0.0))), ctx_var_tr=2.0 * tr,
                 ctx_prob_std=float(g.peak_prob.std(ddof=0)),
                 ctx_gate_std=float(g.gate_at_peak.std(ddof=0)),
                 ctx_slot_mix=int(g.slot.nunique()),
                 scale_px=float(np.mean([r["sx"], r["sy"]])))
        recs.append(r)
    out = (pd.DataFrame(recs).sort_values(["match", "rally", "frame_id"])
           .reset_index(drop=True))
    out.to_parquet(cfg.frames_path, index=False)
    print(f"[данные] {len(out)} кадров -> {cfg.frames_path}")
    return out


def dataset_stats(frames):
    g = frames.groupby("match")
    t = pd.DataFrame(dict(frames=g.size(), visible=g.vis.sum(),
                          in_frame=g.status.apply(lambda s: int((s == "in").sum())),
                          out_frame=g.status.apply(lambda s: int((s == "out").sum()))))
    t["share_visible"] = t.visible / t.frames
    t.loc["Итого"] = t.sum()
    t.loc["Итого", "share_visible"] = t.loc["Итого", "visible"] / t.loc["Итого", "frames"]
    return t.reset_index().rename(columns={"index": "match"})