from __future__ import annotations
import copy, json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

GROUPS = ("prob", "curv", "mdd", "delta", "blob", "mimo")


@dataclass
class CenterCfg:
    kind: str = "wcentroid"      # wcentroid | centroid | subpix | argmax
    threshold: int = 127
    fallback: str = "subpix"


@dataclass
class ShapeCfg:
    kind: str = "mix"            # iso | curv | blob | mdd | mix
    weights: Tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    kappa: float = 6.0
    rho_max: float = 8.0
    eig_floor: float = 1e-3
    cond_max: float = 50.0
    optimize: bool = False
    opt_l2: float = 0.0


@dataclass
class ScaleCfg:
    kind: str = "mean"           # const | mean | quantile
    target: str = "radial"       # radial: d_M(y, y_hat; S~) | euclid: ||y - y_hat||
    floor: float = 0.2
    const: float = 1.0
    quantile: float = 0.9
    n_estimators: int = 300
    lr: float = 0.05
    max_depth: int = 4
    num_leaves: int = 15
    min_child_samples: int = 30
    features: Tuple[str, ...] = GROUPS


@dataclass
class SelectCfg:
    corr: float = 0.90
    repeats: int = 5
    min_features: int = 8


@dataclass
class CalibCfg:
    kind: str = "split"          # none | split | cqr | mondrian | weighted | aci
    alpha: float = 0.05
    strata: Tuple[str, ...] = ("mdd_mu", "res_share")
    n_bins: Tuple[int, ...] = (3, 1)
    min_stratum: int = 100
    clip_q: float = 0.99
    gamma: float = 0.005
    cqr_quantile: Optional[float] = None      # None -> 1 - alpha


@dataclass
class DataCfg:
    data_dir: Path = Path(".")
    csv_paths: Tuple[str, ...] = ("labels_context_val.csv",)
    net_hw: Tuple[int, int] = (288, 512)
    win_radius: int = 8
    peak_ksize: int = 5
    n_top_peaks: int = 3
    canonical_slot: int = 1


@dataclass
class EvalCfg:
    scheme: str = "lomo"         # lomo — основной протокол; random — вспомогательный
    n_cal_matches: int = 1
    alphas: Tuple[float, ...] = (0.20, 0.10, 0.05, 0.01)
    rc_alpha: float = 0.05
    fixed_radius_px: float = 5.0
    tol_px: float = 4.0
    seed: int = 42
    random_test_frac: float = 0.25


@dataclass
class UQConfig:
    data: DataCfg = field(default_factory=DataCfg)
    center: CenterCfg = field(default_factory=CenterCfg)
    shape: ShapeCfg = field(default_factory=ShapeCfg)
    scale: ScaleCfg = field(default_factory=ScaleCfg)
    select: SelectCfg = field(default_factory=SelectCfg)
    calib: CalibCfg = field(default_factory=CalibCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    checkpoint: Path = Path("best_model.pth")
    out_dir: Path = Path("uq_out")
    device: str = "cuda"
    batch_size: int = 8
    num_workers: int = 0
    _fixed_radius: bool = False

    def __post_init__(self):
        self.data.data_dir = Path(self.data.data_dir)
        self.checkpoint, self.out_dir = Path(self.checkpoint), Path(self.out_dir)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["data"]["data_dir"] = str(self.data.data_dir)
        d["checkpoint"], d["out_dir"] = str(self.checkpoint), str(self.out_dir)
        return d

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                              encoding="utf-8")

    @property
    def features_dir(self) -> Path: return self.out_dir / "features"
    @property
    def slots_path(self) -> Path: return self.features_dir / "slots.parquet"
    @property
    def frames_path(self) -> Path: return self.features_dir / "frames.parquet"


PRESETS: Dict[str, Dict[str, Any]] = {
    "fixed_circle":  {"scale.kind": "const", "calib.kind": "none", "_fixed_radius": True},
    "iso_split":     {"shape.kind": "iso", "scale.kind": "const"},
    "laplace_chi2":  {"center.kind": "subpix", "shape.kind": "curv", "calib.kind": "none"},
    "laplace_split": {"center.kind": "subpix", "shape.kind": "curv", "scale.kind": "const"},
    "mean_split":    {"shape.kind": "iso"},
    "ours":          {},
    "ours_opt":      {"shape.optimize": True},
    "ours_cqr":      {"scale.kind": "quantile", "calib.kind": "cqr"},
    "ours_mondrian": {"calib.kind": "mondrian"},
    "ours_weighted": {"calib.kind": "weighted"},
    "ours_aci":      {"calib.kind": "aci"},
    "shape_curv":    {"shape.kind": "curv"},
    "shape_blob":    {"shape.kind": "blob"},
    "shape_mdd":     {"shape.kind": "mdd"},
}
ORDER = list(PRESETS)


def _apply(cfg: UQConfig, spec: Dict[str, Any]):
    for k, v in spec.items():
        if "." in k:
            sec, key = k.split(".", 1)
            setattr(getattr(cfg, sec), key, v)
        else:
            setattr(cfg, k, v)


def make_config(preset: str = "ours", **overrides) -> UQConfig:
    if preset not in PRESETS:
        raise KeyError(f"неизвестный пресет {preset!r}; есть: {sorted(PRESETS)}")
    cfg = UQConfig()
    _apply(cfg, copy.deepcopy(PRESETS[preset]))
    _apply(cfg, overrides)
    return cfg