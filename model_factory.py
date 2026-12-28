import importlib
import os
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CFG = dict(
    type="TrackNetV5",
    backbone=dict(type="TrackNetV2Backbone", in_channels=13),
    neck=dict(type="TrackNetV2Neck"),
    head=dict(type="R_STRHead", in_channels=64, out_channels=3,
              img_size=(288, 512), patch_size=16, embed_dim=256,
              num_transformer_layers=4, num_transformer_heads=2,
              IsDraft=False, dropout=True),
)

SKIP_DIRS = {".venv", "venv", "env", "__pycache__", ".git", ".idea", ".vscode",
             ".gigacode_vsc", "volleyball_dataset", "work_dir", "work_dirs",
             "v5uq_out", "data", "datasets", "gts", "node_modules", "build", "dist"}
SKIP_FILES = {"model_factory.py", "setup.py", "predict.py", "test.py", "train.py",
              "__init__.py"}


def _skip(p: Path):
    return any(part in SKIP_DIRS or part.startswith(".") for part in p.parts)


def _find_builders():
    return [p for p in ROOT.rglob("builder.py") if not _skip(p)]


def _to_dotted(path: Path):
    return ".".join(path.relative_to(ROOT).with_suffix("").parts)


def _register_all(verbose=True):
    ok, fail = [], []
    for p in sorted(ROOT.rglob("*.py")):
        if _skip(p) or p.name in SKIP_FILES:
            continue
        mod = _to_dotted(p)
        if not mod or mod.split(".")[0] == "v5uq":
            continue
        try:
            importlib.import_module(mod)
            ok.append(mod)
        except Exception as e:
            fail.append((mod, f"{type(e).__name__}: {e}"))
    if verbose:
        print(f"[reg] импортировано {len(ok)}, ошибок {len(fail)}")
        for m, e in fail[:15]:
            print(f"      FAIL {m}: {e}")
    return ok, fail


def _builder(verbose=True):
    env = os.environ.get("V5UQ_BUILDER")
    if env:
        try:
            return importlib.import_module(env)
        except Exception as e:
            print(f"[builder] V5UQ_BUILDER={env} -> {type(e).__name__}: {e}")

    hits = _find_builders()
    if verbose:
        print(f"[builder] найдено builder.py: {len(hits)}")
        for h in hits:
            print(f"      {h.relative_to(ROOT)}  ->  {_to_dotted(h)}")
    if not hits:
        raise ImportError(f"builder.py не найден под {ROOT}")

    _register_all(verbose)

    errors = []
    for h in hits:
        name = _to_dotted(h)
        try:
            m = importlib.import_module(name)
            if hasattr(m, "MODELS"):
                if verbose:
                    keys = list(getattr(m.MODELS, "_module_dict", {}).keys())
                    print(f"[builder] OK: {name}; MODELS={keys}")
                return m
            errors.append(f"{name}: нет атрибута MODELS")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")

    raise ImportError("builder найден, но MODELS недоступен:\n  " + "\n  ".join(errors))


def _reg_get(reg, name):
    for meth in ("get", "get_module", "get_class"):
        f = getattr(reg, meth, None)
        if callable(f):
            try:
                obj = f(name)
                if obj is not None:
                    return obj
            except Exception:
                pass
    try:
        obj = reg[name]
        if obj is not None:
            return obj
    except Exception:
        pass
    for attr in ("_module_dict", "module_dict", "_registry", "_modules"):
        d = getattr(reg, attr, None)
        if isinstance(d, dict) and name in d:
            return d[name]
    raise KeyError(f"'{name}' не найден в реестре")


def build_model(verbose=True):
    b = _builder(verbose)
    cfg = dict(CFG)
    cls = _reg_get(b.MODELS, cfg.pop("type"))

    try:
        return cls(**cfg)
    except Exception as e:
        if verbose:
            print(f"[build] прямая сборка: {type(e).__name__}: {e} -> собираю компоненты")
        parts = {k: getattr(b, fn)(cfg[k]) for k, fn in
                 (("backbone", "build_backbone"),
                  ("neck", "build_neck"),
                  ("head", "build_head"))}
        return cls(**parts)


def load_trained(ckpt_path, device="cuda"):
    m = build_model()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    keys = set(m.state_dict())
    for pref in ("module.", "model."):
        if sd and all(k.startswith(pref) for k in sd) and any(
                k[len(pref):] in keys for k in sd):
            sd = {k[len(pref):]: v for k, v in sd.items()}
            print(f"[factory] снят префикс '{pref}'")
            break

    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing:
        print(f"[factory] MISSING ({len(missing)}): {missing[:12]}")
    if unexpected:
        print(f"[factory] UNEXPECTED ({len(unexpected)}): {unexpected[:12]}")
    if not missing and not unexpected:
        print("[factory] weights loaded")

    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"[factory] params={n:.2f}M")
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    return m.to(dev).eval()


if __name__ == "__main__":
    print(f"ROOT = {ROOT}")
    print(f"cwd  = {Path.cwd()}")
    try:
        m = build_model().eval()
        print(f"[ok] {type(m).__name__}, "
              f"{sum(p.numel() for p in m.parameters())/1e6:.2f}M params")
        h = getattr(m, "head", None)
        if h is not None:
            print("[ok] head children:", [n for n, _ in h.named_children()])

        with torch.no_grad():
            out = m(torch.zeros(1, 9, 288, 512))
        out = out[0] if isinstance(out, (tuple, list)) else out
        print(f"[fwd] shape={tuple(out.shape)} "
              f"range=[{out.min():.3f}, {out.max():.3f}]")

        need = ("draft_head", "fusion_layer", "final_sigmoid")
        ok = hasattr(m, "mdd") and h is not None and all(
            hasattr(h, n) for n in need)
        print("[hooks]", "all finded" if ok
              else f"need mdd + head.{need}")
    except Exception:
        traceback.print_exc()