"""Strip a full training checkpoint down to the RRM weights.

Training checkpoints store the whole ``GaussianPredictor`` state (frozen backbone
+ RRM) plus the optimiser state. The backbone is frozen and identical to the
public pretrained weights, so the released checkpoint only needs the RRM:

    recurrent_module.*, z_proj.*, rgb_norm.*, feat_norm.*, vgg_features.*

At load time the backbone is loaded from ``pretrain_ckpt`` first, then this
RRM-only checkpoint on top (see ``GaussianPredictor.load_model``).

Usage:
    python tools/convert_rrm_ckpt.py <full_ckpt.pth or checkpoints/> <out.pth> \
        [--pretrain <backbone_ckpt.pth>]

With ``--pretrain`` the script also checks that every backbone tensor shared by
the two checkpoints is identical, i.e. that dropping it loses nothing.
"""
import argparse
from pathlib import Path

import torch

RRM_PREFIXES = ("recurrent_module.", "z_proj.", "rgb_norm.", "feat_norm.", "vgg_features.")


def _resolve(path):
    path = Path(path)
    if path.is_dir():
        path = sorted(path.glob("model_*.pth"))[-1]
    return path


def _remap_niagara(key):
    # Official Niagara checkpoints use the Flash3D prefix for their encoder.
    prefix = "models.unidepth_extended."
    return "models.niagara_encoder." + key[len(prefix):] if key.startswith(prefix) else key


def check_backbone(full_sd, pretrain_sd):
    """Return (n_compared, n_different, max_abs_diff) over shared backbone keys."""
    if any(k.startswith("models.niagara_encoder.") for k in full_sd):
        pretrain_sd = {_remap_niagara(k): v for k, v in pretrain_sd.items()}
    n, n_diff, max_diff = 0, 0, 0.0
    for k, v in full_sd.items():
        if not k.startswith("models.") or k not in pretrain_sd:
            continue
        w = pretrain_sd[k]
        if v.shape != w.shape:
            n_diff += 1
            print(f"  shape mismatch: {k} {tuple(v.shape)} vs {tuple(w.shape)}")
            continue
        n += 1
        if v.numel():
            d = (v.float() - w.float()).abs().max().item()
            if d > 0:
                n_diff += 1
            max_diff = max(max_diff, d)
    return n, n_diff, max_diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="full training checkpoint (.pth) or its checkpoints/ directory")
    ap.add_argument("dst", help="output RRM-only checkpoint")
    ap.add_argument("--pretrain", help="backbone checkpoint to verify the dropped weights against")
    args = ap.parse_args()

    src = _resolve(args.src)
    ckpt = torch.load(src, map_location="cpu")
    sd = ckpt["model"]
    rrm = {k: v for k, v in sd.items() if k.startswith(RRM_PREFIXES)}
    dropped = [k for k in sd if k not in rrm]
    if not any(k.startswith("recurrent_module.") for k in rrm):
        raise SystemExit(f"{src}: no recurrent_module.* keys; not an RRM checkpoint")
    print(f"{src}: {len(sd)} keys -> keep {len(rrm)} RRM keys, drop {len(dropped)}")

    if args.pretrain:
        pre = torch.load(_resolve(args.pretrain), map_location="cpu")["model"]
        n, n_diff, max_diff = check_backbone(sd, pre)
        print(f"backbone check vs {args.pretrain}: compared {n}, different {n_diff}, max |diff| {max_diff}")
        if n_diff:
            raise SystemExit("backbone weights differ from the pretrained checkpoint; refusing to drop them")

    out = {"model": rrm, "version": "rrm-1.0", "step": ckpt.get("step"), "source": src.name}
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)
    mb = Path(args.dst).stat().st_size / 2**20
    print(f"saved {args.dst} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
