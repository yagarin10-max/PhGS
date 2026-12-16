"""Checks for the pruning masks (run: python tests/test_pruning.py, or pytest).

* misc.pruning (Flash3D / Niagara): Eq. (1) score, keep count, determinism,
  observed-first selection, RM keeps the IM's per-layer counts.
* SHARP pipeline: same score definition as misc.pruning, same keep count,
  RM per-layer counts. Skipped if ml-sharp is not installed.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from misc.pruning import (edge_map, importance_score, observed_indices,  # noqa: E402
                          random_layer_matched_mask, select_mask)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _flash3d_like(B=1, K=2, H=64, W=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    opacity = torch.rand(B * K, 1, H, W, generator=g).to(DEV)
    rgb = torch.rand(B, 3, H, W, generator=g).to(DEV)
    return opacity, edge_map(rgb)


def test_score_eq1():
    opacity, edge = _flash3d_like()
    s = importance_score("edge_opacity", opacity, edge, None, 2, 2.0)
    ref = (edge.clamp(min=1e-8).repeat(2, 1, 1, 1) * 2.0 + opacity.clamp(min=1e-8)).clamp(min=1e-8)
    assert torch.allclose(s, ref)


def test_select_count_and_determinism():
    opacity, edge = _flash3d_like()
    s = importance_score("edge_opacity", opacity, edge, None, 2, 2.0).view(1, -1)
    m1 = select_mask(s, 0.5, ["frame0"])
    m2 = select_mask(s, 0.5, ["frame0"])
    m3 = select_mask(s, 0.5, ["frame1"])
    assert int(m1.sum()) == int(s.numel() * 0.5)
    assert torch.equal(m1, m2) and not torch.equal(m1, m3)


def test_observed_first():
    K, H, W, pad = 2, 64, 96, 8
    opacity, edge = _flash3d_like(K=K, H=H, W=W)
    s = importance_score("edge_opacity", opacity, edge, None, K, 2.0).view(1, -1)
    obs, out = observed_indices(K, H, W, pad, DEV)
    r_small = 0.5 * obs.numel() / s.numel()
    m = select_mask(s, r_small, ["f"], observed=(obs, out))
    assert int(m[0, out].sum()) == 0                       # budget fits inside the image
    m = select_mask(s, 0.9, ["f"], observed=(obs, out))
    assert bool(m[0, obs].all())                           # image first, rest from padding
    # observed=None equals a single group covering everything
    assert torch.equal(select_mask(s, 0.5, ["f"]),
                       select_mask(s, 0.5, ["f"], observed=(torch.arange(s.numel(), device=DEV),)))


def test_rm_layer_counts():
    K, H, W = 2, 64, 96
    opacity, edge = _flash3d_like(K=K, H=H, W=W)
    s = importance_score("edge_opacity", opacity, edge, None, K, 2.0).view(1, -1)
    im = select_mask(s, 0.5, ["f"]).view(1, K, H, W)
    rm = random_layer_matched_mask(im).bool()
    for k in range(K):
        assert int(rm[0, k].sum()) == int(im[0, k].sum())
    assert not torch.equal(rm, im)


def test_sharp_matches():
    try:
        from sharp.utils.gaussians import Gaussians3D
        from models.sharp.sharp_rnn import SharpRNNPipeline
    except ImportError:
        print("  (skipped: ml-sharp not installed)")
        return
    S, NL = SharpRNNPipeline.SHARP_OUTPUT_RES, SharpRNNPipeline.NUM_LAYERS
    LAYER, N = S * S, NL * S * S
    g = torch.Generator().manual_seed(0)
    img = torch.rand(1, 3, 360, 640, generator=g).to(DEV)
    gauss = Gaussians3D(
        mean_vectors=torch.rand(1, N, 3, generator=g).to(DEV) + 1.0,
        singular_values=torch.rand(1, N, 3, generator=g).to(DEV) * 0.01 + 1e-3,
        quaternions=F.normalize(torch.rand(1, N, 4, generator=g), dim=-1).to(DEV),
        colors=torch.rand(1, N, 3, generator=g).to(DEV),
        opacities=torch.rand(1, N, generator=g).to(DEV).clamp(1e-4, 1 - 1e-4),
    )

    def run(mask):
        pipe = SharpRNNPipeline(nn.Linear(1, 1), keep_ratio=0.5, mask=mask, edge_weight=2.0).to(DEV).eval()
        with torch.no_grad():
            pipe.forward_from_gaussians(gauss, img, f_px=500.0, n_iterations=0)
        return pipe.last_mask_info

    im = run("im")
    edge = edge_map(F.interpolate(img, size=(S, S), mode="bilinear", align_corners=True))
    ref = importance_score("edge_opacity", gauss.opacities.view(NL, 1, S, S), edge, None, NL, 2.0)
    assert (ref.reshape(1, N) - im["importance"]).abs().max().item() < 1e-6
    assert int(im["mask_flat"].sum()) == int(N * 0.5)
    rm = run("rm")
    for i in range(NL):
        sl = slice(i * LAYER, (i + 1) * LAYER)
        assert int(rm["mask_flat"][0, sl].sum()) == int(im["mask_flat"][0, sl].sum())
    try:
        SharpRNNPipeline(nn.Linear(1, 1), keep_ratio=0.5, mask="both_edge_opacity")
        raise AssertionError("invalid mask name was accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK  {t.__name__}")
    print(f"=== {len(tests)} passed ===")
