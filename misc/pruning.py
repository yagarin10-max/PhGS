"""Importance-score-based pruning (Sec. 3.1 of the paper).

For every Gaussian layer k and pixel i of the backbone's pixel grid we compute

    S_{k,i} = lambda_edge * E_i + lambda_op * alpha_{k,i}          (Eq. 1)

with E the normalised Laplacian edge response of the source image, alpha the
predicted opacity, lambda_edge = ``prune.edge_weight`` and lambda_op = 1. We then
keep m = floor(r * H * W * K) Gaussians (r = ``prune.keep_ratio``):

* ``prune.mask = im``  Importance Mask: sample m Gaussians without replacement
  with probability proportional to S (``prune.selection = sample``, used in the
  paper) or take the m highest scores (``topk``).
* ``prune.mask = rm``  Random Mask: same number of Gaussians per layer as the IM,
  chosen uniformly at random (controlled baseline).

``prune.observed_only`` gives priority to Gaussians anchored at source-image
pixels: Flash3D and Niagara predict Gaussians on a grid padded beyond the image
border (``dataset.pad_border_aug``). If the budget exceeds the number of
in-image Gaussians, the remainder is taken from the padding with the same rule.

``prune.score`` selects the score for the ablation of Table 5:
``edge_opacity`` (Eq. 1), ``edge``, ``opacity`` or ``entropy``. The last is the
SparseSplat local image entropy.

Sampling is deterministic per source image: the generator is seeded with the MD5
of the frame id (``prune.seed_offset`` shifts the seed for repeated trials).
"""
import hashlib

import torch
import torch.nn.functional as F

MASKS = ("im", "rm")
SCORES = ("edge_opacity", "edge", "opacity", "entropy")
SELECTIONS = ("sample", "topk")


def check_prune_cfg(prune_cfg):
    """Validate the ``prune`` config group."""
    if prune_cfg.mask not in MASKS:
        raise ValueError(f"prune.mask must be one of {MASKS}, got {prune_cfg.mask!r}")
    if prune_cfg.score not in SCORES:
        raise ValueError(f"prune.score must be one of {SCORES}, got {prune_cfg.score!r}")
    if prune_cfg.selection not in SELECTIONS:
        raise ValueError(f"prune.selection must be one of {SELECTIONS}, got {prune_cfg.selection!r}")
    if not 0.0 < float(prune_cfg.keep_ratio) <= 1.0:
        raise ValueError(f"prune.keep_ratio must be in (0, 1], got {prune_cfg.keep_ratio}")
    for r in (prune_cfg.get("train_keep_ratios", None) or []):
        if not 0.0 < float(r) <= 1.0:
            raise ValueError(f"prune.train_keep_ratios must be in (0, 1], got {r}")


# --------------------------------------------------------------------------
# Image priors
# --------------------------------------------------------------------------

def edge_map(rgb):
    """Laplacian edge response E, L1 over RGB, min-max normalised per image.

    Args:
        rgb: [B, 3, H, W] in [0, 1]
    Returns:
        [B, 1, H, W] in [0, 1]
    """
    B, C, H, W = rgb.shape
    kernel = torch.tensor([[[[0.0, 1.0, 0.0],
                             [1.0, -4.0, 1.0],
                             [0.0, 1.0, 0.0]]]],
                          dtype=torch.float32, device=rgb.device).repeat(C, 1, 1, 1)
    lap = F.conv2d(rgb, kernel, padding=1, groups=C)
    lap = torch.linalg.vector_norm(lap, ord=1, dim=1, keepdim=True)
    return _minmax_per_image(lap)


def local_entropy_map(rgb, window=7, n_bins=256, eps=1e-12):
    """Local image entropy (SparseSplat): Shannon entropy of the grey-level
    histogram in a ``window`` x ``window`` neighbourhood, min-max normalised.

    Args:
        rgb: [B, 3, H, W] in [0, 1]
    Returns:
        [B, 1, H, W] in [0, 1]
    """
    gray = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).clamp(0.0, 1.0)
    q = (gray * (n_bins - 1)).round().long().clamp(0, n_bins - 1)
    one_hot = F.one_hot(q, num_classes=n_bins).permute(0, 3, 1, 2).float()
    probs = F.avg_pool2d(one_hot, kernel_size=window, stride=1, padding=window // 2)
    entropy = -(probs * torch.log(probs + eps)).sum(dim=1, keepdim=True)
    return _minmax_per_image(entropy)


def _minmax_per_image(x, eps=1e-8):
    B = x.shape[0]
    x_min = x.view(B, -1).min(dim=1)[0].view(B, 1, 1, 1)
    x_max = x.view(B, -1).max(dim=1)[0].view(B, 1, 1, 1)
    return (x - x_min) / (x_max - x_min + eps)


# --------------------------------------------------------------------------
# Importance score
# --------------------------------------------------------------------------

def importance_score(score, opacity, edge, entropy, n_layers, edge_weight):
    """Per-Gaussian importance score S. The same formula is used for all layers.

    Args:
        score: one of SCORES
        opacity: [B*K, 1, H, W] predicted opacity alpha
        edge: [B, 1, H, W] edge map E
        entropy: [B, 1, H, W] entropy map, or None unless score == "entropy"
        n_layers: K (Gaussians per pixel)
        edge_weight: lambda_edge
    Returns:
        [B*K, 1, H, W], clamped to >= 1e-8
    """
    B = edge.shape[0]
    alpha = opacity.clamp(min=1e-8)
    per_image = {
        "edge_opacity": None,
        "edge": edge.clamp(min=1e-8),
        "opacity": None,
        "entropy": entropy.clamp(min=1e-8) if entropy is not None else None,
    }[score]
    if score == "entropy" and per_image is None:
        raise ValueError("score='entropy' requires the entropy map")
    if score == "opacity":
        out = alpha.clone()
    elif score == "edge_opacity":
        e = edge.clamp(min=1e-8).repeat_interleave(n_layers, dim=0)   # [B*K, 1, H, W]
        out = e * edge_weight + alpha
    else:
        out = per_image.repeat_interleave(n_layers, dim=0).clone()
    assert out.shape[0] == B * n_layers
    return out.clamp(min=1e-8)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def _seeded_generator(image_id, device, seed_offset=0):
    seed = int(hashlib.md5(str(image_id).encode("utf-8")).hexdigest(), 16)
    seed = (seed + int(seed_offset) * 1_000_003) % (2 ** 31 - 1)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return gen


def observed_indices(n_layers, H, W, pad, device):
    """Flat indices of Gaussians inside the source image and in the padding."""
    inner = torch.zeros(n_layers, H, W, dtype=torch.bool, device=device)
    if pad > 0:
        inner[:, pad:H - pad, pad:W - pad] = True
    else:
        inner[:] = True
    inner = inner.view(-1)
    return inner.nonzero(as_tuple=True)[0], (~inner).nonzero(as_tuple=True)[0]


def select_mask(score, keep_ratio, image_ids, observed=None, topk=False, seed_offset=0):
    """Keep floor(keep_ratio * N) Gaussians per image.

    Args:
        score: [B, N] importance scores (> 0)
        keep_ratio: r
        image_ids: B frame identifiers (sampling seeds)
        observed: optional (in_image_idx, padding_idx) from observed_indices();
                  in-image Gaussians are selected first.
        topk: hard top-k instead of weighted sampling without replacement
    Returns:
        [B, N] bool mask
    """
    B, N = score.shape
    device = score.device
    num_keep = int(N * keep_ratio)
    if observed is None:
        groups = (torch.arange(N, device=device),)
    else:
        groups = observed
    mask = torch.zeros(B, N, dtype=torch.bool, device=device)
    for b in range(B):
        gen = _seeded_generator(image_ids[b], device, seed_offset)
        remaining = num_keep
        for idx in groups:
            k = min(remaining, idx.numel())
            remaining -= k
            if k <= 0:
                continue
            sub = score[b, idx].clamp(min=1e-8)
            if k >= idx.numel():
                sel = torch.arange(idx.numel(), device=device)
            elif topk:
                sel = torch.topk(sub, k).indices
            else:
                sel = torch.multinomial(sub, num_samples=k, replacement=False, generator=gen)
            mask[b].scatter_(0, idx[sel], True)
    return mask


def random_layer_matched_mask(im_mask, pad=0, seed_offset=0):
    """Random Mask (RM): per layer, keep as many Gaussians as the IM, at random.

    Args:
        im_mask: [B, K, H, W] bool Importance Mask
        pad: if > 0, in-image Gaussians are chosen first (as for the IM)
    Returns:
        [B, K, H, W] float mask
    """
    B, K, H, W = im_mask.shape
    device = im_mask.device
    mask = torch.zeros((B, K, H, W), device=device)
    if pad > 0:
        inner = torch.zeros((H, W), dtype=torch.bool, device=device)
        inner[pad:H - pad, pad:W - pad] = True
        obs_idx = inner.view(-1).nonzero(as_tuple=True)[0]
        out_idx = (~inner.view(-1)).nonzero(as_tuple=True)[0]
    else:
        obs_idx = out_idx = None
    for b in range(B):
        # The seed depends on the IM itself (bytes of the mask), so RM is
        # deterministic per scene. Kept bit-for-bit for reproducibility.
        mask_bytes = im_mask[b].cpu().numpy().tobytes()
        for c in range(K):
            rho = im_mask[b, c].float().mean().item()
            n_keep = max(1, min(int(round(rho * H * W)), H * W))
            seed = int(hashlib.md5(mask_bytes).hexdigest(), 16 + c)
            seed = (seed + int(seed_offset) * 1_000_003) % (2 ** 32)
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            flat_prob = torch.rand((H, W), generator=gen, device=device).view(-1)
            flat_mask = torch.zeros_like(flat_prob)
            if obs_idx is None:
                flat_mask[torch.topk(flat_prob, n_keep).indices] = 1.0
            else:
                k_obs = min(n_keep, obs_idx.numel())
                flat_mask[obs_idx[torch.topk(flat_prob[obs_idx], k_obs).indices]] = 1.0
                if n_keep > k_obs:
                    sel = torch.topk(flat_prob[out_idx], n_keep - k_obs).indices
                    flat_mask[out_idx[sel]] = 1.0
            mask[b, c] = flat_mask.view(H, W)
    return mask


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def compute_prune_mask(cfg, base_outputs, inputs, keep_ratio=None):
    """Pruning mask from the unmasked backbone prediction.

    Args:
        cfg: hydra config (uses ``cfg.prune`` and ``cfg.dataset.pad_border_aug``)
        base_outputs: ``GaussianPredictor.predict_base`` outputs
        inputs: batch dict (source image and frame ids)
        keep_ratio: overrides ``cfg.prune.keep_ratio`` (krMix training)
    Returns:
        mask: [B, K, 1, H, W] bool, stored as ``inputs[("prune_mask", 0)]``
        diag: intermediate tensors for optional diagnostics
    """
    p = cfg.prune
    opacity = base_outputs["gauss_opacity"]                  # [B*K, 1, H, W]
    rgb = inputs[("color", 0, 0)]
    B = rgb.shape[0]
    K = opacity.shape[0] // B
    H, W = opacity.shape[2:]

    # The Gaussian grid is padded beyond the image; replicate-pad the image to match.
    pad_h = (H - rgb.shape[2]) // 2
    pad_w = (W - rgb.shape[3]) // 2
    rgb_padded = F.pad(rgb, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
    edge = edge_map(rgb_padded)
    entropy = local_entropy_map(rgb_padded) if p.score == "entropy" else None
    score = importance_score(p.score, opacity, edge, entropy, K, p.edge_weight)

    image_ids = [fid.split("+")[-1] for fid in inputs[("frame_id", 0)]]
    pad = int(cfg.dataset.get("pad_border_aug", 0) or 0)
    observed = observed_indices(K, H, W, pad, opacity.device) if p.observed_only else None
    keep_ratio = p.keep_ratio if keep_ratio is None else keep_ratio
    mask = select_mask(score.view(B, -1), keep_ratio, image_ids, observed=observed,
                       topk=(p.selection == "topk"), seed_offset=p.seed_offset)
    mask = mask.view(B, K, H, W)
    if p.mask == "rm":
        mask = random_layer_matched_mask(mask, pad=pad if p.observed_only else 0,
                                         seed_offset=p.seed_offset).bool()

    diag = {"score": score, "edge": edge, "rgb_padded": rgb_padded, "opacity": opacity}
    return mask.unsqueeze(2), diag
