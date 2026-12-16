"""SHARP RNN full-dataset training (Hydra + Lightning Fabric).

Trains the PhGS recurrent refinement module on top of the frozen SHARP predictor,
with the same data, pruning and step-wise loss as train.py (Flash3D / Niagara).
No EMA.

Trainable: pipeline.recurrent_module / z_proj / rgb_norm / feat_norm

Usage:
    python train_sharp.py +experiment=sharp_re10k prune.keep_ratio=0.5
"""
from __future__ import annotations

import logging
import os
import random
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from lightning.fabric import Fabric
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.data import get_sparse_depth  # noqa: E402
from datasets.re10k_full import Re10KFullDataset, convert_re10k_poses  # noqa: E402
from misc.util import repo_path  # noqa: E402
from misc.logger import TensorBoardLogger  # noqa: E402
from sharp.cli.predict import DEFAULT_MODEL_URL, predict_image  # noqa: E402
from sharp.models import PredictorParams, create_predictor  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, unproject_gaussians  # noqa: E402
from sharp.utils.gsplat import GSplatRenderer  # noqa: E402

from models.sharp import SharpRNNPipeline  # noqa: E402


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


# ==========================================================================
# Dataset: source/target images at the original resolution, extrinsics and f_px
# ==========================================================================
def sharp_pair_collate(samples):
    """Collate that keeps `xyd` (variable number of points per sample) as a list.
    """
    xyd_list = [s.pop("xyd") for s in samples]
    batched = torch.utils.data.default_collate(samples)
    batched["xyd"] = xyd_list
    return batched


class SharpRe10KPairDataset(Dataset):
    """Source/target pairs for SHARP training, built on Re10KFullDataset.

    Returns the original-resolution images as uint8 arrays (SHARP's input format)
    and the camera information. For batch sizes > 1 during training, the rare
    samples (0.2%) whose size differs from REFERENCE_SIZE (640 x 360) are replaced
    by another index so that default_collate can stack the batch. No filtering
    for val/test.
    """

    REFERENCE_SIZE = (640, 360)   # (W, H)

    def __init__(self, cfg: DictConfig, split: str, max_frame_dist: int = 30):
        self.base = Re10KFullDataset(cfg, split=split)
        self.split = split
        self.max_frame_dist = max_frame_dist
        self.is_train = (split == "train")

    def __len__(self):
        return len(self.base._seq_key_src_idx_pairs)

    def _sample_tgt(self, src_idx: int, n_frames: int) -> int:
        """Random target frame within +-max_frame_dist of the source (as for Flash3D)."""
        lo = max(0, src_idx - self.max_frame_dist)
        hi = min(n_frames, src_idx + self.max_frame_dist + 1)
        candidates = [i for i in range(lo, hi) if i != src_idx]
        if not candidates:
            return (src_idx + 1) % n_frames
        return random.choice(candidates)

    def __getitem__(self, idx, _retries: int = 0):
        entry = self.base._seq_key_src_idx_pairs[idx]
        if self.is_train:
            seq_key, src_idx = entry
        else:
            # test entries: (seq_key, [src, tgt5, tgt10, tgtrand])
            seq_key, idxs = entry
            src_idx = idxs[0]

        chunk_path = self.base.scene_to_chunk_map.get(seq_key)
        chunk_data = torch.load(chunk_path, map_location="cpu")
        scene_data = next(item for item in chunk_data if item["key"] == seq_key)
        n_frames = len(scene_data["images"])

        if self.is_train:
            tgt_idx = self._sample_tgt(src_idx, n_frames)
        else:
            tgt_idx = idxs[1] if len(idxs) > 1 else (src_idx + 5) % n_frames

        # original-resolution uint8 image (SHARP input format)
        src_pil = self.base._load_image(scene_data, src_idx)
        tgt_pil = self.base._load_image(scene_data, tgt_idx)
        W, H = src_pil.size

        # batch-size > 1 training: resample entries whose size differs from REFERENCE_SIZE
        if self.is_train and (W, H) != self.REFERENCE_SIZE:
            if _retries >= 20:
                # practically impossible (0.002^20)
                raise RuntimeError(
                    f"Failed to sample REFERENCE_SIZE={self.REFERENCE_SIZE} after "
                    f"20 retries (last seen ({W}, {H}))."
                )
            return self.__getitem__(random.randrange(len(self)), _retries + 1)

        src_np = np.array(src_pil)
        tgt_np = np.array(tgt_pil)

        # focal length in pixels (fx_norm * W)
        f_px = float(scene_data["cameras"][src_idx][0].item() * W)

        # target extrinsics relative to the source camera
        all_c2w, _ = convert_re10k_poses(scene_data["cameras"])
        T_c2w_src = all_c2w[src_idx].float()
        T_c2w_tgt = all_c2w[tgt_idx].float()
        T_w2c_tgt = torch.linalg.inv(T_c2w_tgt)
        tgt_extrinsics = T_w2c_tgt @ T_c2w_src   # [4, 4]

        # Sparse COLMAP depth at the source view, used to align the arbitrary per-scene
        # COLMAP scale with SHARP's metric depth (see run_one_step).
        try:
            sparse_pcl = self.base._load_sparse_pcl(seq_key)
            all_c2w_np = all_c2w.numpy()
            w2c_matrices = np.linalg.inv(all_c2w_np)
            xyd = get_sparse_depth(
                {"poses": w2c_matrices}, (W, H), sparse_pcl, src_idx,
            )                                            # tensor [N, 3]
        except Exception:
            xyd = torch.empty((0, 3), dtype=torch.float32)

        return {
            "src_np": src_np,
            "tgt_np": tgt_np,
            "f_px": f_px,
            "tgt_extrinsics": tgt_extrinsics,
            "xyd": xyd,                  # [N, 3] (x_norm, y_norm, COLMAP depth), N varies
            "src_idx": src_idx,
            "tgt_idx": tgt_idx,
            "scene_id": seq_key,
            "H": int(H),
            "W": int(W),
        }


# ==========================================================================
# Loss
# ==========================================================================
class LossComputer:
    def __init__(self, device, mse_w=1.0, lpips_w=0.5, lpips_net="vgg"):
        self.mse_w = mse_w
        self.lpips_w = lpips_w
        self.lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type=lpips_net).to(device)
        self.lpips_fn.eval()
        for p in self.lpips_fn.parameters():
            p.requires_grad = False

    def per_view(self, rendered_srgb, gt_srgb):
        rendered_clamped = rendered_srgb.clamp(0, 1)
        gt_clamped = gt_srgb.clamp(0, 1)
        mse = F.mse_loss(rendered_clamped, gt_clamped)
        lp = self.lpips_fn(rendered_clamped * 2 - 1, gt_clamped * 2 - 1)
        return {"mse": mse, "lpips": lp, "total": self.mse_w * mse + self.lpips_w * lp}


def compute_total_loss(
    intermediate_outputs, renderer,
    src_extrinsics, tgt_extrinsics, intrinsics,
    src_gt, tgt_gt, H, W,
    loss_computer, gamma, T, tgt_w,
):
    """Step-wise loss: sum_t gamma^(T-t) (L_src(t) + tgt_w * L_tgt(t)), t = 1..T."""
    total = 0.0
    loss_dict = {"loss/mse": 0.0, "loss/lpips": 0.0}  # for logging
    for t in range(1, T + 1):  # t = 0 is the unrefined prediction
        gs = intermediate_outputs[t]
        rendered_src = renderer(
            gs, extrinsics=src_extrinsics, intrinsics=intrinsics,
            image_width=W, image_height=H,
        ).color
        rendered_tgt = renderer(
            gs, extrinsics=tgt_extrinsics, intrinsics=intrinsics,
            image_width=W, image_height=H,
        ).color
        loss_src = loss_computer.per_view(rendered_src, src_gt)
        loss_tgt = loss_computer.per_view(rendered_tgt, tgt_gt)
        weight_t = gamma ** (T - t)
        loss_dict["loss/mse"] += weight_t * (loss_src["mse"] + tgt_w * loss_tgt["mse"])
        loss_dict["loss/lpips"] += weight_t * (loss_src["lpips"] + tgt_w * loss_tgt["lpips"])
        
        total = total + weight_t * (loss_src["total"] + tgt_w * loss_tgt["total"])
    loss_dict["loss/total"] = total
    return total, loss_dict


# ==========================================================================
# SHARP predictor
# ==========================================================================
def load_sharp_predictor(checkpoint_path, device):
    if checkpoint_path is None:
        state_dict = torch.hub.load_state_dict_from_url(DEFAULT_MODEL_URL, progress=True)
    else:
        state_dict = torch.load(repo_path(checkpoint_path), weights_only=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    predictor.to(device)
    return predictor


# ==========================================================================
# Batched SHARP forward (training with batch size > 1)
# ==========================================================================
SHARP_INTERNAL_SHAPE = (1536, 1536)   # SHARP always resizes its input to this size


@torch.no_grad()
def predict_image_batched(predictor, src_np_list, f_px_list, device):
    """Batched version of sharp.cli.predict.predict_image.

    1. resize each image to 1536 x 1536 and stack -> [B, 3, 1536, 1536]
    2. run the predictor once on the batch
    3. unproject the Gaussians per image (apply_transform does not support a
       batched [B, 3, 3] matrix)
    4. stack back into one Gaussians3D with tensors [B, N, ...]

    Args:
        src_np_list: B images [H, W, 3] uint8 sRGB
        f_px_list:   B focal lengths (pixels)
    Returns:
        Gaussians3D with fields of shape [B, N, ...]
    """
    B = len(src_np_list)
    images_resized = []
    intrinsics_list = []
    disparities = []

    for src_np, f_px in zip(src_np_list, f_px_list):
        img_pt = torch.from_numpy(src_np.copy()).float().to(device).permute(2, 0, 1) / 255.0
        _, H, W = img_pt.shape
        img_resized = F.interpolate(
            img_pt[None], size=SHARP_INTERNAL_SHAPE,
            mode="bilinear", align_corners=True,
        )                                         # [1, 3, 1536, 1536]
        images_resized.append(img_resized)
        disparities.append(f_px / W)

        intrinsics = torch.tensor([
            [f_px, 0, W / 2, 0],
            [0, f_px, H / 2, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], device=device, dtype=torch.float32)
        intrinsics_resized = intrinsics.clone()
        intrinsics_resized[0] *= SHARP_INTERNAL_SHAPE[0] / W
        intrinsics_resized[1] *= SHARP_INTERNAL_SHAPE[1] / H
        intrinsics_list.append(intrinsics_resized)

    images_batched = torch.cat(images_resized, dim=0)                                  # [B, 3, 1536, 1536]
    disparities_batched = torch.tensor(disparities, device=device, dtype=torch.float32)

    # one batched forward pass
    gaussians_ndc = predictor(images_batched, disparities_batched)

    # per-image unprojection
    extrinsics = torch.eye(4, device=device, dtype=torch.float32)
    unproj_list = []
    for b in range(B):
        g_single = Gaussians3D(
            mean_vectors=gaussians_ndc.mean_vectors[b : b + 1],
            singular_values=gaussians_ndc.singular_values[b : b + 1],
            quaternions=gaussians_ndc.quaternions[b : b + 1],
            colors=gaussians_ndc.colors[b : b + 1],
            opacities=gaussians_ndc.opacities[b : b + 1],
        )
        g_unproj = unproject_gaussians(
            g_single, extrinsics, intrinsics_list[b], SHARP_INTERNAL_SHAPE,
        )
        unproj_list.append(g_unproj)

    return Gaussians3D(
        mean_vectors=torch.cat([g.mean_vectors for g in unproj_list], dim=0),
        singular_values=torch.cat([g.singular_values for g in unproj_list], dim=0),
        quaternions=torch.cat([g.quaternions for g in unproj_list], dim=0),
        colors=torch.cat([g.colors for g in unproj_list], dim=0),
        opacities=torch.cat([g.opacities for g in unproj_list], dim=0),
    )


# ==========================================================================
# Checkpoint
# ==========================================================================
def save_checkpoint(pipeline, optimizer, step, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # unwrap fabric.setup()
    raw = getattr(pipeline, "module", pipeline)
    torch.save({
        "step": step,
        "recurrent_module": raw.recurrent_module.state_dict(),
        "z_proj": raw.z_proj.state_dict(),
        "rgb_norm": raw.rgb_norm.state_dict(),
        "feat_norm": raw.feat_norm.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    LOGGER.info("Checkpoint saved: %s", path)


# ==========================================================================
# Target-view loss weight warm-up (same as Flash3D trainer._get_tgt_loss_weight)
# ==========================================================================
def get_tgt_loss_weight(step: int, cfg) -> float:
    """Target-view loss weight lambda_tgt with the warm-up used for Flash3D/Niagara:
    0 before loss.tgt_warmup_steps[0], 0.1 until loss.tgt_warmup_steps[1], then
    loss.tgt_weight."""
    final_w = float(cfg.loss.tgt_weight)
    if final_w <= 0.0:
        return 0.0
    stage1, stage2 = (int(x) for x in cfg.loss.tgt_warmup_steps)
    if step < stage1:
        return 0.0
    elif step < stage2:
        return 0.1
    return final_w


# ==========================================================================
# One training step
# ==========================================================================
def run_one_step(
    batch, pipeline, sharp_predictor, renderer, loss_computer,
    cfg, device, T, return_viz: bool = False, tgt_w: float = None,
    keep_ratio_override: float | None = None,
):
    """SHARP forward + pruning + RRM + step-wise source/target loss for one batch.

    Works for B >= 1 (for B > 1 all images share REFERENCE_SIZE, see the dataset).

    Args:
        tgt_w: TGT loss weight. None -> cfg.loss.tgt_weight.
        keep_ratio_override: keep ratio to use instead of pipeline.keep_ratio
    Returns:
        loss: scalar loss
        viz:  with return_viz, tensors for image logging (first batch element)
    """
    if tgt_w is None:
        tgt_w = float(cfg.loss.tgt_weight)

    # after default_collate: src_np / tgt_np [B, H, W, 3] uint8, f_px [B],
    # tgt_extrinsics [B, 4, 4]
    src_np_batch = batch["src_np"]                                  # [B, H, W, 3]
    tgt_np_batch = batch["tgt_np"]
    B = src_np_batch.shape[0]
    H = int(batch["H"][0].item())
    W = int(batch["W"][0].item())
    f_px_tensor = batch["f_px"].float().to(device)                  # [B]

    # [B, 3, H, W]
    src_pt = src_np_batch.float().permute(0, 3, 1, 2).to(device) / 255.0
    tgt_pt = tgt_np_batch.float().permute(0, 3, 1, 2).to(device) / 255.0

    # SHARP takes per-image numpy arrays
    src_np_list = [src_np_batch[b].cpu().numpy().astype(np.uint8) for b in range(B)]
    f_px_list = [float(batch["f_px"][b].item()) for b in range(B)]

    with torch.no_grad():
        if B == 1:
            # B = 1: plain predict_image
            gaussians_init = predict_image(sharp_predictor, src_np_list[0], f_px_list[0], device)
        else:
            gaussians_init = predict_image_batched(
                sharp_predictor, src_np_list, f_px_list, device,
            )

    # per-sample intrinsics (works for B = 1 too)
    intermediate_outputs = pipeline.forward_from_gaussians(
        gaussians_init, src_pt, f_px_tensor, n_iterations=T,
        keep_ratio_override=keep_ratio_override,
    )

    src_extrinsics = torch.eye(4, device=device).unsqueeze(0).expand(B, -1, -1).float()
    tgt_extrinsics = batch["tgt_extrinsics"].to(device).float().clone()   # [B, 4, 4]
    intrinsics = SharpRNNPipeline.make_pinhole_intrinsics(f_px_tensor, W, H).to(device)  # [B, 4, 4]

    # ---- Per-sample scale between COLMAP poses and SHARP's metric Gaussians ----
    # geometric mean of SHARP_z / COLMAP_z from the sparse points, applied to the
    # target translation only (as Flash3D does).
    xyd_list = batch.get("xyd", None)
    if xyd_list is not None:
        for b in range(B):
            xyd_b = xyd_list[b]
            scale_b = SharpRNNPipeline.estimate_pose_scale_from_sparse_pcl(
                gaussians_init, xyd_b, W=W, H=H, sample_b=b,
            )
            tgt_extrinsics[b, :3, 3] = tgt_extrinsics[b, :3, 3] * scale_b

    loss, loss_dict = compute_total_loss(
        intermediate_outputs, renderer,
        src_extrinsics, tgt_extrinsics, intrinsics,
        src_gt=src_pt, tgt_gt=tgt_pt, H=H, W=W,
        loss_computer=loss_computer,
        gamma=cfg.loss.gamma, T=T,
        tgt_w=tgt_w,
    )

    viz = None
    if return_viz:
        viz = {
            "intermediate_outputs": intermediate_outputs,
            "src_pt": src_pt,
            "tgt_pt": tgt_pt,
            "src_extrinsics": src_extrinsics,
            "tgt_extrinsics": tgt_extrinsics,
            "intrinsics": intrinsics,
            "H": H, "W": W,
        }
    return loss, loss_dict, viz


# ==========================================================================
# Validation
# ==========================================================================
@torch.no_grad()
def run_validation(
    val_loader, pipeline, sharp_predictor, renderer, loss_computer,
    cfg, device, T_eval, max_batches=50, return_viz=True, tgt_w=None,
):
    """Run validation and return loss + per-view metrics dict.

    Metrics computed at the final RNN step (T=T_eval) for SRC and TGT views:
        val/loss        — mean total loss (existing behavior)
        val/loss/mse    — mean weighted MSE component
        val/loss/lpips  — mean weighted LPIPS component
        val/psnr/src    — PSNR from final-step SRC rendering
        val/psnr/tgt    — PSNR from final-step TGT rendering

    tgt_w: current target-view loss weight (None: cfg.loss.tgt_weight).
    """
    pipeline.eval()
    losses = []
    mse_components = []
    lpips_components = []
    mse_src_finals = []
    mse_tgt_finals = []
    val_viz = None

    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        loss, loss_dict, viz = run_one_step(
            batch, pipeline, sharp_predictor, renderer, loss_computer,
            cfg, device, T=T_eval, return_viz=True,   # need viz for final-step rendering
            tgt_w=tgt_w,
        )
        if i == 0 and return_viz:
            val_viz = viz

        losses.append(float(loss.item()))
        if "loss/mse" in loss_dict:
            mse_components.append(float(loss_dict["loss/mse"]))
        if "loss/lpips" in loss_dict:
            lpips_components.append(float(loss_dict["loss/lpips"]))

        # Final-step rendering for PSNR (T=T_eval). Re-render is cheap (1 pair) vs
        # threading metrics through compute_total_loss.
        if viz is not None:
            gs_final = viz["intermediate_outputs"][T_eval]
            rendered_src = renderer(
                gs_final, extrinsics=viz["src_extrinsics"], intrinsics=viz["intrinsics"],
                image_width=viz["W"], image_height=viz["H"],
            ).color.clamp(0, 1)
            rendered_tgt = renderer(
                gs_final, extrinsics=viz["tgt_extrinsics"], intrinsics=viz["intrinsics"],
                image_width=viz["W"], image_height=viz["H"],
            ).color.clamp(0, 1)
            mse_src_finals.append(float(F.mse_loss(rendered_src, viz["src_pt"]).item()))
            mse_tgt_finals.append(float(F.mse_loss(rendered_tgt, viz["tgt_pt"]).item()))

    pipeline.train()

    def _mean_or_nan(xs):
        return float(np.mean(xs)) if xs else float("nan")

    def _mse_to_psnr(mse):
        # PSNR for [0,1] images. Avoid -inf when mse==0.
        return -10.0 * np.log10(max(mse, 1e-12))

    val_loss = _mean_or_nan(losses)
    metrics = {
        "val/loss": val_loss,
        "val/loss/mse": _mean_or_nan(mse_components),
        "val/loss/lpips": _mean_or_nan(lpips_components),
        "val/psnr/src": _mse_to_psnr(_mean_or_nan(mse_src_finals)) if mse_src_finals else float("nan"),
        "val/psnr/tgt": _mse_to_psnr(_mean_or_nan(mse_tgt_finals)) if mse_tgt_finals else float("nan"),
        "val/n_batches": float(len(losses)),
    }
    return val_loss, val_viz, metrics

def log_images_to_tb(logger, viz, renderer, device, step, prefix="train"):
    """Write images to TensorBoard (as trainer.log does for Flash3D):

        {prefix}/color_gauss/gt/{src,tgt}       ground truth
        {prefix}/color_gauss/pred/src_T0        pruned prediction (T = 0)
        {prefix}/color_gauss/pred/{src,tgt}_Tmax  after the last RRM iteration
        {prefix}/err/src_T0                     |src_T0 - src_gt|
        {prefix}/mask/opacity_layer{0,1}        opacity on the 768 x 768 grid
        {prefix}/mask/selected_layer{0,1}       kept Gaussians (white)
    """
    outs = viz["intermediate_outputs"]
    src_pt = viz["src_pt"]
    tgt_pt = viz["tgt_pt"]
    src_ext = viz["src_extrinsics"]
    tgt_ext = viz["tgt_extrinsics"]
    K = viz["intrinsics"]
    H, W = viz["H"], viz["W"]
    T_max = len(outs) - 1   # outs[0]=T0, outs[T_max]=T_max
    S = 768                  # SHARP_OUTPUT_RES

    def _to_hwc(t: torch.Tensor) -> np.ndarray:
        return t[0].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()

    def _map_to_heatmap(flat: torch.Tensor) -> np.ndarray:
        """[S*S] float -> [S, S, 1] array for TensorBoard."""
        arr = flat.reshape(S, S).float().detach().cpu().numpy()
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / (hi - lo + 1e-8)
        return arr[..., np.newaxis]   # [S, S, 1]

    with torch.no_grad():
        # ground truth
        logger.log_image(f"{prefix}/color_gauss/gt/src", _to_hwc(src_pt), step)
        logger.log_image(f"{prefix}/color_gauss/gt/tgt", _to_hwc(tgt_pt), step)

        # T = 0 source rendering (pruned SHARP prediction)
        rendered_src_t0 = renderer(
            outs[0].to(device),
            extrinsics=src_ext, intrinsics=K, image_width=W, image_height=H,
        ).color
        logger.log_image(f"{prefix}/color_gauss/pred/src_T0", _to_hwc(rendered_src_t0), step)

        # |rendered_T0 - GT| in RGB (before normalisation)
        err_rgb = (rendered_src_t0 - src_pt).abs().clamp(0, 1)
        logger.log_image(f"{prefix}/err/src_T0", _to_hwc(err_rgb), step)

        # source / target rendering after the last iteration
        rendered_src_tmax = renderer(
            outs[T_max].to(device),
            extrinsics=src_ext, intrinsics=K, image_width=W, image_height=H,
        ).color
        rendered_tgt_tmax = renderer(
            outs[T_max].to(device),
            extrinsics=tgt_ext, intrinsics=K, image_width=W, image_height=H,
        ).color
        logger.log_image(f"{prefix}/color_gauss/pred/src_Tmax", _to_hwc(rendered_src_tmax), step)
        logger.log_image(f"{prefix}/color_gauss/pred/tgt_Tmax", _to_hwc(rendered_tgt_tmax), step)

        # ---- mask visualisation ----
        # outs[0].opacities: [B, N] where N = 2 * S * S
        # pruned Gaussians have opacity ~ 0
        opac = outs[0].opacities[0].detach().cpu()  # [N]
        MASK_THRESH = 0.01   # sigmoid(-100) << this << sigmoid(normal)

        # common colour scale for both layers
        opac_lo = float(opac.min().item())
        opac_hi = float(opac.max().item())

        for li, (name, sl) in enumerate([
            ("layer0", slice(0,      S * S)),
            ("layer1", slice(S * S, 2 * S * S)),
        ]):
            opac_layer = opac[sl]                         # [S*S]
            # opacity heat map
            arr = opac_layer.reshape(S, S).float().detach().cpu().numpy()
            arr_norm = ((arr - opac_lo) / (opac_hi - opac_lo + 1e-8)).clip(0, 1)
            logger.log_image(f"{prefix}/mask/opacity_{name}", arr_norm[..., np.newaxis], step)
            # kept Gaussians
            selected = (opac_layer > MASK_THRESH).float()
            logger.log_image(f"{prefix}/mask/selected_{name}", _map_to_heatmap(selected), step)

# ==========================================================================
# Main
# ==========================================================================
@hydra.main(
    config_path="configs",
    config_name="config",
    version_base=None,
)
def main(cfg: DictConfig):
    # move to the Hydra output directory
    output_dir = HydraConfig.get()["runtime"]["output_dir"]
    os.chdir(output_dir)
    LOGGER.info("Working dir: %s", output_dir)

    seed_everything(cfg.run.random_seed)
    torch.set_float32_matmul_precision("high")

    # Batch size > 1 is supported for the train split only: the dataset resamples
    # the 0.2% of images whose size differs from REFERENCE_SIZE. val/test use B = 1.
    if cfg.data_loader.batch_size > 2:
        LOGGER.warning(
            "batch_size=%d may exceed A100 40GB memory at SHARP forward (peak ~22GB at B=4).",
            cfg.data_loader.batch_size,
        )

    # Lightning Fabric (single GPU)
    fabric = Fabric(
        accelerator="cuda",
        devices=1,
        precision=cfg.train.get("mixed_precision") or "32-true",
    )
    fabric.launch()
    device = fabric.device

    # SHARP predictor (frozen)
    sharp_predictor = load_sharp_predictor(cfg.sharp.checkpoint, device)

    if cfg.prune.get("train_keep_ratios", None):
        raise NotImplementedError("krMix (prune.train_keep_ratios) is implemented in train.py "
                                  "(Flash3D / Niagara) only")

    # SharpRNNPipeline
    pipeline = SharpRNNPipeline(
        sharp_predictor,
        keep_ratio=cfg.prune.keep_ratio if cfg.prune.enabled else 1.0,
        mask=cfg.prune.mask,
        edge_weight=cfg.prune.edge_weight,
        selection=cfg.prune.selection,
    )
    pipeline.train()

    # optimise the RRM parameters only
    trainable_params = (
        list(pipeline.recurrent_module.parameters())
        + list(pipeline.z_proj.parameters())
        + list(pipeline.rgb_norm.parameters())
        + list(pipeline.feat_norm.parameters())
    )
    optimizer = torch.optim.Adam(trainable_params, lr=cfg.optimiser.learning_rate)
    LOGGER.info(
        "Trainable parameters: %d tensors, %d total",
        len(trainable_params), sum(p.numel() for p in trainable_params),
    )

    pipeline, optimizer = fabric.setup(pipeline, optimizer)

    # Dataset / DataLoader
    train_dataset = SharpRe10KPairDataset(cfg, split="train",
                                          max_frame_dist=cfg.sharp.max_frame_dist)
    val_dataset = SharpRe10KPairDataset(cfg, split="val",
                                        max_frame_dist=cfg.sharp.max_frame_dist)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.data_loader.batch_size,
        num_workers=cfg.data_loader.num_workers,
        shuffle=True,
        drop_last=True,
        persistent_workers=cfg.data_loader.num_workers > 0,
        collate_fn=sharp_pair_collate,
    )
    # validation with B = 1 (no size filtering for val)
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=cfg.data_loader.num_workers,
        shuffle=False,
        collate_fn=sharp_pair_collate,
    )
    train_loader = fabric.setup_dataloaders(train_loader)
    val_loader = fabric.setup_dataloaders(val_loader)
    LOGGER.info("Dataset sizes: train=%d, val=%d", len(train_dataset), len(val_dataset))

    # Loss / renderer
    renderer = GSplatRenderer(color_space="linearRGB")
    # SHARP was trained with a true MSE photometric term (Flash3D/Niagara use L1).
    if cfg.loss.mse.type != "l2":
        raise ValueError("SHARP RRM training uses loss.mse.type=l2 (MSE); see configs/experiment/sharp_re10k.yaml")
    loss_computer = LossComputer(
        device,
        mse_w=cfg.loss.mse.weight,
        lpips_w=cfg.loss.lpips.weight,
        lpips_net=cfg.sharp.lpips_net,
    )

    # TensorBoard logger (misc/logger.py); logs/ under the Hydra output directory
    tb_logger = TensorBoardLogger(cfg)

    # save the resolved config
    OmegaConf.save(cfg, Path(output_dir) / "config_resolved.yaml")

    # ==========================================================================
    # Training loop
    # ==========================================================================
    ckpt_dir = Path(output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    max_steps = int(cfg.optimiser.max_steps)
    grad_clip = float(cfg.rrm.grad_clip)
    T_min, T_max = (int(x) for x in cfg.rrm.train_iterations)
    T_eval = int(cfg.rrm.iterations)

    # ---- resume ----
    # ++run.resume_from=<ckpt>: load the RRM weights and optimizer state
    start_step = 0
    resume_from = OmegaConf.select(cfg, "run.resume_from", default=None)
    if resume_from:
        resume_path = repo_path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {resume_path}")
        state = torch.load(resume_path, map_location=device, weights_only=True)
        raw = getattr(pipeline, "module", pipeline)
        raw.recurrent_module.load_state_dict(state["recurrent_module"])
        raw.z_proj.load_state_dict(state["z_proj"])
        raw.rgb_norm.load_state_dict(state["rgb_norm"])
        raw.feat_norm.load_state_dict(state["feat_norm"])
        optimizer.load_state_dict(state["optimizer"])
        # state["step"] was completed; continue with the next one
        start_step = int(state["step"]) + 1
        LOGGER.info("Resumed from %s (saved step=%d) -> continuing from step=%d",
                    resume_path, state["step"], start_step)

    # plain TSV log of the training scalars
    # (appended when resuming)
    log_path = Path(output_dir) / "train.log"
    if start_step > 0 and log_path.exists():
        log_file = open(log_path, "a")
    else:
        log_file = open(log_path, "w")
        log_file.write("step\ttime_s\tloss\tT\tscene_id\tsrc_idx\ttgt_idx\n")

    LOGGER.info("Starting training for %d steps (T in [%d, %d]) from step=%d",
                max_steps, T_min, T_max, start_step)
    t_start = time.time()
    step = start_step
    while step < max_steps:
        for batch in train_loader:
            if step >= max_steps:
                break

            # T ~ U{T_min..T_max} per step, as for Flash3D
            T = random.randint(T_min, T_max)
            do_log_images = (step % cfg.run.val_frequency == 0 and step > 0)

            # target-view loss warm-up
            tgt_w_step = get_tgt_loss_weight(step, cfg)

            kr_t = pipeline.keep_ratio

            try:
                loss, loss_dict, viz = run_one_step(
                    batch, pipeline, sharp_predictor, renderer, loss_computer,
                    cfg, device, T=T, return_viz=do_log_images, tgt_w=tgt_w_step,
                    keep_ratio_override=kr_t,
                )
            except torch.cuda.OutOfMemoryError as e:
                LOGGER.error("OOM at step=%d (scene=%s, src=%s, tgt=%s, T=%d)",
                             step, batch["scene_id"][0],
                             batch["src_idx"][0].item(),
                             batch["tgt_idx"][0].item(), T)
                raise e

            optimizer.zero_grad(set_to_none=True)
            fabric.backward(loss)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip).item()
            )
            optimizer.step()

            # ---- scalar logging ----
            loss_val = float(loss.item())
            elapsed = time.time() - t_start
            log_file.write(
                f"{step}\t{elapsed:.2f}\t{loss_val:.6f}\t{T}\t"
                f"{batch['scene_id'][0]}\t{batch['src_idx'][0].item()}\t"
                f"{batch['tgt_idx'][0].item()}\n"
            )
            log_file.flush()
            if step % cfg.run.log_frequency == 0:
                log_data = {
                    "train/loss": loss_val,
                    "train/T": T,
                    "train/lr": cfg.optimiser.learning_rate,
                    "train/grad_norm": grad_norm,
                    "train/rnn/tgt_loss_weight": tgt_w_step,
                    "train/keep_ratio": kr_t,
                }
                for k, v in loss_dict.items():
                    log_data[f"train/{k}"] = float(v)
                tb_logger.log(log_data, step)
                LOGGER.info(
                    "step=%d/%d | loss=%.4f | T=%d | scene=%s | elapsed=%.1fs",
                    step, max_steps, loss_val, T, batch["scene_id"][0], elapsed,
                )

            # ---- validation + image logging (every val_frequency steps) ----
            if do_log_images:
                val_loss, val_viz, val_metrics = run_validation(
                    val_loader, pipeline, sharp_predictor, renderer, loss_computer,
                    cfg, device, T_eval=T_eval, tgt_w=tgt_w_step,
                )
                LOGGER.info(
                    "[val] step=%d | val_loss=%.4f | psnr_src=%.2f | psnr_tgt=%.2f | n=%d",
                    step, val_loss,
                    val_metrics.get("val/psnr/src", float("nan")),
                    val_metrics.get("val/psnr/tgt", float("nan")),
                    int(val_metrics.get("val/n_batches", 0)),
                )
                tb_logger.log(val_metrics, step)

                # image logging
                if viz is not None:
                    log_images_to_tb(tb_logger, viz, renderer, device, step, prefix="train")

                if val_viz is not None:
                    log_images_to_tb(tb_logger, val_viz, renderer, device, step, prefix="val")
            # Checkpoint
            if step > 0 and step % cfg.run.save_frequency == 0:
                save_checkpoint(pipeline, optimizer, step,
                                ckpt_dir / f"step_{step:06d}.pth")

            step += 1

    save_checkpoint(pipeline, optimizer, step, ckpt_dir / "last.pth")
    log_file.close()
    tb_logger.writer.close()
    LOGGER.info("Training complete. Output: %s", output_dir)


if __name__ == "__main__":
    main()
