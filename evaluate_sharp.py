"""Evaluate SHARP (+ PhGS pruning and recurrent refinement) on RealEstate10K.

For every test entry SHARP predicts Gaussians from the source frame; they are
pruned, refined for T iterations and rendered at the source and target views.
Metrics are computed at 256 x 384 with a 5% border crop, the same protocol as
for Flash3D / Niagara (evaluate.py), and written to results.json per T.

Examples (see README.md):
    # original SHARP
    python evaluate_sharp.py +experiment=sharp_re10k prune.enabled=false rrm.enabled=false
    # pruning + recurrent refinement
    python evaluate_sharp.py +experiment=sharp_re10k prune.keep_ratio=0.5 eval.checkpoint=<rrm.pth>
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import hydra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from PIL import Image
from torchmetrics.image import (
    LearnedPerceptualImagePatchSimilarity,
    StructuralSimilarityIndexMeasure,
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.data import get_sparse_depth  # noqa: E402
from datasets.re10k_full import Re10KFullDataset, convert_re10k_poses  # noqa: E402
from misc.util import repo_path  # noqa: E402
from sharp.cli.predict import DEFAULT_MODEL_URL  # noqa: E402
from sharp.models import PredictorParams, create_predictor  # noqa: E402
from sharp.utils.gaussians import Gaussians3D, save_ply  # noqa: E402
from sharp.utils.gsplat import GSplatRenderer  # noqa: E402

from models.sharp import SharpRNNPipeline  # noqa: E402


def prune_gaussians_by_opacity(
    gs: Gaussians3D, threshold: float = 0.01
) -> tuple[Gaussians3D, int]:
    """Drop Gaussians with opacity <= threshold before saving a PLY (pruned ones have ~0)."""
    mask = gs.opacities[0] > threshold   # [N]
    kept = int(mask.sum().item())
    return Gaussians3D(
        mean_vectors=gs.mean_vectors[:, mask],
        singular_values=gs.singular_values[:, mask],
        quaternions=gs.quaternions[:, mask],
        colors=gs.colors[:, mask],
        opacities=gs.opacities[:, mask],
    ), kept


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)

FRAME_NAMES = ["src", "tgt5", "tgt10", "tgtrand"]


# ==========================================================================
# Loading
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


def load_pipeline_checkpoint(pipeline: SharpRNNPipeline, ckpt_path: Path):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pipeline.recurrent_module.load_state_dict(state["recurrent_module"])
    pipeline.z_proj.load_state_dict(state["z_proj"])
    pipeline.rgb_norm.load_state_dict(state["rgb_norm"])
    pipeline.feat_norm.load_state_dict(state["feat_norm"])
    LOGGER.info("Loaded checkpoint from %s (step=%d)",
                ckpt_path, state.get("step", -1))


def parse_split_line(line: str):
    parts = line.strip().split()
    return parts[0], [int(p) for p in parts[1:]]


def get_image_and_focal(dataset, scene_data, frame_idx):
    pil = dataset._load_image(scene_data, frame_idx)
    width, height = pil.size
    image_np = np.array(pil)
    fx_norm = scene_data["cameras"][frame_idx][0].item()
    f_px = fx_norm * width
    return image_np, f_px, (height, width)


# ==========================================================================
# Metrics
# ==========================================================================
def compute_psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = torch.nn.functional.mse_loss(pred, gt).item()
    if mse <= 0:
        return float("inf")
    return 10.0 * float(np.log10(1.0 / mse))


class MetricSet:
    """PSNR / SSIM / LPIPS. With crop_border, the 5% image border is removed first,
    exactly as in evaluation/evaluator.py (Flash3D / Niagara)."""

    def __init__(self, device, lpips_net="vgg", crop_border: bool = False):
        self.crop_border = bool(crop_border)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type=lpips_net).to(device)
        self.ssim.eval()
        self.lpips.eval()
        for p in self.ssim.parameters():
            p.requires_grad = False
        for p in self.lpips.parameters():
            p.requires_grad = False

    @staticmethod
    def _crop_border(x: torch.Tensor) -> torch.Tensor:
        """Same 5% margin crop as evaluation/evaluator.py."""
        h, w = x.shape[-2:]
        y0 = int(math.ceil(0.05 * h))
        y1 = int(math.floor(0.95 * h))
        x0 = int(math.ceil(0.05 * w))
        x1 = int(math.floor(0.95 * w))
        return x[..., y0:y1, x0:x1]

    def __call__(self, pred_srgb: torch.Tensor, gt_srgb: torch.Tensor) -> dict:
        pred = pred_srgb.clamp(0, 1)
        gt = gt_srgb.clamp(0, 1)
        if self.crop_border:
            pred = self._crop_border(pred)
            gt = self._crop_border(gt)
        with torch.no_grad():
            psnr = compute_psnr(pred, gt)
            ssim = float(self.ssim(pred, gt).item())
            lp = float(self.lpips(pred * 2 - 1, gt * 2 - 1).item())
        # Only the per-call values are used. Without the reset, torchmetrics keeps every
        # LPIPS score and copies the whole list on each call (slower and slower).
        self.ssim.reset()
        self.lpips.reset()
        return {"psnr": psnr, "ssim": ssim, "lpips": lp}


def _tensor_to_uint8_image(t: torch.Tensor, normalize_max: bool = False) -> np.ndarray:
    img = t.detach()[0]
    if img.shape[0] == 1:
        img = img.expand(3, -1, -1)
    if normalize_max:
        m = img.max().item()
        if m > 0:
            img = img / m
    img = img.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (img * 255).astype(np.uint8)


def _save_mask_visualizations(
    output_dir: Path,
    scene_id: str,
    src_idx: int,
    mask_info: dict,
    src_uint8: np.ndarray | None = None,
) -> None:
    """Save the mask / importance score reshaped to SHARP's [n_layers, S, S] grid.

    Files written under ``output_dir/viz/mask/``:
      - ``{stem}_mask_layer{li}.png``        binary (white = selected)
      - ``{stem}_importance_layer{li}.png``  per-layer JET heatmap of importance
      - ``{stem}_mask.npy``                  raw bool array [n_layers, S, S]
      - ``{stem}_importance.npy``            raw float32 [n_layers, S, S]
      - ``{stem}_src.png``                   source image resized to S x S (optional)
      - ``{stem}_meta.json``                 mask settings and per-layer kept counts

    Args:
        output_dir:   Hydra cwd (eval dir)
        scene_id:     scene id
        src_idx:      source frame index
        mask_info:    SharpRNNPipeline.last_mask_info (batch size 1)
        src_uint8:    source image [H, W, 3] uint8 (None: skip src.png)
    """
    mask_dir = output_dir / "viz" / "mask"
    mask_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scene_id}_src{src_idx}"

    n_layers = int(mask_info["n_layers"])
    layer_size = int(mask_info["layer_size"])
    S = int(mask_info["S"])
    mask_flat = mask_info["mask_flat"][0].view(n_layers, S, S).cpu().numpy()       # bool
    imp_flat = mask_info["importance"][0].view(n_layers, S, S).cpu().numpy()       # float

    opac_flat = mask_info["opacity"][0].view(n_layers, S, S).cpu().numpy()         # float
    edge_flat = mask_info["edge_fg"][0].view(S, S).cpu().numpy()                   # float [0,1]

    np.save(mask_dir / f"{stem}_mask.npy", mask_flat.astype(np.bool_))
    np.save(mask_dir / f"{stem}_importance.npy", imp_flat.astype(np.float32))
    np.save(mask_dir / f"{stem}_opacity.npy", opac_flat.astype(np.float32))
    np.save(mask_dir / f"{stem}_edge.npy", edge_flat.astype(np.float32))

    cmap = plt.get_cmap("jet")
    for li in range(n_layers):
        mask_png = (mask_flat[li] * 255).astype(np.uint8)
        Image.fromarray(mask_png, mode="L").save(
            mask_dir / f"{stem}_mask_layer{li}.png"
        )
        imp_norm = imp_flat[li] / max(imp_flat[li].max(), 1e-8)
        imp_rgb = (cmap(imp_norm)[..., :3] * 255).astype(np.uint8)
        Image.fromarray(imp_rgb).save(mask_dir / f"{stem}_importance_layer{li}.png")

    if src_uint8 is not None and not (mask_dir / f"{stem}_src.png").exists():
        src_resized = Image.fromarray(src_uint8).resize((S, S), Image.BILINEAR)
        src_resized.save(mask_dir / f"{stem}_src.png")

    meta = {
        "scene_id": scene_id,
        "src_idx": int(src_idx),
        "mask": mask_info["mask"],
        "selection": mask_info["selection"],
        "keep_ratio": mask_info["keep_ratio"],
        "edge_weight": mask_info.get("edge_weight", None),
        "n_layers": n_layers,
        "S": S,
        "layer_size": layer_size,
        "kept_per_layer": [int(mask_flat[li].sum()) for li in range(n_layers)],
        "kept_ratio_per_layer": [
            float(mask_flat[li].sum() / layer_size) for li in range(n_layers)
        ],
        "kept_total": int(mask_flat.sum()),
    }
    with open(mask_dir / f"{stem}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


# ==========================================================================
# Aggregation
# ==========================================================================
def aggregate_averages(per_t_results):
    aggregated = {}
    for T, frames in per_t_results.items():
        by_kind = defaultdict(list)
        for f in frames:
            by_kind[f["tgt_kind"]].append(f)
        averages = {}
        for kind, items in by_kind.items():
            averages[kind] = {
                "psnr": float(np.mean([x["psnr"] for x in items])),
                "ssim": float(np.mean([x["ssim"] for x in items])),
                "lpips": float(np.mean([x["lpips"] for x in items])),
                "count": len(items),
            }
        averages["all"] = {
            "psnr": float(np.mean([x["psnr"] for x in frames])),
            "ssim": float(np.mean([x["ssim"] for x in frames])),
            "lpips": float(np.mean([x["lpips"] for x in frames])),
            "count": len(frames),
        }
        aggregated[T] = {"averages": averages, "frames": frames}
    return aggregated


# ==========================================================================
# Main
# ==========================================================================
@hydra.main(
    config_path="configs",
    config_name="config",
    version_base=None,
)
def main(cfg: DictConfig):
    output_dir = Path(HydraConfig.get()["runtime"]["output_dir"])
    os.chdir(output_dir)
    LOGGER.info("Eval output dir: %s", output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # eval.* options (defaults in configs/experiment/sharp_re10k.yaml)
    eval_cfg = cfg.get("eval", {})
    checkpoint = eval_cfg.get("checkpoint")
    no_rnn = not cfg.rrm.enabled
    t_values = list(eval_cfg.get("t_values", [0, 1, 2, 3, 4]))
    tgt_kinds = list(eval_cfg.get("tgt_kinds", ["src", "tgt5", "tgt10", "tgtrand"]))
    save_viz = bool(eval_cfg.get("save_viz", False))
    save_ply_flag = bool(eval_cfg.get("save_ply", False))
    lpips_net = eval_cfg.get("lpips_net", "vgg")
    # 5% border crop, as for Flash3D / Niagara
    crop_border = bool(eval_cfg.get("crop_border", False))
    sharp_checkpoint = cfg.sharp.checkpoint

    # Resolution [H, W] at which metrics are computed (renderings are made at the
    # original resolution and resized). [256, 384] = Flash3D / Niagara resolution.
    metric_res_cfg = eval_cfg.get("metric_resolution", None)
    if metric_res_cfg is not None:
        if len(metric_res_cfg) != 2:
            raise ValueError(
                f"eval.metric_resolution must be [H, W] (2 ints), got {metric_res_cfg}"
            )
        metric_h = int(metric_res_cfg[0])
        metric_w = int(metric_res_cfg[1])
        LOGGER.info("Metric resolution: H=%d, W=%d (resize before metrics + save_viz)",
                    metric_h, metric_w)
    else:
        metric_h, metric_w = None, None
        LOGGER.info("Metric resolution: native (W×H per sample)")

    keep_ratio = float(cfg.prune.keep_ratio) if cfg.prune.enabled else 1.0
    if no_rnn:
        # rrm.enabled=false: original SHARP (prune.enabled=false) or pruning only (T=0)
        t_values = [0]
        LOGGER.info("RRM disabled: t_values=[0], keep_ratio=%.3f", keep_ratio)
    elif checkpoint is None:
        raise ValueError("eval.checkpoint (RRM weights) is required when rrm.enabled=true")

    # --- Dataset (test split) ---
    dataset = Re10KFullDataset(cfg, split="test")
    # group the test entries by scene
    split_path = repo_path(cfg.dataset.test_split_path)
    scene_to_entries: dict[str, list[list[int]]] = defaultdict(list)
    with open(split_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sid, idxs = parse_split_line(line)
            scene_to_entries[sid].append(idxs)
    LOGGER.info("Found %d scenes in %s (total %d entries)",
                len(scene_to_entries), split_path,
                sum(len(v) for v in scene_to_entries.values()))

    # --- Pipeline ---
    sharp_predictor = load_sharp_predictor(sharp_checkpoint, device)
    pipeline = SharpRNNPipeline(
        sharp_predictor,
        keep_ratio=keep_ratio,
        mask=cfg.prune.mask,
        edge_weight=cfg.prune.edge_weight,
        selection=cfg.prune.selection,
    ).to(device)
    if not no_rnn:
        load_pipeline_checkpoint(pipeline, repo_path(checkpoint))
    pipeline.eval()

    eval_renderer = GSplatRenderer(color_space="linearRGB")
    LOGGER.info("Crop border (Flash3D 5%% margin): %s", crop_border)
    metrics = MetricSet(device, lpips_net=lpips_net, crop_border=crop_border)

    n_iter_max = max(t_values)
    per_t_results: dict[int, list[dict]] = {T: [] for T in t_values}

    # --- Evaluate scene by scene ---
    n_scenes = len(scene_to_entries)

    for scene_idx, (scene_id, entries) in enumerate(scene_to_entries.items()):
        chunk_path = dataset.scene_to_chunk_map.get(scene_id)
        if chunk_path is None or not chunk_path.exists():
            LOGGER.warning("Skipping scene %s (chunk not found)", scene_id)
            continue
        chunk_data = torch.load(chunk_path, map_location="cpu")
        scene_data = next((it for it in chunk_data if it["key"] == scene_id), None)
        if scene_data is None:
            LOGGER.warning("Skipping scene %s (not in chunk)", scene_id)
            continue

        for entry_idx, idxs in enumerate(entries):
            src_idx = idxs[FRAME_NAMES.index("src")]
            LOGGER.info("[%d/%d scenes][entry %d] scene=%s src=%d",
                        scene_idx + 1, n_scenes, entry_idx + 1, scene_id, src_idx)

            src_np, f_px, (H, W) = get_image_and_focal(dataset, scene_data, src_idx)
            with torch.no_grad():
                intermediate_outputs = pipeline(src_np, f_px, n_iterations=n_iter_max)

            # mask visualisation, once per (scene, source frame)
            if save_viz and pipeline.last_mask_info is not None:
                _save_mask_visualizations(
                    output_dir, scene_id, src_idx,
                    pipeline.last_mask_info,
                    src_uint8=src_np,
                )

            # PLY per T, once per (scene, source frame); pruned Gaussians are dropped
            if save_ply_flag:
                ply_dir = output_dir / "viz" / "ply"
                ply_dir.mkdir(parents=True, exist_ok=True)
                for T in t_values:
                    gs_raw = intermediate_outputs[T]
                    gs_pruned, kept = prune_gaussians_by_opacity(gs_raw, threshold=0.01)
                    LOGGER.info("PLY scene=%s src=%d T=%d: %d / %d Gaussians kept (opacity > 0.01)",
                                scene_id, src_idx, T, kept,
                                gs_raw.opacities.shape[1])
                    save_ply(gs_pruned, f_px, (H, W),
                             ply_dir / f"{scene_id}_src{src_idx}_T{T}.ply")

            # Scale between COLMAP poses and SHARP's metric Gaussians, estimated with
            # RANSAC from the sparse points (as for Flash3D); 1.0 on failure.
            try:
                sparse_pcl = dataset._load_sparse_pcl(scene_id)
                all_c2w_pose, _ = convert_re10k_poses(scene_data["cameras"])
                w2c_np = np.linalg.inv(all_c2w_pose.numpy())
                xyd = get_sparse_depth(
                    {"poses": w2c_np}, (W, H), sparse_pcl, src_idx,
                )
                pose_scale = SharpRNNPipeline.estimate_pose_scale_from_sparse_pcl_ransac(
                    intermediate_outputs[0], xyd, W=W, H=H, sample_b=0,
                ).item()
            except Exception as e:
                LOGGER.warning("scene=%s src=%d: pose scale fallback to 1.0 (%s: %s)",
                               scene_id, src_idx, type(e).__name__, e)
                pose_scale = 1.0

            for tgt_kind in tgt_kinds:
                tgt_idx = idxs[FRAME_NAMES.index(tgt_kind)]
                tgt_np, _, _ = get_image_and_focal(dataset, scene_data, tgt_idx)
                tgt_pt = (
                    torch.from_numpy(tgt_np.copy())
                    .float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
                )

                all_c2w, _ = convert_re10k_poses(scene_data["cameras"])
                T_c2w_src = all_c2w[src_idx].to(device).float()
                T_c2w_tgt = all_c2w[tgt_idx].to(device).float()
                T_w2c_tgt = torch.linalg.inv(T_c2w_tgt)
                tgt_extrinsics = (T_w2c_tgt @ T_c2w_src).unsqueeze(0).clone()
                # apply the scale to the translation only
                tgt_extrinsics[:, :3, 3] = tgt_extrinsics[:, :3, 3] * pose_scale
                tgt_intrinsics = SharpRNNPipeline.make_pinhole_intrinsics(
                    f_px, W, H,
                ).unsqueeze(0).to(device)

                for T in t_values:
                    gs = intermediate_outputs[T]
                    with torch.no_grad():
                        rendered = eval_renderer(
                            gs.to(device),
                            extrinsics=tgt_extrinsics,
                            intrinsics=tgt_intrinsics,
                            image_width=W, image_height=H,
                        ).color.clamp(0, 1)

                    # metrics (and saved images) at eval.metric_resolution
                    if metric_h is not None:
                        rendered_eval = F.interpolate(
                            rendered, size=(metric_h, metric_w),
                            mode="bilinear", align_corners=False,
                        ).clamp(0, 1)
                        tgt_eval = F.interpolate(
                            tgt_pt, size=(metric_h, metric_w),
                            mode="bilinear", align_corners=False,
                        ).clamp(0, 1)
                    else:
                        rendered_eval = rendered
                        tgt_eval = tgt_pt

                    m = metrics(rendered_eval, tgt_eval)
                    per_t_results[T].append({
                        "scene_id": scene_id,
                        "src_idx": src_idx,
                        "tgt_idx": tgt_idx,
                        "tgt_kind": tgt_kind,
                        **m,
                    })

                    if save_viz:
                        # viz/{tgt_kind}/T{T}/{stem}_{pred,err}.png, _err.npy, _meta.json;
                        # ground truth once in viz/{tgt_kind}/gt/
                        kind_dir = output_dir / "viz" / tgt_kind
                        viz_dir = kind_dir / f"T{T}"
                        viz_dir.mkdir(parents=True, exist_ok=True)
                        stem = f"{scene_id}_src{src_idx}_{tgt_kind}{tgt_idx}"

                        pred_uint8 = _tensor_to_uint8_image(rendered_eval)
                        Image.fromarray(pred_uint8).save(viz_dir / f"{stem}_pred.png")

                        gt_uint8 = _tensor_to_uint8_image(tgt_eval)

                        # error map mean(|pred - gt|) over channels: raw .npy + per-image JET .png
                        err = np.mean(np.abs(
                            pred_uint8.astype(np.float32) - gt_uint8.astype(np.float32)
                        ), axis=-1) / 255.0  # in [0,1]
                        np.save(viz_dir / f"{stem}_err.npy", err.astype(np.float32))
                        # quick-look JET PNG (scaling per-frame, not comparable across files)
                        cmap = plt.get_cmap("jet")
                        err_norm = err / max(err.max(), 1e-6)
                        err_rgb = (cmap(err_norm)[..., :3] * 255).astype(np.uint8)
                        Image.fromarray(err_rgb).save(viz_dir / f"{stem}_err.png")


                        with open(viz_dir / f"{stem}_meta.json", "w") as fmeta:
                            json.dump({
                                "scene_id": scene_id, "src_idx": src_idx,
                                "tgt_idx": tgt_idx, "tgt_kind": tgt_kind, "T": T,
                                "psnr": m["psnr"], "ssim": m["ssim"], "lpips": m["lpips"],
                            }, fmeta)

                        gt_dir = kind_dir / "gt"
                        gt_dir.mkdir(parents=True, exist_ok=True)
                        gt_path = gt_dir / f"{stem}_gt.png"
                        if not gt_path.exists():
                            Image.fromarray(gt_uint8).save(gt_path)

    # --- Aggregate and save ---
    aggregated = aggregate_averages(per_t_results)
    out_json = {
        "checkpoint": str(checkpoint) if checkpoint else None,
        "no_rnn": no_rnn,
        "crop_border": crop_border,
        "metric_resolution": [metric_h, metric_w] if metric_h is not None else None,
        "split_file": str(split_path),
        "t_values": t_values,
        "tgt_kinds": tgt_kinds,
        "n_scenes": n_scenes,
        "results_per_t": {str(T): v for T, v in aggregated.items()},
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(out_json, f, indent=2)
    LOGGER.info("Saved results: %s", output_dir / "results.json")

    # --- Print ---
    print(f"\n{'T':>4} | {'tgt_kind':>8} | {'PSNR':>8} | {'SSIM':>7} | {'LPIPS':>7} | {'N':>5}")
    print("-" * 60)
    for T in t_values:
        for kind in tgt_kinds + ["all"]:
            avg = aggregated[T]["averages"].get(kind)
            if avg is None:
                continue
            print(f"{T:>4} | {kind:>8} | {avg['psnr']:>8.4f} | {avg['ssim']:>7.4f}"
                  f" | {avg['lpips']:>7.4f} | {avg['count']:>5d}")
        print("-" * 60)


if __name__ == "__main__":
    main()
