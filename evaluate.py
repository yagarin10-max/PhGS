"""Evaluate Flash3D / Niagara (+ PhGS pruning and recurrent refinement) on RealEstate10K.

For every test entry the source frame is reconstructed and rendered at the
source view and three target views (5 and 10 frames away, and a random one).
Metrics are averaged over the test set and written to metrics_<dataset>_test.json.

Examples (see README.md):
    # original backbone
    python evaluate.py +experiment=flash3d_re10k prune.enabled=false rrm.enabled=false ...
    # pruning only (T = 0)
    python evaluate.py +experiment=flash3d_re10k prune.keep_ratio=0.5 rrm.enabled=false ...
    # pruning + recurrent refinement (T = 4)
    python evaluate.py +experiment=flash3d_re10k prune.keep_ratio=0.5 \
        train.load_weights_folder=<rrm_checkpoint> ...
"""
import os
import time
import json
import hydra
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
from matplotlib import pyplot as plt

from models.model import GaussianPredictor, to_device
from evaluation.evaluator import Evaluator
from datasets.util import create_datasets
from misc.visualise_3d import save_ply
from misc.pruning import compute_prune_mask

# Frame ids of a test entry and their names in the metrics file
EVAL_FRAMES = {0: "src", 1: "tgt5", 2: "tgt10", 3: "tgt_rand"}
TARGET_FRAMES = ["tgt5", "tgt10", "tgt_rand"]   # averaged for the printed summary
METRICS = ["psnr", "ssim", "lpips", "loss"]


def get_model_instance(model):
    """Unwrap the model from an EMA wrapper."""
    return model.ema_model if type(model).__name__ == "EMA" else model


def _scene_name(inputs):
    frame_id_str = inputs[("frame_id", 0)][0]
    return frame_id_str.split("+")[1] if "+" in frame_id_str else frame_id_str.rsplit("_", 1)[0]


def _save_mask_diag(cfg, out_dir, inputs, mask, d):
    """Dump opacity / edge / importance score / mask (+ padded source) for one scene."""
    diag_dir = out_dir / "mask"
    diag_dir.mkdir(parents=True, exist_ok=True)
    if (diag_dir / "diag_meta.json").exists():
        return
    mask_np = mask[0, :, 0].detach().cpu().numpy().astype(bool)          # [K, H, W]
    np.save(diag_dir / "importance.npy", d["score"][:, 0].detach().cpu().numpy().astype(np.float32))
    np.save(diag_dir / "opacity.npy", d["opacity"][:, 0].detach().cpu().numpy().astype(np.float32))
    np.save(diag_dir / "edge.npy", d["edge"][0, 0].detach().cpu().numpy().astype(np.float32))
    np.save(diag_dir / "mask.npy", mask_np)
    rgb = (d["rgb_padded"][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    plt.imsave(str(diag_dir / "src_padded.png"), rgb)
    meta = {
        "scene": _scene_name(inputs),
        "prune": OmegaConf.to_container(cfg.prune),
        "kept_per_layer": [int(m.sum()) for m in mask_np],
        "grid_hw": list(mask_np.shape[1:]),
    }
    with open(diag_dir / "diag_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def _save_visuals(cfg, out_dir, f_id, inputs, outputs, pred, gt):
    for sub in ("pred", "gt", "ply", "mask"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    if cfg.eval.get("save_ply", True):
        save_ply(outputs, out_dir / "ply" / f"{f_id}.ply", gaussians_per_pixel=cfg.model.gaussians_per_pixel)
    plt.imsave(str(out_dir / "pred" / f"{f_id:03}.png"), pred[0].clip(0, 1).permute(1, 2, 0).cpu().numpy())
    plt.imsave(str(out_dir / "gt" / f"{f_id:03}.png"), gt[0].clip(0, 1).permute(1, 2, 0).cpu().numpy())
    for key, suffix in (("generated_mask", ""), ("generated_mask_fg", "_fg"), ("generated_mask_bg", "_bg")):
        if key in outputs:
            plt.imsave(str(out_dir / "mask" / f"{f_id:03}{suffix}.png"),
                       outputs[key][0, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)


def evaluate(model, cfg, evaluator, dataloader, device=None, save_vis=False, step=None):
    """Returns ({frame name: {metric: mean}, "sparsity": ..., "inference_time_sec": ...}, visuals)."""
    model_model = get_model_instance(model)
    model_model.set_eval()

    scores = {f_id: {m: [] for m in METRICS} for f_id in EVAL_FRAMES}
    kept_total, kept_inner = [], []
    inference_times = []
    visuals = None
    vis_root = Path(f"vis_results/step_{step:06d}") if step is not None else Path("vis_results")
    current_step = step if step is not None else 0

    # Full batches only (as in Flash3D): the backbone's back-projection buffers are
    # sized for data_loader.batch_size. evaluate.py's main() uses batch size 1.
    n_batches = len(dataloader.dataset) // cfg.data_loader.batch_size
    data_iter = iter(dataloader)
    for k in tqdm(range(n_batches)):
        inputs = next(data_iter)
        with torch.no_grad():
            if device is not None:
                to_device(inputs, device)
            inputs["target_frame_ids"] = [1, 2, 3]

            # Timed: backbone (run once) + pruning mask + recurrent refinement + rendering
            torch.cuda.synchronize()
            t_start = time.perf_counter()
            if cfg.prune.enabled:
                base_outputs = model_model.predict_base(inputs, current_step)
                mask, mask_diag = compute_prune_mask(cfg, base_outputs, inputs)
                inputs[("prune_mask", 0)] = mask
                outputs = model(inputs, current_step, base_outputs=base_outputs)
            else:
                outputs = model(inputs, current_step)
            torch.cuda.synchronize()
            inference_times.append(time.perf_counter() - t_start)

            if isinstance(outputs, list):
                outputs = outputs[-1]
            if "stats/total_active_ratio" in outputs:
                kept_total.append(outputs["stats/total_active_ratio"])
                inner_keys = [key for key in outputs if isinstance(key, str) and key.startswith("stats/inner_")]
                kept_inner.append(float(np.mean([outputs[key] for key in inner_keys])))
            if k == 0:
                visuals = {"inputs": inputs, "outputs": outputs}

            out_dir = vis_root / _scene_name(inputs)
            if save_vis and cfg.prune.enabled:
                _save_mask_diag(cfg, out_dir, inputs, mask, mask_diag)

            for f_id in EVAL_FRAMES:
                pred = outputs[("color_gauss", f_id, 0)]
                gt = inputs[("color", f_id, 0)]
                for name, v in evaluator(pred, gt).items():
                    scores[f_id][name].append(v)
                scores[f_id]["loss"].append(F.l1_loss(pred, gt).item())
                if save_vis:
                    _save_visuals(cfg, out_dir, f_id, inputs, outputs, pred, gt)

    results = {EVAL_FRAMES[f_id]: {m: (float(np.mean(v)) if v else 0.0) for m, v in s.items()}
               for f_id, s in scores.items()}
    if kept_total:
        # Fraction of Gaussians kept: overall and inside the source image
        results["sparsity"] = {"total_mean": float(np.mean(kept_total)),
                               "inner_mean": float(np.mean(kept_inner))}
        print(f"Kept Gaussians: total {results['sparsity']['total_mean']:.2%}, "
              f"inside the image {results['sparsity']['inner_mean']:.2%}")
    if inference_times:
        results["inference_time_sec"] = {
            "mean": round(float(np.mean(inference_times)), 4),
            "total": round(float(np.sum(inference_times)), 4),
            "n": len(inference_times),
        }
    for metric in METRICS:
        print(f"{metric}:", np.mean([results[f][metric] for f in TARGET_FRAMES]))
    return results, visuals


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    output_dir = HydraConfig.get()["runtime"]["output_dir"]
    os.chdir(output_dir)
    print("Working dir:", output_dir)

    cfg.data_loader.batch_size = 1
    cfg.data_loader.num_workers = 1
    model = GaussianPredictor(cfg)
    device = torch.device("cuda:0")
    model.to(device)
    # Backbone weights first; RRM checkpoints (tools/convert_rrm_ckpt.py) contain only the RRM.
    if cfg.get("pretrain_ckpt", None):
        print(f"Loading backbone weights from {cfg.pretrain_ckpt}")
        model.load_model(cfg.pretrain_ckpt)
    if (ckpt_dir := model.checkpoint_dir()).exists():
        # evaluating inside a training run directory
        model.load_model(ckpt_dir, ckpt_ids=0)
    elif cfg.train.load_weights_folder:
        print(f"Loading weights from {cfg.train.load_weights_folder}")
        model.load_model(cfg.train.load_weights_folder)
    elif cfg.rrm.enabled:
        raise ValueError("train.load_weights_folder (RRM checkpoint) is required when rrm.enabled=true; "
                         "use rrm.enabled=false for pruning only or the original backbone.")
    evaluator = Evaluator(crop_border=cfg.dataset.crop_border)
    evaluator.to(device)

    _, dataloader = create_datasets(cfg, split="test")
    results, _ = evaluate(model, cfg, evaluator, dataloader, device=device,
                          save_vis=cfg.eval.save_vis)
    print(json.dumps(results, indent=4))
    with open(f"metrics_{cfg.dataset.name}_test.json", "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
