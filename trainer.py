import time
import random
import torch
import torch.nn as nn
import numpy as np

from einops import rearrange

from models.model import GaussianPredictor
from torchmetrics.image import LearnedPerceptualImagePatchSimilarity
from misc.depth import normalize_depth_for_display
from misc.util import sec_to_hm_str

from models.encoder.layers import SSIM
from evaluate import evaluate, get_model_instance
from torch.utils.checkpoint import checkpoint

class Trainer(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.step = 0
        self.model = GaussianPredictor(cfg)
        if cfg.loss.ssim.weight > 0:
            self.ssim = SSIM()
        if cfg.loss.lpips.weight > 0:
            self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg")
        self.logger = None

    def set_logger(self, logger):
        self.logger = logger

    def forward(self, inputs, base_outputs=None):
        outputs = self.model.forward(inputs, self.step, base_outputs=base_outputs)
        if isinstance(outputs, list):
            # RRM: step-wise loss (Sec. 3.3), total = sum_t gamma^(T-1-t) * L(t).
            # Only loss/total is weighted; the other logged entries are the values
            # of the last iteration.
            losses = {}
            total_loss = 0.0
            gamma = self.cfg.loss.gamma
            T = len(outputs)
            for t, out_t in enumerate(outputs):
                step_losses = self.compute_losses(inputs, out_t)
                weight = gamma ** (T - (t + 1))
                for k, v in step_losses.items():
                    if k == "loss/total":
                        total_loss += weight * v
                    else:
                        losses[k] = v
            losses["loss/total"] = total_loss
            return losses, outputs[-1]
        else:
            losses = self.compute_losses(inputs, outputs)
            return losses, outputs

    def _get_tgt_loss_weight(self) -> float:
        """Target-view loss weight lambda_tgt with a warm-up curriculum.

        0 before loss.tgt_warmup_steps[0], 0.1 until loss.tgt_warmup_steps[1],
        then loss.tgt_weight. Only used with the RRM.
        """
        cfg = self.cfg
        if not cfg.rrm.enabled:
            return 0.0
        final_w = cfg.loss.tgt_weight
        if final_w <= 0.0:
            return 0.0
        stage1, stage2 = cfg.loss.tgt_warmup_steps
        if self.step < stage1:
            return 0.0
        elif self.step < stage2:
            return 0.1
        else:
            return final_w

    def compute_reconstruction_loss(self, pred, target, losses):
        """Computes reprojection loss between a batch of predicted and target images
        """
        cfg = self.cfg
        rec_loss = 0.0
        # pixel-level loss ("mse" is the historical key; loss.mse.type selects L1 or L2)
        if cfg.loss.mse.weight > 0:
            if cfg.loss.mse.type == "l1":
                mse_loss = (pred-target).abs().mean()
            elif cfg.loss.mse.type == "l2":
                mse_loss = ((pred-target)**2).mean()
            losses["loss/mse"] = mse_loss
            rec_loss += cfg.loss.mse.weight * mse_loss
        # patch level loss
        if cfg.loss.ssim.weight > 0:
            ssim_loss = self.ssim(pred, target).mean()
            losses["loss/ssim"] = ssim_loss
            rec_loss += cfg.loss.ssim.weight * ssim_loss
        # feature level loss
        if cfg.loss.lpips.weight > 0:
            if self.step > cfg.loss.lpips.apply_after_step:
                def calc_lpips(p, t):
                    return self.lpips.to(p.device)(p, t)
                p_in = (pred * 2 - 1).clamp(-1,1)
                t_in = (target * 2 - 1).clamp(-1,1)
                # gradient checkpointing to save memory
                lpips_loss = checkpoint(calc_lpips, p_in, t_in, use_reentrant=False)
                losses["loss/lpips"] = lpips_loss
                rec_loss += cfg.loss.lpips.weight * lpips_loss

        return rec_loss

    def compute_losses(self, inputs, outputs):
        """Compute the reprojection and smoothness losses for a minibatch
        """
        cfg = self.cfg
        losses = {}
        total_loss = 0.0

        if cfg.model.gaussian_rendering:
            # regularize too big or too small gaussians
            if (big_g_lmbd := cfg.loss.gauss_scale.weight) > 0:
                scaling = outputs["gauss_scaling"]
                big_gaussians = torch.where(scaling > cfg.loss.gauss_scale.thresh)
                if len(big_gaussians[0]) > 0:
                    big_gauss_reg_loss = torch.mean(scaling[big_gaussians])
                else:
                    big_gauss_reg_loss = 0
                losses["loss/big_gauss_reg_loss"] = big_gauss_reg_loss
                total_loss += big_g_lmbd * big_gauss_reg_loss

            # regularize too big offset
            if cfg.model.predict_offset and (offs_lmbd := cfg.loss.gauss_offset.weight) > 0:
                offset = outputs["gauss_offset"]
                big_offset = torch.where(offset**2 > cfg.loss.gauss_offset.thresh**2)
                if len(big_offset[0]) > 0:
                    big_offset_reg_loss = torch.mean(offset[big_offset]**2)
                else:
                    big_offset_reg_loss = 0.0
                losses["loss/gauss_offset_reg"] = big_offset_reg_loss
                total_loss += offs_lmbd * big_offset_reg_loss

            # Source-view loss L_src (for the RRM; all frames otherwise)
            pad = cfg.dataset.pad_border_aug

            if cfg.rrm.enabled:
                src_frame_ids = [0]
            else:
                src_frame_ids = self.model.all_frame_ids(inputs)

            rec_loss = 0.0
            for frame_id in src_frame_ids:
                target = inputs[("color_aug", frame_id, 0)]
                target = target[:, :,
                                pad:target.shape[2] - pad if pad > 0 else target.shape[2],
                                pad:target.shape[3] - pad if pad > 0 else target.shape[3]]
                pred = outputs[("color_gauss", frame_id, 0)]
                rec_loss += self.compute_reconstruction_loss(pred, target, losses)
            rec_loss /= len(src_frame_ids)
            losses["loss/rec"] = rec_loss
            total_loss += rec_loss

            # Target-view loss lambda_tgt * L_tgt on one randomly chosen target view.
            # Targets only enter the loss; the RRM's feedback uses the source view only.
            if (tgt_w := self._get_tgt_loss_weight()) > 0:
                tgt_ids = self.model.target_frame_ids(inputs)
                if tgt_ids:
                    sampled_tgt = random.choice(tgt_ids)
                    tgt_target = inputs[("color_aug", sampled_tgt, 0)]
                    tgt_target = tgt_target[:, :,
                                            pad:tgt_target.shape[2] - pad if pad > 0 else tgt_target.shape[2],
                                            pad:tgt_target.shape[3] - pad if pad > 0 else tgt_target.shape[3]]
                    tgt_pred = outputs[("color_gauss", sampled_tgt, 0)]
                    tgt_sub_losses = {}
                    tgt_rec_loss = self.compute_reconstruction_loss(tgt_pred, tgt_target, tgt_sub_losses)
                    for k, v in tgt_sub_losses.items():
                        losses[k.replace("loss/", "loss/tgt_")] = v
                    losses["loss/tgt_rec"] = tgt_rec_loss
                    losses["rnn/tgt_loss_weight"] = tgt_w
                    total_loss += tgt_w * tgt_rec_loss


        losses["loss/total"] = total_loss
        return losses

    def log_time(self, batch_idx, duration, loss):
        """Print a logging statement to the terminal
        """
        samples_per_sec = self.cfg.optimiser.batch_size / duration
        time_sofar = time.time() - self.start_time
        training_time_left = (
            self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 else 0
        print_string = "epoch {:>3} | batch {:>6} | examples/s: {:5.1f}" + \
            " | loss: {:.5f} | time elapsed: {} | time left: {}"
        print(print_string.format(self.epoch, batch_idx, samples_per_sec, loss,
                                  sec_to_hm_str(time_sofar), sec_to_hm_str(training_time_left)))

    def log_scalars(self, mode, outputs, losses, lr):
        """log the scalars"""
        cfg = self.cfg
        logger = self.logger
        if logger is None:
            return

        logger.log({f"{mode}/learning_rate": lr}, self.step)
        logger.log({f"{mode}/{l}": v for l, v in losses.items()}, self.step)

        for stat_key in ["total_active_ratio", "fg_active_ratio", "bg_active_ratio",
                         "inner_fg_active_ratio", "inner_bg_active_ratio", "inner_active_ratio"]:
            if f"stats/{stat_key}" in outputs:
                logger.log({f"{mode}/mask/{stat_key}": outputs[f"stats/{stat_key}"]}, self.step)

    def log(self, mode, inputs, outputs):
        """Write images to the logger
        """
        cfg = self.cfg
        frame_ids = self.model.all_frame_ids(inputs)
        scales = cfg.model.scales
        logger = self.logger
        if logger is None:
            return
        for j in range(min(4, cfg.data_loader.batch_size)):
            for s in scales:
                assert cfg.model.gaussian_rendering
                for frame_id in frame_ids:
                    logger.log_image(
                        f"{mode}/color_gauss/{j}/gt/{frame_id}",
                        inputs[("color", frame_id, 0)][j].data.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy(),
                        self.step
                    )

                for frame_id in frame_ids:
                    logger.log_image(
                        f"{mode}/color_gauss/{j}/pred/{frame_id}",
                        outputs[("color_gauss", frame_id, 0)][j].data.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy(),
                        self.step
                    )

                for i in range(self.cfg.model.gaussians_per_pixel):
                    logger.log_image(
                        f"{mode}/gauss_opacity_gaussian_{i}/{j}",
                        outputs["gauss_opacity"][j * self.cfg.model.gaussians_per_pixel + i].data.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy(),
                        self.step
                    )

                depth = rearrange(outputs[("depth", 0)], "(b n) ... -> b n ...", n=self.cfg.model.gaussians_per_pixel)
                depth_sliced = depth[j][0].detach().cpu().numpy()
                depth_img, normalizer = normalize_depth_for_display(depth_sliced, return_normalizer=True)
                depth_img = np.clip(depth_img, 0, 1)

                logger.log_image(f"{mode}/depth_{s}/{j}", depth_img, self.step)

                for layer in range(1, self.cfg.model.gaussians_per_pixel):
                    depth_sliced = depth[j][layer].detach().cpu().numpy()
                    depth_img =  normalize_depth_for_display(depth_sliced, normalizer=normalizer)
                    depth_img = np.clip(depth_img, 0, 1)
                    logger.log_image(
                        f"{mode}/depth_{layer}_gaussian_{s}/{j}",
                        depth_img,
                        self.step
                    )

                for mask_key in ["generated_mask", "generated_mask_fg", "generated_mask_bg"]:
                    if mask_key in outputs:
                        mask_vis = outputs[mask_key][j].data.clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy()
                        logger.log_image(f"{mode}/{mask_key}/{j}", mask_vis, self.step)

    def validate(self, model, evaluator, val_loader, device, save_vis=False):
        """
        model may not be the same as trainer, in case of wrapping it in EMA
        sets model to eval mode by evaluate()
        """
        score_dict_by_name, visuals = evaluate(model, self.cfg, evaluator, val_loader, device, save_vis=save_vis, step=self.step)
        split = "val"
        out = {}
        # entries that are not per-frame metric dicts
        _SKIP_KEYS = {"sparsity", "inference_time_sec"}

        all_metrics = set()
        for f_id, scores in score_dict_by_name.items():
            if f_id in _SKIP_KEYS:
                continue
            all_metrics.update(scores.keys())

        for metric in all_metrics:
            values = [scores[metric] for f_id, scores in score_dict_by_name.items()
                      if f_id not in _SKIP_KEYS and f_id != "src" and f_id != 0]

            if len(values) > 0:
                out[f"{split}/{metric}/avg"] = torch.tensor(values).mean().item()

            for f_id, scores in score_dict_by_name.items():
                if f_id in _SKIP_KEYS:
                    continue
                if metric in scores:
                    out[f"{split}/{metric}/{f_id}"] = scores[metric]

        if "inference_time_sec" in score_dict_by_name:
            t_info = score_dict_by_name["inference_time_sec"]
            out[f"{split}/inference_time_sec/mean"]  = t_info["mean"]
            out[f"{split}/inference_time_sec/total"] = t_info["total"]

        if self.logger is not None:
           self.logger.log(out, self.step)

        if self.logger is not None and visuals is not None:
            self.log("val", visuals["inputs"], visuals["outputs"])

        model_model = get_model_instance(model)
        model_model.set_train()
