import random
import torch
import logging
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from pathlib import Path
from einops import rearrange

from models.encoder.layers import BackprojectDepth
from models.decoder.gauss_util import focal2fov, getProjectionMatrix, K_to_NDC_pp, render_predicted
from misc.util import add_source_frame_id, repo_path
from misc.depth import estimate_depth_scale, estimate_depth_scale_ransac
from models.recurrent.recurrent_update import RecurrentUpdateModule
from torch.utils.checkpoint import checkpoint
def default_param_group(model):
    return [{'params': model.parameters()}]


def to_device(inputs, device):
    for key, ipt in inputs.items():
        if isinstance(ipt, torch.Tensor):
            inputs[key] = ipt.to(device)
    return inputs


class GaussianPredictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        # checking height and width are multiples of 32
        assert cfg.dataset.width % 32 == 0 and cfg.dataset.height % 32 == 0, "'width' and 'height' must be a multiple of 32"

        models = {}
        self.parameters_to_train = []

        # define the model
        if "niagara" in cfg.model.name:
            from models.encoder.niagara_encoder import NiagaraEncoder
            models["niagara_encoder"] = NiagaraEncoder(cfg)
            self.parameters_to_train += models["niagara_encoder"].get_parameter_groups()

        elif "unidepth" in cfg.model.name:
            from models.encoder.unidepth_encoder import UniDepthExtended
            models["unidepth_extended"] = UniDepthExtended(cfg)
            self.parameters_to_train += models["unidepth_extended"].get_parameter_groups()


        self.models = nn.ModuleDict(models)
        if cfg.prune.enabled:
            from misc.pruning import check_prune_cfg
            check_prune_cfg(cfg.prune)

        self.set_backproject()
        if cfg.rrm.enabled:
            sh_dim = 3 * ((cfg.model.max_sh_degree + 1) ** 2 - 1) if cfg.model.max_sh_degree > 0 else 0
            dim_g = 14 + sh_dim  # xyz(3) + dc(3) + sh_dim + opacity(1) + scale(3) + rotation(4)
            # Hidden state Z^0 = pi(phi(I)): VGG relu1_2 features (64 ch) projected to 128 ch
            dim_z_in = 64
            dim_z_rnn = 128
            # Ablations (Table 5): rrm.hidden_state / rrm.src_error = false drop the
            # corresponding input of f_theta. The layers are still built (so that
            # checkpoints load either way) but excluded from training.
            self.use_pseudo_latent = bool(cfg.rrm.hidden_state)
            self.use_src_error = bool(cfg.rrm.src_error)
            self.z_proj = nn.Conv2d(dim_z_in, dim_z_rnn, kernel_size=1)
            self.recurrent_module = RecurrentUpdateModule(
                dim_g=dim_g,
                dim_z=dim_z_rnn,
                dim_err=67,
                use_pseudo_latent=self.use_pseudo_latent,
                use_src_error=self.use_src_error,
            )
            for param in self.models.parameters():
                param.requires_grad = False
            vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features[:4]
            vgg.eval()
            for param in vgg.parameters():
                param.requires_grad = False   # frozen VGG (phi)
            self.vgg_features = vgg

            self.rgb_norm = nn.GroupNorm(1, 3)    # normalises the RGB residual
            self.feat_norm = nn.GroupNorm(1, 64)  # normalises the VGG feature residual
            # Only the RRM is trained; the backbone and VGG stay frozen.
            self.parameters_to_train = [{"params": self.recurrent_module.parameters()}]
            if self.use_pseudo_latent:
                self.parameters_to_train.append({"params": self.z_proj.parameters()})
            if self.use_src_error:
                self.parameters_to_train.append({"params": self.rgb_norm.parameters()})
                self.parameters_to_train.append({"params": self.feat_norm.parameters()})
            logging.info(f"RRM enabled (backbone frozen): hidden_state={self.use_pseudo_latent}, "
                         f"src_error={self.use_src_error}")

    def set_backproject(self):
        cfg = self.cfg
        backproject_depth = {}
        H = cfg.dataset.height
        W = cfg.dataset.width
        for scale in cfg.model.scales:
            h = H // (2 ** scale)
            w = W // (2 ** scale)
            if cfg.model.shift_rays_half_pixel == "zero":
                shift_rays_half_pixel = 0
            elif cfg.model.shift_rays_half_pixel == "forward":
                shift_rays_half_pixel = 0.5
            elif cfg.model.shift_rays_half_pixel == "backward":
                shift_rays_half_pixel = -0.5
            else:
                raise NotImplementedError
            backproject_depth[str(scale)] = BackprojectDepth(
                cfg.data_loader.batch_size * cfg.model.gaussians_per_pixel, 
                # backprojection can be different if padding was used
                h + 2 * self.cfg.dataset.pad_border_aug, 
                w + 2 * self.cfg.dataset.pad_border_aug,
                shift_rays_half_pixel=shift_rays_half_pixel
            )
        self.backproject_depth = nn.ModuleDict(backproject_depth)

    def target_frame_ids(self, inputs):
        return inputs["target_frame_ids"]

    def all_frame_ids(self, inputs):
        return add_source_frame_id(self.target_frame_ids(inputs))

    def set_train(self):
        """Convert all models to training mode
        """
        for m in self.models.values():
            m.train()
        if hasattr(self, 'recurrent_module'):
            self.recurrent_module.train()
            self.z_proj.train()
            self.rgb_norm.train()
            self.feat_norm.train()
        self.training = True
        self._is_train = True

    def set_eval(self):
        """Convert all models to testing/evaluation mode
        """
        for m in self.models.values():
            m.eval()
        if hasattr(self, 'recurrent_module'):
            self.recurrent_module.eval()
            self.z_proj.eval()
            self.rgb_norm.eval()
            self.feat_norm.eval()
        self.training = False  # run_recurrent_update branches on self.training
        self._is_train = False

    def is_train(self):
        return self._is_train

    def _run_backbone(self, inputs, step):
        """Backbone forward + Gaussian centres (no masking, no RRM, no rendering)."""
        cfg = self.cfg
        if "niagara" in cfg.model.name:
            outputs = self.models["niagara_encoder"](inputs, step)
        elif "unidepth" in cfg.model.name:
            outputs = self.models["unidepth_extended"](inputs, step)
        self.compute_gauss_means(inputs, outputs)
        return outputs

    @torch.no_grad()
    def predict_base(self, inputs, step=0):
        """Run the frozen backbone once and return its (unmasked) Gaussians.

        The result is used to compute the importance mask and is then passed to
        ``forward(..., base_outputs=...)`` so that the backbone is not run twice.
        Only valid when the backbone is frozen (RRM training / evaluation).
        """
        was_training = self.models.training
        self.models.eval()
        outputs = self._run_backbone(inputs, step)
        if was_training:
            self.models.train()
        return outputs

    def forward(self, inputs, step=0, base_outputs=None):
        """Backbone -> (pruning) -> (recurrent refinement) -> rendering.

        Args:
            base_outputs: result of predict_base() if the backbone was already run
                (to compute the pruning mask); otherwise the backbone runs here.
        Returns:
            outputs dict. With the RRM in training mode, a list with one dict per
            iteration (each rendered) for the step-wise loss.
        """
        cfg = self.cfg
        use_rnn = cfg.rrm.enabled
        # The backbone is frozen while training the RRM: eval mode, no gradients.
        freeze_enc = use_rnn and self.training
        if freeze_enc:
            self.models.eval()
        with torch.set_grad_enabled(not freeze_enc):
            if base_outputs is None:
                outputs = self._run_backbone(inputs, step)
            else:
                outputs = base_outputs

            if cfg.model.gaussian_rendering:
                self.process_gt_poses(inputs, outputs)
                if cfg.prune.enabled:
                    self.apply_masks(inputs, outputs, step)

        if cfg.model.gaussian_rendering:
            if use_rnn:
                intermediate_outputs = self.run_recurrent_update(inputs, outputs)
                if not intermediate_outputs:
                    # rrm.iterations = 0: render the (pruned) backbone prediction
                    self.render_images(inputs, outputs, step)
                    return outputs
                if self.training:
                    for out_t in intermediate_outputs:
                        self.render_images(inputs, out_t, step)
                    return intermediate_outputs
                final_out = intermediate_outputs[-1]
                self.render_images(inputs, final_out, step)
                return final_out
            self.render_images(inputs, outputs, step)

        return outputs

    def run_recurrent_update(self, inputs, outputs):
        """Recurrent refinement module (Sec. 3.2).

        Builds the per-Gaussian parameters G^0, hidden state Z^0 = pi(phi(I)) and,
        at every iteration, the source-view error feature E^t, then applies
        (Delta G, Delta Z) = f_theta(G, Z, E). Only Gaussians kept by the pruning
        mask are updated. Returns one outputs dict per iteration.
        """
        cfg = self.cfg
        device = outputs["gauss_means"].device

        B, _, H, W = inputs[("color", 0, 0)].shape
        _, _, H_pad, W_pad = outputs[("depth", 0)].shape   # Gaussian grid (padded)
        N_gpp = self.cfg.model.gaussians_per_pixel
        pad = self.cfg.dataset.pad_border_aug

        use_pseudo_latent = getattr(self, "use_pseudo_latent", True)
        use_src_error = getattr(self, "use_src_error", True)

        # ---- Hidden state Z^0 -------------------------------------------------
        if not use_pseudo_latent:
            # Ablation "w/o hidden-state": f_theta ignores z; pass zeros of the right shape
            z_current = torch.zeros(
                B, N_gpp * H_pad * W_pad, 128, device=device,
                dtype=outputs["gauss_means"].dtype,
            )
        else:
            # Z^0 = pi(phi(I)): frozen VGG relu1_2 features of the (padded) source
            # image, projected to 128 channels and gathered at each Gaussian's pixel.
            src_img = inputs[("color", 0, 0)]  # [B, 3, H, W]
            if pad > 0:
                src_padded = F.pad(src_img, (pad, pad, pad, pad), mode='replicate')
            else:
                src_padded = src_img
            with torch.no_grad():
                vgg_feat = self.vgg_features(src_padded)  # [B, 64, H_pad, W_pad] (stride 1)
            latent_z = self.z_proj(vgg_feat)              # [B, 128, H_pad, W_pad]

            # Gather pi: sample at each Gaussian's grid position. For pixel-aligned
            # backbones this is the identity; grid_sample keeps it general.
            h_lin = torch.linspace(-1.0, 1.0, H_pad, device=device)
            w_lin = torch.linspace(-1.0, 1.0, W_pad, device=device)
            grid_h, grid_w = torch.meshgrid(h_lin, w_lin, indexing='ij')
            uv = torch.stack([grid_w, grid_h], dim=-1)                   # (x, y) order
            uv = uv.view(1, H_pad * W_pad, 1, 2).expand(B, -1, -1, -1)  # [B, H*W, 1, 2]
            z_sampled = F.grid_sample(
                latent_z, uv,
                mode='bilinear', align_corners=True, padding_mode='border'
            )  # [B, 128, H*W, 1]
            z_sampled = z_sampled.squeeze(-1).permute(0, 2, 1)  # [B, H*W, 128]

            # The K Gaussians of a pixel share the same feature
            z_current = z_sampled.unsqueeze(1).repeat(1, N_gpp, 1, 1)
            z_current = rearrange(z_current, 'b n hw c -> b (n hw) c')  # [B, K*H*W, 128]

        # ---- Gaussian parameters G^0 ------------------------------------------
        # Layout: xyz(3), DC colour(3), SH, opacity (logit, 1), scale (log, 3), rotation(4)
        pos_input_frame = outputs["gauss_means"].float()
        features_rest = outputs["gauss_features_rest"] if cfg.model.max_sh_degree > 0 else None
        g_current = torch.cat([
            rearrange(pos_input_frame[:, :3, :], "(b n) c l -> b (n l) c", b=B, n=N_gpp),
            rearrange(outputs["gauss_features_dc"], "(b n) c h w -> b (n h w) c", b=B, n=N_gpp),
            rearrange(features_rest, "(b n) (sh c) h w -> b (n h w) (sh c)", b=B, n=N_gpp, c=3).flatten(2) if cfg.model.max_sh_degree > 0 else torch.empty(B, B*N_gpp*H_pad*W_pad, 0, device=device),
            rearrange(torch.logit(outputs["gauss_opacity"].clamp(1e-6, 1-1e-6), eps=1e-6), "(b n) c h w -> b (n h w) c", b=B, n=N_gpp),
            rearrange(torch.log(outputs["gauss_scaling"] / cfg.model.scale_lambda + 1e-8), "(b n) c h w -> b (n h w) c", b=B, n=N_gpp),
            rearrange(outputs["gauss_rotation"], "(b n) c h w -> b (n h w) c", b=B, n=N_gpp)
        ], dim=-1)

        # ---- Number of iterations T -------------------------------------------
        # Training: T ~ U{rrm.train_iterations} per batch (as in ReSplat); evaluation: rrm.iterations
        if self.training:
            _t_min, _t_max = cfg.rrm.train_iterations
            _t_min = max(1, _t_min)
            num_iterations = random.randint(_t_min, _t_max)
        else:
            num_iterations = cfg.rrm.iterations
        intermediate_outputs = []

        rest_dim     = 3 * ((cfg.model.max_sh_degree + 1) ** 2 - 1) if cfg.model.max_sh_degree > 0 else 0
        idx          = 6 + rest_dim   # index of opacity in g
        num_sh_coeffs = (cfg.model.max_sh_degree + 1) ** 2 - 1 if cfg.model.max_sh_degree > 0 else 0

        for i in range(num_iterations):
            # ---- Source-view error feature E^t (Eq. 4) -------------------------
            # Render the current Gaussians at the source view and take the residual
            # in RGB and VGG feature space, R = [I - I^t ; phi(I) - phi(I^t)] (67 ch).
            # Each Gaussian takes the residual at its source pixel (zero in the padding).
            # Computed without gradients, outside the checkpointed MLP: the rasterizer
            # keeps dynamically sized buffers that cannot be recomputed by checkpoint.
            if not use_src_error:
                # Ablation "w/o src view error": f_theta ignores E; pass zeros
                err_features = torch.zeros(
                    B, N_gpp * H_pad * W_pad, 67,
                    device=device, dtype=g_current.dtype,
                )
            else:
              with torch.no_grad():
                xyz_in   = g_current[..., 0:3]
                dc_in    = g_current[..., 3:6]
                rest_in  = g_current[..., 6:6+rest_dim]
                opac_in  = torch.sigmoid(g_current[..., idx:idx+1])
                scale_in = (torch.exp(g_current[..., idx+1:idx+4]) * cfg.model.scale_lambda).clamp(min=1e-6)
                rot_in   = g_current[..., idx+4:idx+8]
                pc_b_float = {
                    "xyz":           xyz_in,
                    "opacity":       opac_in,
                    "scaling":       scale_in,
                    "rotation":      rot_in,
                    "features_dc":   dc_in.unsqueeze(2),
                    "features_rest": rest_in.reshape(B, -1, num_sh_coeffs, 3)
                                     if cfg.model.max_sh_degree > 0
                                     else torch.empty((B, xyz_in.shape[1], 0, 3), device=device)
                }

                rgbs  = []
                K_tgt = inputs[("K_tgt", 0)]
                T_eye = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)

                for b in range(B):
                    focals_pixels = torch.diag(K_tgt[b])[:2]
                    fovY = focal2fov(focals_pixels[1].item(), H)
                    fovX = focal2fov(focals_pixels[0].item(), W)
                    px_NDC, py_NDC = K_to_NDC_pp(Kx=K_tgt[b][0, 2], Ky=K_tgt[b][1, 2], H=H, W=W)

                    proj_mtrx            = getProjectionMatrix(cfg.dataset.znear, cfg.dataset.zfar, fovX, fovY, pX=px_NDC, pY=py_NDC).to(device)
                    world_view_transform = T_eye[b].transpose(0, 1).float()
                    camera_center        = (-world_view_transform[3, :3] @ world_view_transform[:3, :3].transpose(0, 1)).float()
                    proj_mtrx            = proj_mtrx.transpose(0, 1).float()
                    full_proj_transform  = (world_view_transform @ proj_mtrx).float()
                    bg_color             = torch.tensor(cfg.model.bg_colour, dtype=torch.float32, device=device)

                    pc_single = {k: v[b].contiguous() for k, v in pc_b_float.items()}
                    out = render_predicted(cfg, pc_single, world_view_transform, full_proj_transform, proj_mtrx, camera_center, (fovX, fovY), (H, W), bg_color, cfg.model.max_sh_degree)
                    rgbs.append(out["render"])

                rendered_src = torch.stack(rgbs, dim=0)

                target_aug = inputs[("color_aug", 0, 0)]
                gt_src     = target_aug[:, :, pad:-pad, pad:-pad] if pad > 0 else target_aug

                error_img_rgb  = gt_src - rendered_src
                feat_gt        = self.vgg_features.to(device)(gt_src)
                feat_render    = self.vgg_features.to(device)(rendered_src)
                error_img_feat = feat_gt - feat_render

                error_img_rgb_norm  = self.rgb_norm(error_img_rgb)     # [B, 3, H, W]
                error_img_feat_norm = self.feat_norm(error_img_feat)   # [B, 64, H, W]

                error_img     = torch.cat([error_img_rgb_norm, error_img_feat_norm], dim=1)  # [B, 67, H, W]
                error_img_pad = torch.nn.functional.pad(error_img, (pad, pad, pad, pad), mode='constant', value=0.0) if pad > 0 else error_img

                err_features = error_img_pad.unsqueeze(1).repeat(1, N_gpp, 1, 1, 1)
                err_features = rearrange(err_features, 'b n c h w -> b (n h w) c')

            # ---- Update (Eq. 2-3), only for the surviving Gaussians ------------
            # Only the MLP is gradient-checkpointed (no rendering inside).
            def rnn_mlp_fn(g_in, z_in, err_feat):
                if ("prune_mask", 0) in inputs:
                    mask_final = inputs[("prune_mask", 0)]
                    mask_flat  = rearrange(mask_final, 'b n 1 h w -> b (n h w)').bool()
                    N_keep     = mask_flat[0].sum().item()

                    g_pruned   = g_in[mask_flat].view(B, N_keep, -1)
                    z_pruned   = z_in[mask_flat].view(B, N_keep, -1)
                    err_pruned = err_feat[mask_flat].view(B, N_keep, -1)

                    delta_g, delta_z = self.recurrent_module(g_pruned, z_pruned, err_pruned)

                    delta_g_full = torch.zeros_like(g_in)
                    delta_g_full[mask_flat] = delta_g.view(-1, delta_g.shape[-1]).to(delta_g_full.dtype)
                    delta_z_full = torch.zeros_like(z_in)
                    delta_z_full[mask_flat] = delta_z.view(-1, delta_z.shape[-1]).to(delta_z_full.dtype)

                    return g_in + delta_g_full, z_in + delta_z_full
                else:
                    delta_g, delta_z = self.recurrent_module(g_in, z_in, err_feat)
                    return g_in + delta_g, z_in + delta_z

            g_out, z_out = checkpoint(
                rnn_mlp_fn,
                g_current,
                z_current,
                err_features,
                use_reentrant=False,
            )

            # ---- Back to the backbone's output format ---------------------------
            xyz_upd_rearranged = rearrange(g_out[..., 0:3], 'b (n l) c -> (b n) c l', b=B, n=N_gpp)

            out_t = outputs.copy()
            if outputs["gauss_means"].shape[1] == 4:
                out_t["gauss_means"] = torch.cat([xyz_upd_rearranged, outputs["gauss_means"][:, 3:4, :]], dim=1)
            else:
                out_t["gauss_means"] = xyz_upd_rearranged

            out_t["gauss_features_dc"] = rearrange(g_out[..., 3:6], 'b (n h w) c -> (b n) c h w', b=B, n=N_gpp, h=H_pad, w=W_pad)
            if rest_dim > 0:
                out_t["gauss_features_rest"] = rearrange(g_out[..., 6:6+rest_dim], 'b (n h w) (sh c) -> (b n) (sh c) h w', b=B, n=N_gpp, h=H_pad, w=W_pad, c=3)
            out_t["gauss_opacity"]  = torch.sigmoid(rearrange(g_out[..., idx:idx+1],   'b (n h w) c -> (b n) c h w', b=B, n=N_gpp, h=H_pad, w=W_pad))
            out_t["gauss_scaling"]  = (torch.exp(rearrange(g_out[..., idx+1:idx+4], 'b (n h w) c -> (b n) c h w', b=B, n=N_gpp, h=H_pad, w=W_pad)) * cfg.model.scale_lambda).clamp(min=1e-6)
            _rot_raw = rearrange(g_out[..., idx+4:idx+8], 'b (n h w) c -> (b n) c h w', b=B, n=N_gpp, h=H_pad, w=W_pad)
            out_t["gauss_rotation"] = F.normalize(_rot_raw, dim=1)

            # Truncate the graph between iterations: each iteration's loss only
            # back-propagates through its own update.
            g_current = g_out.detach()
            z_current = z_out.detach()

            intermediate_outputs.append(out_t)

        return intermediate_outputs

    def apply_masks(self, inputs, outputs, step):
        """Prune by zeroing the opacity of Gaussians outside ``inputs[("prune_mask", 0)]``.

        The mask ([B, K, 1, H, W], from misc.pruning.compute_prune_mask) is also used
        by the RRM, which only updates the surviving Gaussians.
        """
        if ("prune_mask", 0) not in inputs:
            raise ValueError("prune.enabled=true but inputs has no ('prune_mask', 0); "
                             "compute it with misc.pruning.compute_prune_mask first.")
        mask = inputs[("prune_mask", 0)].squeeze(2).float()        # [B, K, H, W]
        B, K, H, W = mask.shape
        if K != self.cfg.model.gaussians_per_pixel:
            raise ValueError(f"prune mask has {K} layers, expected {self.cfg.model.gaussians_per_pixel}")
        mask_expanded = mask.contiguous().view(B * K, 1, H, W)
        outputs["gauss_opacity"] = outputs["gauss_opacity"] * mask_expanded

        # Mask images and kept-ratio statistics (overall / inside the source image)
        with torch.no_grad():
            pad = self.cfg.dataset.pad_border_aug
            inner = mask[..., pad:-pad, pad:-pad] if pad > 0 else mask
            outputs["stats/total_active_ratio"] = mask_expanded.mean().item()
            if K == 2:
                outputs["generated_mask_fg"] = mask[:, 0:1]
                outputs["generated_mask_bg"] = mask[:, 1:2]
                outputs["stats/fg_active_ratio"] = mask[:, 0].mean().item()
                outputs["stats/bg_active_ratio"] = mask[:, 1].mean().item()
                outputs["stats/inner_fg_active_ratio"] = inner[:, 0].mean().item()
                outputs["stats/inner_bg_active_ratio"] = inner[:, 1].mean().item()
            else:
                outputs["generated_mask"] = mask
                outputs["stats/inner_active_ratio"] = inner.mean().item()


    def compute_gauss_means(self, inputs, outputs):
        cfg = self.cfg
        scale = self.cfg.model.scales[0]
        depth = outputs[('depth', scale)]
        B, _, H, W = depth.shape
        inv_K = outputs[("inv_K_src", scale)]
        if self.cfg.model.gaussians_per_pixel > 1:
            inv_K = rearrange(inv_K[:,None,...].
                              repeat(1, self.cfg.model.gaussians_per_pixel, 1, 1),
                              'b n ... -> (b n) ...')
        # back project depth to world splace
        xyz = self.backproject_depth[str(scale)](depth, inv_K)
        if cfg.model.predict_offset:
            offset = outputs["gauss_offset"]
            if cfg.model.scaled_offset:
                offset = offset * depth.detach()
            offset = offset.view(B, 3, -1)
            zeros = torch.zeros(B, 1, H * W, device=depth.device)
            offset = torch.cat([offset, zeros], 1)
            xyz = xyz + offset # [B, 4, W*H]
        inputs[("inv_K_src", scale)] = inv_K
        outputs["gauss_means"] = xyz

    @torch.no_grad()
    def process_gt_poses(self, inputs, outputs):
        cfg = self.cfg
        keyframe = 0
        for f_i in self.target_frame_ids(inputs):
            if ("T_c2w", f_i) not in inputs:
                continue
            T_0 = inputs[("T_c2w", keyframe)]
            T_i = inputs[("T_c2w", f_i)]
            if ("T_w2c", keyframe) in inputs.keys():
                T_0_inv = inputs[("T_w2c", keyframe)]
            else:
                T_0_inv = torch.linalg.inv(T_0.float()).to(T_0.dtype)
            if ("T_w2c", f_i) in inputs.keys():
                T_i_inv = inputs[("T_w2c", f_i)]
            else:
                T_i_inv = torch.linalg.inv(T_i.float()).to(T_i.dtype)

            outputs[("cam_T_cam", 0, f_i)] = (T_i_inv @ T_0).to(T_0.dtype)
            outputs[("cam_T_cam", f_i, 0)] = (T_0_inv @ T_i).to(T_0.dtype)
            # if T_i_inv.dtype == torch.float16 and T_0.dtype == torch.float16:
            #     outputs[("cam_T_cam", 0, f_i)] = (T_i_inv @ T_0).half()
            # else:
            #     outputs[("cam_T_cam", 0, f_i)] = T_i_inv @ T_0
            # if T_0_inv.dtype == torch.float16 and T_i.dtype == torch.float16:
            #     outputs[("cam_T_cam", f_i, 0)] = (T_0_inv @ T_i).half()
            # else:
            #     outputs[("cam_T_cam", f_i, 0)] = T_0_inv @ T_i


        if cfg.dataset.scale_pose_by_depth:
            B = cfg.data_loader.batch_size
            depth_padded = outputs[("depth", 0)].detach()
            # only use the depth in the unpadded image for scale estimation
            depth = depth_padded[:, :, 
                                 self.cfg.dataset.pad_border_aug:depth_padded.shape[2]-self.cfg.dataset.pad_border_aug,
                                 self.cfg.dataset.pad_border_aug:depth_padded.shape[3]-self.cfg.dataset.pad_border_aug]
            sparse_depth = inputs[("depth_sparse", 0)]

            scales = []
            for k in range(B):
                depth_k = depth[[k * self.cfg.model.gaussians_per_pixel], ...]
                sparse_depth_k = sparse_depth[k]
                if ("scale_colmap", 0) in inputs.keys():
                    scale = inputs[("scale_colmap", 0)][k]
                else:
                    if self.is_train():
                        scale = estimate_depth_scale(depth_k, sparse_depth_k)
                    else:
                        scale = estimate_depth_scale_ransac(depth_k, sparse_depth_k)
                scales.append(scale)
            scale = torch.tensor(scales, device=depth.device).unsqueeze(dim=1)
            outputs[("depth_scale", 0)] = scale

            for f_i in self.target_frame_ids(inputs):
                T = outputs[("cam_T_cam", 0, f_i)]
                T[:, :3, 3] = T[:, :3, 3] * scale
                outputs[("cam_T_cam", 0, f_i)] = T
                T = outputs[("cam_T_cam", f_i, 0)]
                T[:, :3, 3] = T[:, :3, 3] * scale
                outputs[("cam_T_cam", f_i, 0)] = T

    def render_images(self, inputs, outputs, step=0):
        """Generate the warped (reprojected) color images for a minibatch.
        Generated images are saved into the `outputs` dictionary.
        """
        cfg = self.cfg
        B, _, H, W = inputs["color", 0, 0].shape

        for scale in [0]: #cfg.model.scales:
            pos_input_frame = outputs["gauss_means"].float()
            K = inputs[("K_tgt", 0)]
            device = pos_input_frame.device
            dtype = pos_input_frame.dtype

            frame_ids = self.all_frame_ids(inputs)

            for frame_id in frame_ids:
                if frame_id == 0:
                    T = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).repeat(B, 1, 1)
                else:
                    if ('cam_T_cam', 0, frame_id) not in outputs:
                        continue
                    T = outputs[('cam_T_cam', 0, frame_id)]

                if cfg.train.use_gt_poses:
                    pos = pos_input_frame
                else:
                    P = rearrange(T[:, :3, :][:, None, ...].repeat(1, self.cfg.model.gaussians_per_pixel, 1, 1),
                                  'b n ... -> (b n) ...')
                    pos = torch.matmul(P, pos_input_frame)

                point_clouds = {
                    "xyz": rearrange(pos[:, :3, :], "(b n) c l -> b (n l) c", n=self.cfg.model.gaussians_per_pixel),
                    "opacity": rearrange(outputs["gauss_opacity"], "(b n) c h w -> b (n h w) c", n=self.cfg.model.gaussians_per_pixel),
                    "scaling": rearrange(outputs["gauss_scaling"], "(b n) c h w -> b (n h w) c", n=self.cfg.model.gaussians_per_pixel),
                    "rotation": rearrange(outputs["gauss_rotation"], "(b n) c h w -> b (n h w) c", n=self.cfg.model.gaussians_per_pixel),
                    "features_dc": rearrange(outputs["gauss_features_dc"], "(b n) c h w -> b (n h w) 1 c", n=self.cfg.model.gaussians_per_pixel)
                }
                if cfg.model.max_sh_degree > 0:
                    point_clouds["features_rest"] = rearrange(outputs["gauss_features_rest"], "(b n) (sh c) h w -> b (n h w) sh c", c=3, n=self.cfg.model.gaussians_per_pixel)

                rgbs = []
                depths = []

                for b in range(B):
                    # camera projection matrix
                    K_tgt = inputs[("K_tgt", frame_id)]
                    focals_pixels = torch.diag(K_tgt[b])[:2]
                    fovY = focal2fov(focals_pixels[1].item(), H)
                    fovX = focal2fov(focals_pixels[0].item(), W)
                    px_NDC, py_NDC = K_to_NDC_pp(Kx=K_tgt[b][0, 2], Ky=K_tgt[b][1, 2], H=H, W=W)
                    proj_mtrx = getProjectionMatrix(cfg.dataset.znear, cfg.dataset.zfar, fovX, fovY, pX=px_NDC, pY=py_NDC).to(device)
                    world_view_transform = T[b].transpose(0, 1).float()
                    camera_center = (-world_view_transform[3, :3] @ world_view_transform[:3, :3].transpose(0, 1)).float()
                    proj_mtrx = proj_mtrx.transpose(0, 1).float() # [4, 4]
                    full_proj_transform = (world_view_transform@proj_mtrx).float()
                    # use random background for the better opacity learning
                    if cfg.model.randomise_bg_colour and self.is_train():
                        bg_color = torch.rand(3, dtype=dtype, device=device)
                    else:
                        bg_color = torch.tensor(cfg.model.bg_colour, dtype=dtype, device=device)

                    pc_b = {k: v[b] for k, v in point_clouds.items()}
                    # eval.benchmark_mode: drop pruned Gaussians physically and time the
                    # rasterization alone (rendering-speed measurement)
                    is_benchmark = getattr(cfg.eval, "benchmark_mode", False) and not self.is_train()

                    if is_benchmark:
                        keep_mask = pc_b["opacity"].squeeze(-1) > 1e-4
                        pc = {k: v[keep_mask].contiguous().float() for k, v in pc_b.items()}

                        start_render = torch.cuda.Event(enable_timing=True)
                        end_render = torch.cuda.Event(enable_timing=True)

                        start_render.record()
                        out = render_predicted(
                            cfg, pc, world_view_transform, full_proj_transform, proj_mtrx,
                            camera_center, (fovX, fovY), (H, W), bg_color, cfg.model.max_sh_degree
                        )
                        end_render.record()
                        end_render.synchronize()
                        render_ms = start_render.elapsed_time(end_render)
                        if "benchmark_time_ms" not in outputs:
                            outputs["benchmark_time_ms"] = []
                            outputs["benchmark_num_gaussians"] = []
                        outputs["benchmark_time_ms"].append(render_ms)
                        outputs["benchmark_num_gaussians"].append(pc["xyz"].shape[0])

                    else:
                        pc = {k: v.contiguous().float() for k, v in pc_b.items()}
                        out = render_predicted(
                            cfg, pc, world_view_transform, full_proj_transform, proj_mtrx,
                            camera_center, (fovX, fovY), (H, W), bg_color, cfg.model.max_sh_degree
                        )
                    rgb = out["render"]
                    rgbs.append(rgb)
                    if "depth" in out:
                        depths.append(out["depth"])

                rbgs = torch.stack(rgbs, dim=0)
                outputs[("color_gauss", frame_id, scale)] = rbgs

                if "depth" in out:
                    depths = torch.stack(depths, dim=0)
                    outputs[("depth_gauss", frame_id, scale)] = depths

    def checkpoint_dir(self):
        # in the run directory (absolute: load_model resolves relative paths against the repo root)
        return Path("checkpoints").absolute()

    def save_model(self, optimiser, step, ema=None):
        """save model weights to disk"""
        save_folder = self.checkpoint_dir()
        save_folder.mkdir(exist_ok=True, parents=True)

        save_path = save_folder / f"model_{step:07}.pth"
        logging.info(f"saving checkpoint to {str(save_path)}")

        model = ema.ema_model if ema is not None else self
        save_dict = {
            "model": model.state_dict(),
            "version": "1.0",
            "optimiser": optimiser.state_dict(),
            "step": step
        }
        torch.save(save_dict, save_path)

        num_ckpts = self.cfg.run.num_keep_ckpts
        ckpts = sorted(list(save_folder.glob("model_*.pth")), reverse=True)
        if len(ckpts) > num_ckpts:
            for ckpt in ckpts[num_ckpts:]:
                ckpt.unlink()

    def load_model(self, weights_path, optimiser=None, device="cpu", ckpt_ids=0):
        """load model(s) from disk"""
        weights_path = repo_path(weights_path)  # relative paths: repo root

        if weights_path.is_dir():
            ckpts = sorted(list(weights_path.glob("model_*.pth")), reverse=True)
            weights_path = ckpts[ckpt_ids]
        logging.info(f"Loading weights from {weights_path}...")
        state_dict = torch.load(weights_path, map_location=torch.device(device))

        # Official Niagara checkpoints store the encoder as models.unidepth_extended.*;
        # here it is registered as models.niagara_encoder.*, so rename the prefix.
        src_keys = list(state_dict["model"].keys())
        is_niagara_target = "niagara_encoder" in self.models
        is_niagara_ckpt = any(k.startswith("models.unidepth_extended.") for k in src_keys)
        remap_niagara = is_niagara_target and is_niagara_ckpt
        if remap_niagara:
            logging.info("Remapping ckpt prefix: models.unidepth_extended.* -> models.niagara_encoder.*")

        # Niagara's UniDepth / StableNormal are loaded from torch.hub in __init__;
        # skip their (redundant) copies in the checkpoint, which may not match the
        # installed versions.
        niagara_skip_substrings = (
            "niagara_encoder.unidepth.",
            "niagara_encoder.normal_predictor.",
        )

        new_dict = {}
        skipped = 0
        for k, v in state_dict["model"].items():
            if "backproject_depth" in k:
                new_dict[k] = self.state_dict()[k].clone()
                continue
            if remap_niagara and k.startswith("models.unidepth_extended."):
                k = "models.niagara_encoder." + k[len("models.unidepth_extended."):]
            if remap_niagara and any(s in k for s in niagara_skip_substrings):
                skipped += 1
                continue
            new_dict[k] = v.clone()
        if remap_niagara and skipped > 0:
            logging.info(f"Skipped {skipped} unidepth/normal_predictor keys (already initialized via torch.hub.load).")
        # RRM-only checkpoints (tools/convert_rrm_ckpt.py) carry no backbone
        # weights; the backbone must have been loaded before from pretrain_ckpt.
        has_backbone = any(k.startswith("models.") for k in new_dict)
        if has_backbone:
            self._backbone_loaded = True
        elif not getattr(self, "_backbone_loaded", False):
            raise RuntimeError(
                f"{weights_path} is an RRM-only checkpoint (no backbone weights). "
                "Load the backbone first, e.g. set ++pretrain_ckpt=<backbone checkpoint>."
            )
        else:
            logging.info("RRM-only checkpoint: keeping the already-loaded backbone.")
        load_info = self.load_state_dict(new_dict, strict=False)
        if not has_backbone:
            # Every RRM parameter must come from this checkpoint.
            rrm_missing = [k for k in load_info.missing_keys if not k.startswith("models.")
                           and "backproject_depth" not in k]
            if rrm_missing:
                raise RuntimeError(f"RRM-only checkpoint is missing keys: {rrm_missing[:10]}")
        # Report unexpected gaps. Expected to be missing: the RRM when loading a
        # backbone checkpoint (it comes from the RRM checkpoint), the backbone when
        # loading an RRM-only checkpoint, and the frozen UniDepth / StableNormal
        # networks, which are loaded from torch.hub (not stored in the checkpoints).
        logging.info(f"load_state_dict: missing={len(load_info.missing_keys)}, "
                     f"unexpected={len(load_info.unexpected_keys)}")
        if has_backbone:
            hub_prefixes = tuple(f"models.{enc}.{sub}." for enc in ("unidepth_extended", "niagara_encoder")
                                 for sub in ("unidepth", "normal_predictor"))
            backbone_missing = [
                k for k in load_info.missing_keys
                if k.startswith("models.") and "backproject_depth" not in k
                and not k.startswith(hub_prefixes)
            ]
            if backbone_missing:
                logging.warning(f"Backbone keys missing from {weights_path.name}: {backbone_missing[:20]}")
        if load_info.unexpected_keys:
            logging.warning(f"Unexpected keys: {load_info.unexpected_keys[:20]}")

        # loading adam state
        if optimiser is not None:
            optimiser.load_state_dict(state_dict["optimiser"])
            for state in optimiser.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
            self.step = state_dict["step"]
