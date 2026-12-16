"""SHARP-specific recurrent refinement pipeline.

Forward path:
    image (sRGB) -> SHARP.predictor -> Gaussians3D (colors in linearRGB)
                                    -> g_current (flat tensor, dim=14)
                                    -> RNN loop:
                                         render at SRC view (gsplat, linearRGB)
                                         -> linearRGB2sRGB
                                         -> compute err (rgb + VGG feature diff in sRGB)
                                         -> recurrent_module.forward()
                                         -> update params (logit/log space)
                                    -> intermediate outputs as list[Gaussians3D]

Colour spaces:
    - SHARP Gaussian colours (and the colour slice of g) are linear RGB.
    - GSplatRenderer(color_space="linearRGB") converts to sRGB internally, so
      its output is sRGB, like the ground-truth images and the VGG input. It is
      therefore compared directly (no extra linear->sRGB conversion).

Cameras:
    - All renderings use a pinhole camera at the original resolution (W, H) with
      fx = fy = f_px, as in the SHARP CLI (sharp.cli.render.render_gaussians).
    - The error feature is computed at (H, W) and resized to SHARP's 768 x 768
      Gaussian grid, so that each Gaussian takes the residual at its pixel.

Trainable parameters: recurrent_module, z_proj, rgb_norm, feat_norm.
The SHARP predictor and VGG are frozen.
"""

import hashlib
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from einops import rearrange

from sharp.cli.predict import predict_image
from sharp.utils.gaussians import Gaussians3D
from sharp.utils.gsplat import GSplatRenderer

from models.recurrent.recurrent_update import RecurrentUpdateModule
from misc.pruning import edge_map as compute_rgb_laplacian_norm


class SharpRNNPipeline(nn.Module):
    """SHARP gaussians + recurrent refinement using gsplat rendering."""

    SHARP_INTERNAL_RES = 1536           # SHARP's internal input resolution
    SHARP_OUTPUT_RES = 768              # Gaussian grid resolution (= internal // 2)
    NUM_LAYERS = 2                      # Gaussians per pixel (SHARP default)
    DIM_G = 14                          # xyz(3)+colors(3)+opac(1)+scale(3)+rot(4)
    DIM_Z = 128
    DIM_ERR = 67                        # rgb(3) + vgg_feat(64)

    # slices of the flat parameter vector g
    IDX_XYZ = slice(0, 3)
    IDX_COLORS = slice(3, 6)
    IDX_OPACITY = slice(6, 7)
    IDX_SCALE = slice(7, 10)
    IDX_ROTATION = slice(10, 14)

    def __init__(
        self,
        sharp_predictor: nn.Module,
        keep_ratio: float = 1.0,
        mask: str = "im",
        edge_weight: float = 2.0,
        selection: str = "sample",
    ):
        """
        Args:
            sharp_predictor: SHARP predictor (frozen)
            keep_ratio: fraction r of Gaussians kept (1.0 disables pruning)
            mask: "im" (Importance Mask) or "rm" (Random Mask with the IM's per-layer counts)
            edge_weight: lambda_edge in S = lambda_edge * E + alpha (Eq. 1)
            selection: "sample" (weighted sampling without replacement, paper) or "topk"
        """
        super().__init__()
        if mask not in ("im", "rm"):
            raise ValueError(f"mask must be 'im' or 'rm', got {mask!r}")
        if selection not in ("sample", "topk"):
            raise ValueError(f"selection must be 'sample' or 'topk', got {selection!r}")
        self.keep_ratio = float(keep_ratio)
        self.mask = mask
        self.selection = selection
        self.edge_weight = float(edge_weight)

        # SHARP predictor (frozen)
        self.sharp_predictor = sharp_predictor
        self.sharp_predictor.eval()
        for p in self.sharp_predictor.parameters():
            p.requires_grad = False

        # RRM update network (separate weights from Flash3D/Niagara; dim_g = 14)
        self.recurrent_module = RecurrentUpdateModule(
            dim_g=self.DIM_G, dim_z=self.DIM_Z, dim_err=self.DIM_ERR,
        )

        # Frozen VGG-16 relu1_2 features (phi), sRGB input
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1).features[:4]
        vgg.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg_features = vgg

        # z_proj: VGG 64 ch -> hidden state 128 ch
        self.z_proj = nn.Conv2d(64, self.DIM_Z, kernel_size=1)

        # normalisation of the error feature (as for Flash3D)
        self.rgb_norm = nn.GroupNorm(1, 3)
        self.feat_norm = nn.GroupNorm(1, 64)

        # gsplat renderer (as in the SHARP CLI; converts linear RGB to sRGB)
        self.renderer = GSplatRenderer(color_space="linearRGB")

        # Mask of the last forward_from_gaussians call (None without pruning), used
        # for visualisation: mask_flat [B, N] bool, importance [B, N], opacity [B, N],
        # edge_fg [B, S*S], n_layers, layer_size, S, keep_ratio, mask, selection
        self.last_mask_info: dict | None = None

    # ==========================================================================
    # Gaussians3D <-> flat parameter tensor
    # ==========================================================================
    def gaussians_to_g(self, gaussians: Gaussians3D) -> torch.Tensor:
        """Gaussians3D -> [B, N, 14] (opacity as logit, scale as log, colours linear RGB)."""
        opacity_logit = torch.logit(
            gaussians.opacities.clamp(1e-6, 1 - 1e-6), eps=1e-6,
        ).unsqueeze(-1)                                              # [B, N, 1]
        scale_log = torch.log(gaussians.singular_values + 1e-8)      # [B, N, 3]
        return torch.cat([
            gaussians.mean_vectors,    # [B, N, 3]
            gaussians.colors,          # [B, N, 3]  linear RGB
            opacity_logit,             # [B, N, 1]
            scale_log,                 # [B, N, 3]
            gaussians.quaternions,     # [B, N, 4]
        ], dim=-1)                     # [B, N, 14]

    def g_to_gaussians(self, g: torch.Tensor) -> Gaussians3D:
        """[B, N, 14] -> Gaussians3D (activations applied; colours linear RGB).

        mean_vectors is made contiguous: some gsplat builds mishandle strided views.
        """
        return Gaussians3D(
            mean_vectors=g[..., self.IDX_XYZ].contiguous(),
            colors=g[..., self.IDX_COLORS].clamp(0, 1),
            opacities=torch.sigmoid(g[..., self.IDX_OPACITY]).squeeze(-1),
            singular_values=torch.exp(g[..., self.IDX_SCALE]).clamp(min=1e-6),
            quaternions=F.normalize(g[..., self.IDX_ROTATION], dim=-1),
        )

    # ==========================================================================
    # Hidden state Z^0 = pi(phi(I)) on the 768 x 768 Gaussian grid
    # ==========================================================================
    def build_z_current(self, image_srgb_b3hw: torch.Tensor) -> torch.Tensor:
        """sRGB image [B, 3, H, W] -> z [B, num_layers*768*768, 128]."""
        B = image_srgb_b3hw.shape[0]
        S = self.SHARP_OUTPUT_RES

        image_768 = F.interpolate(
            image_srgb_b3hw, size=(S, S), mode="bilinear", align_corners=True,
        )
        with torch.no_grad():
            feat = self.vgg_features(image_768)                  # [B, 64, S, S]
        z_2d = self.z_proj(feat)                                 # [B, 128, S, S]

        z = z_2d.unsqueeze(1).expand(B, self.NUM_LAYERS, self.DIM_Z, S, S)
        return rearrange(z, "b n c h w -> b (n h w) c")          # [B, N, 128]

    # ==========================================================================
    # Source-view error feature E^t (Eq. 4)
    # ==========================================================================
    def compute_err(
        self,
        gaussians: Gaussians3D,
        gt_srgb_orig: torch.Tensor,
        src_extrinsics: torch.Tensor,
        src_intrinsics_pinhole: torch.Tensor,
    ) -> torch.Tensor:
        """Render at the source view, take RGB + VGG residuals, resize to the Gaussian grid.

        No gradients: E^t is a fixed feedback signal for the update network.

        Args:
            gaussians: current Gaussians (colours linear RGB)
            gt_srgb_orig: source image [B, 3, H, W], sRGB in [0, 1], original resolution
            src_extrinsics: [B, 4, 4] source camera (identity)
            src_intrinsics_pinhole: [B, 4, 4] pinhole K (fx = fy = f_px)
        Returns:
            err: [B, num_layers*768*768, 67]
        """
        S = self.SHARP_OUTPUT_RES
        _, _, H, W = gt_srgb_orig.shape

        with torch.no_grad():
            # render at the original resolution
            try:
                rendered = self.renderer(
                    gaussians,
                    extrinsics=src_extrinsics,
                    intrinsics=src_intrinsics_pinhole,
                    image_width=W, image_height=H,
                ).color                                              # [B, 3, H, W] sRGB
            except Exception as e:
                # print the inputs to help diagnose rasterizer failures
                print(f"[compute_err] renderer FAILED: {type(e).__name__}: {e}")
                print(f"  N gaussians = {gaussians.mean_vectors.shape[1]}, render = {W}x{H}")
                print(f"  mean_vectors range=[{gaussians.mean_vectors.min().item():.4f}, "
                      f"{gaussians.mean_vectors.max().item():.4f}]")
                _z = gaussians.mean_vectors[..., 2]
                print(f"  z (depth) range=[{_z.min().item():.4f}, {_z.max().item():.4f}]")
                print(f"  scale range=[{gaussians.singular_values.min().item():.4e}, "
                      f"{gaussians.singular_values.max().item():.4e}]")
                print(f"  src_intrinsics_pinhole:\n{src_intrinsics_pinhole.cpu().numpy()}")
                raise

            # RGB and VGG feature residuals at the original resolution
            feat_rendered = self.vgg_features(rendered)              # [B, 64, H, W]
            feat_gt = self.vgg_features(gt_srgb_orig)
            rgb_err = self.rgb_norm(rendered - gt_srgb_orig)         # [B, 3, H, W]
            feat_err = self.feat_norm(feat_rendered - feat_gt)       # [B, 64, H, W]
            err_orig = torch.cat([rgb_err, feat_err], dim=1)         # [B, 67, H, W]

            # Resize to the 768 x 768 Gaussian grid: grid cell (i, j) corresponds to
            # image position (i*W/768, j*H/768), so bilinear resizing keeps the alignment.
            err_2d = F.interpolate(
                err_orig, size=(S, S), mode="bilinear", align_corners=True,
            )                                                        # [B, 67, S, S]

            # the Gaussians of all layers at a pixel share its residual
            B = err_2d.shape[0]
            err = err_2d.unsqueeze(1).expand(B, self.NUM_LAYERS, self.DIM_ERR, S, S)
            return rearrange(err, "b n c h w -> b (n h w) c")        # [B, N, 67]

    # ==========================================================================
    # Scale alignment and camera helpers
    # ==========================================================================
    @staticmethod
    def estimate_pose_scale_from_sparse_pcl(
        gaussians: "Gaussians3D",
        xyd: torch.Tensor,
        W: int,
        H: int,
        sample_b: int = 0,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """Scale between the RE10K COLMAP poses and SHARP's metric Gaussians.

        RE10K poses have an arbitrary per-scene scale while SHARP predicts metric
        geometry. To place the target cameras correctly, the relative translation
        is multiplied by scale = SHARP_z / COLMAP_z, estimated (geometric mean) from
        the sparse COLMAP points, as Flash3D's estimate_depth_scale does.

        Args:
            gaussians: Gaussians3D (mean_vectors [B, N_g, 3], N_g = NUM_LAYERS * S^2)
            xyd: [N_sparse, 3] (x in [-1, 1], y in [-1, 1], COLMAP depth), from get_sparse_depth()
            W, H: original image size (pixels)
            sample_b: batch index
            layer_idx: Gaussian layer used for the depth (0 = front)
        Returns:
            scalar tensor; 1.0 if too few valid points
        """
        device = gaussians.mean_vectors.device
        if not isinstance(xyd, torch.Tensor):
            xyd = torch.as_tensor(xyd)
        xyd = xyd.to(device).float()

        if xyd.shape[0] < 10:
            return torch.tensor(1.0, device=device, dtype=torch.float32)

        sparse_xn = xyd[:, 0]
        sparse_yn = xyd[:, 1]
        sparse_z = xyd[:, 2]

        S = SharpRNNPipeline.SHARP_OUTPUT_RES
        layer_size = S * S
        # normalised coordinates -> pixel -> 768-grid index; Gaussians are row-major (j*S + i)
        u_orig = (sparse_xn / 2.0 + 0.5) * W
        v_orig = (sparse_yn / 2.0 + 0.5) * H
        i_grid = (u_orig / W * S).long().clamp(0, S - 1)
        j_grid = (v_orig / H * S).long().clamp(0, S - 1)
        layer_offset = layer_idx * layer_size
        gauss_idx = layer_offset + j_grid * S + i_grid

        sharp_z = gaussians.mean_vectors[sample_b, gauss_idx, 2]   # [N_sparse]

        eps = 1e-6
        valid = (sparse_z > eps) & (sharp_z > eps)
        if int(valid.sum()) < 10:
            return torch.tensor(1.0, device=device, dtype=torch.float32)

        sp = sparse_z[valid]
        sh = sharp_z[valid]
        scale = (sh.log() - sp.log()).mean().exp()
        return scale

    @staticmethod
    def estimate_pose_scale_from_sparse_pcl_ransac(
        gaussians: "Gaussians3D",
        xyd: torch.Tensor,
        W: int,
        H: int,
        sample_b: int = 0,
        layer_idx: int = 0,
        num_iterations: int = 1000,
        sample_size: int = 5,
        threshold: float = 0.1,
    ) -> torch.Tensor:
        """RANSAC version of estimate_pose_scale_from_sparse_pcl (used for evaluation),
        the same algorithm as Flash3D's estimate_depth_scale_ransac (misc/depth.py):
        fit the scale on random subsets of sample_size points and keep the one with
        the most inliers (|log difference| < threshold).
        """
        device = gaussians.mean_vectors.device
        if not isinstance(xyd, torch.Tensor):
            xyd = torch.as_tensor(xyd)
        xyd = xyd.to(device).float()

        if xyd.shape[0] < 10:
            return torch.tensor(1.0, device=device, dtype=torch.float32)

        sparse_xn = xyd[:, 0]
        sparse_yn = xyd[:, 1]
        sparse_z = xyd[:, 2]

        S = SharpRNNPipeline.SHARP_OUTPUT_RES
        layer_size = S * S
        u_orig = (sparse_xn / 2.0 + 0.5) * W
        v_orig = (sparse_yn / 2.0 + 0.5) * H
        i_grid = (u_orig / W * S).long().clamp(0, S - 1)
        j_grid = (v_orig / H * S).long().clamp(0, S - 1)
        layer_offset = layer_idx * layer_size
        gauss_idx = layer_offset + j_grid * S + i_grid

        sharp_z = gaussians.mean_vectors[sample_b, gauss_idx, 2]   # [N_sparse]

        eps = 1e-6
        valid = (sparse_z > eps) & (sharp_z > eps)
        if int(valid.sum()) < 10:
            return torch.tensor(1.0, device=device, dtype=torch.float32)

        sp = sparse_z[valid]
        sh = sharp_z[valid]
        n = sp.shape[0]

        # too few points for RANSAC: geometric mean
        if n <= sample_size:
            return (sh.log() - sp.log()).mean().exp()

        log_sh = sh.log()
        log_sp = sp.log()

        best_scale = None
        best_inliers = 0
        for _ in range(num_iterations):
            idx = random.sample(range(n), sample_size)
            scale = (log_sh[idx] - log_sp[idx]).mean().exp()
            diff = torch.abs(log_sh - (sp * scale).log())
            n_inliers = int((diff < threshold).sum())
            if n_inliers > best_inliers:
                best_inliers = n_inliers
                best_scale = scale

        if best_scale is None:
            return (log_sh - log_sp).mean().exp()
        return best_scale

    @staticmethod
    def make_pinhole_intrinsics(f_px, render_w: int, render_h: int) -> torch.Tensor:
        """Pinhole K (fx = fy = f_px, principal point at the image centre), as in the SHARP CLI.

        Args:
            f_px: float -> [4, 4]; tensor [B] -> [B, 4, 4]
        """
        if isinstance(f_px, torch.Tensor) and f_px.dim() > 0:
            B = f_px.shape[0]
            device = f_px.device
            K = torch.zeros(B, 4, 4, device=device, dtype=torch.float32)
            K[:, 0, 0] = f_px
            K[:, 1, 1] = f_px
            K[:, 0, 2] = render_w / 2.0
            K[:, 1, 2] = render_h / 2.0
            K[:, 2, 2] = 1.0
            K[:, 3, 3] = 1.0
            return K
        f = float(f_px) if isinstance(f_px, torch.Tensor) else f_px
        return torch.tensor([
            [f, 0, render_w / 2, 0],
            [0, f, render_h / 2, 0],
            [0, 0, 1,            0],
            [0, 0, 0,            1],
        ], dtype=torch.float32)

    # ==========================================================================
    # Full pipeline: SHARP -> pruning -> recurrent refinement
    # ==========================================================================
    def forward(
        self,
        image_np: np.ndarray,
        f_px: float,
        n_iterations: int = 4,
    ) -> list[Gaussians3D]:
        """SHARP prediction followed by pruning and recurrent refinement.

        Args:
            image_np: [H, W, 3] uint8 sRGB image (original resolution)
            f_px: focal length in pixels (original resolution)
            n_iterations: number of RRM iterations T (0 = no refinement)
        Returns:
            list of n_iterations + 1 Gaussians3D (index t = after t iterations)
        """
        device = next(self.parameters()).device

        # SHARP prediction (runs under torch.no_grad)
        gaussians_init = predict_image(self.sharp_predictor, image_np, f_px, device)

        # sRGB tensor of the source image (VGG input and ground truth)
        image_srgb_pt = (
            torch.from_numpy(image_np.copy())
            .float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
        )                                                        # [1, 3, H, W] sRGB

        return self.forward_from_gaussians(
            gaussians_init, image_srgb_pt, f_px, n_iterations,
        )

    def forward_from_gaussians(
        self,
        gaussians_init: Gaussians3D,
        image_srgb_pt: torch.Tensor,
        f_px: float,
        n_iterations: int = 4,
        keep_ratio_override: float | None = None,
    ) -> list[Gaussians3D]:
        """Pruning + recurrent refinement of already predicted Gaussians (training loop).

        Args:
            gaussians_init: SHARP output
            image_srgb_pt: [B, 3, H, W] sRGB source image
            f_px: focal length in pixels (original resolution), float or tensor [B]
            n_iterations: number of RRM iterations T
            keep_ratio_override: use this keep ratio instead of self.keep_ratio
        Returns:
            list of n_iterations + 1 Gaussians3D. Index 0 is the pruned prediction;
            in training, entries >= 1 carry gradients for the step-wise loss.
        """
        device = image_srgb_pt.device
        B, _, H, W = image_srgb_pt.shape

        intermediate_outputs = [gaussians_init]

        # reset (stays None without pruning)
        self.last_mask_info = None


        active_keep_ratio = (
            float(keep_ratio_override) if keep_ratio_override is not None
            else self.keep_ratio
        )

        # nothing to do: original SHARP
        if n_iterations == 0 and active_keep_ratio >= 1.0:
            return intermediate_outputs

        # flat parameters (also needed for pruning only)
        g_current = self.gaussians_to_g(gaussians_init)  # [B, N, 14]
        N = g_current.shape[1]                            # num_layers * 768 * 768

        # source camera: identity extrinsics, pinhole K at the original resolution
        # (per-sample K if f_px is a tensor [B])
        src_extrinsics = torch.eye(4, device=device).unsqueeze(0).expand(B, -1, -1)
        if isinstance(f_px, torch.Tensor) and f_px.dim() > 0:
            src_intrinsics = self.make_pinhole_intrinsics(f_px, W, H).to(device)  # [B, 4, 4]
        else:
            src_intrinsics = (
                self.make_pinhole_intrinsics(f_px, W, H).unsqueeze(0).to(device)
                .expand(B, -1, -1)
            )

        # ---- Pruning (Sec. 3.1) ----------------------------------------------
        # Importance S = lambda_edge * E + alpha for every Gaussian. SHARP's Gaussians
        # lie on a [num_layers, 768, 768] grid, so the edge map is computed on the
        # source image resized to 768 x 768.
        keep_ratio = active_keep_ratio
        if keep_ratio < 1.0:
            N_keep = max(1, int(N * keep_ratio))
            S = self.SHARP_OUTPUT_RES   # 768
            layer_size = S * S          # Gaussians per layer
            with torch.no_grad():
                opacity_score = gaussians_init.opacities.clamp(min=1e-8)  # [B, N]
                image_768 = F.interpolate(
                    image_srgb_pt, size=(S, S), mode="bilinear", align_corners=True,
                )  # [B, 3, S, S]
                edge_2d = compute_rgb_laplacian_norm(image_768).view(B, layer_size)  # [B, S*S]
                edge_weight = self.edge_weight


                n_layers = N // layer_size

                # Eq. (1): the same score for all layers
                edge_2d_full = edge_2d.repeat(1, n_layers)  # [B, N]
                opacity_importance = edge_2d_full * edge_weight + opacity_score

                opacity_importance = opacity_importance.clamp(min=1e-8)

                # IM selection. Sampling is seeded with the MD5 of the image bytes,
                # so the same image always gives the same mask.
                opacity_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
                for b in range(B):
                    if self.selection == "topk":
                        sampled = torch.topk(opacity_importance[b], N_keep).indices
                    else:
                        tensor_bytes = image_srgb_pt[b].cpu().numpy().tobytes()
                        seed = int(hashlib.md5(tensor_bytes).hexdigest(), 16) % (2 ** 31 - 1)
                        gen = torch.Generator(device=device)
                        gen.manual_seed(seed)
                        sampled = torch.multinomial(
                            opacity_importance[b],
                            num_samples=N_keep,
                            replacement=False,
                            generator=gen,
                        )
                    opacity_mask[b].scatter_(0, sampled, True)

                if self.mask == "im":
                    mask_flat = opacity_mask
                else:
                    # RM: keep the IM's number of Gaussians per layer, chosen uniformly at random
                    layer_keeps = [
                        opacity_mask[:, i * layer_size:(i + 1) * layer_size].sum(dim=1)
                        for i in range(self.NUM_LAYERS)
                    ]  # list of [B] tensors
                    mask_flat = torch.zeros(B, N, dtype=torch.bool, device=device)
                    for b in range(B):
                        tensor_bytes = image_srgb_pt[b].cpu().numpy().tobytes()
                        for li in range(self.NUM_LAYERS):
                            n_keep_layer = int(layer_keeps[li][b].item())
                            if n_keep_layer == 0:
                                continue
                            start = li * layer_size
                            seed = int(
                                hashlib.md5(tensor_bytes).hexdigest(), 16 + li
                            ) % (2 ** 32)
                            gen = torch.Generator(device=device)
                            gen.manual_seed(seed)
                            layer_sampled = torch.multinomial(
                                torch.ones(layer_size, device=device),
                                num_samples=n_keep_layer,
                                replacement=False,
                                generator=gen,
                            )
                            mask_flat[b, start + layer_sampled] = True

            # keep the mask and its ingredients for visualisation
            self.last_mask_info = {
                "mask_flat": mask_flat.detach().clone(),
                "importance": opacity_importance.detach().clone(),
                "opacity": opacity_score.detach().clone(),   # [B, N]
                "edge_fg": edge_2d.detach().clone(),         # [B, S*S] (shared by all layers)
                "edge_weight": float(edge_weight),
                "n_layers": n_layers,
                "layer_size": layer_size,
                "S": S,
                "keep_ratio": float(keep_ratio),
                "mask": self.mask,
                "selection": self.selection,
            }

            # Prune by setting the opacity logit of removed Gaussians to -100 (opacity ~ 0),
            # as GaussianPredictor.apply_masks does. Their update is always zero, so they
            # stay pruned in every iteration.
            g_current = g_current.clone()
            g_current[..., 6] = g_current[..., 6].masked_fill(~mask_flat, -100.0)

            # index 0 = pruned prediction (T = 0)
            with torch.no_grad():
                intermediate_outputs[0] = self.g_to_gaussians(g_current)

            print(f"[SHARP RNN] Pruning: keep {N_keep}/{N} gaussians (ratio={keep_ratio:.2%})")
        else:
            mask_flat = None
            N_keep = N

        # pruning only (T = 0)
        if n_iterations == 0:
            return intermediate_outputs

        # ---- Recurrent refinement (Sec. 3.2) -----------------------------------
        z_current = self.build_z_current(image_srgb_pt)  # [B, N, 128]

        for t in range(n_iterations):
            current_gs = self.g_to_gaussians(g_current)
            err = self.compute_err(current_gs, image_srgb_pt, src_extrinsics, src_intrinsics)

            if mask_flat is not None:
                # update only the surviving Gaussians, scatter the deltas back
                g_pruned   = g_current[mask_flat].view(B, N_keep, -1)  # [B, N_keep, 14]
                z_pruned   = z_current[mask_flat].view(B, N_keep, -1)  # [B, N_keep, 128]
                err_pruned = err[mask_flat].view(B, N_keep, -1)        # [B, N_keep, 67]

                delta_g_pruned, delta_z_pruned = self.recurrent_module(
                    g_pruned, z_pruned, err_pruned,
                )

                delta_g_full = torch.zeros_like(g_current)
                delta_z_full = torch.zeros_like(z_current)
                delta_g_full[mask_flat] = delta_g_pruned.reshape(-1, self.DIM_G)
                delta_z_full[mask_flat] = delta_z_pruned.reshape(-1, self.DIM_Z)

                g_out = g_current + delta_g_full
                z_out = z_current + delta_z_full
            else:
                delta_g, delta_z = self.recurrent_module(g_current, z_current, err)
                g_out = g_current + delta_g
                z_out = z_current + delta_z

            # keep the graph for the step-wise loss
            intermediate_outputs.append(self.g_to_gaussians(g_out))

            # truncate the graph between iterations (as for Flash3D)
            g_current = g_out.detach()
            z_current = z_out.detach()

        return intermediate_outputs
