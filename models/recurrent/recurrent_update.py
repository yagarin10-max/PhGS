import torch
import torch.nn as nn


class RecurrentUpdateModule(nn.Module):
    """Per-Gaussian update network f_theta of the recurrent refinement module (Sec. 3.2).

    Each surviving Gaussian is processed independently by an MLP. Its input is
    its parameters g, hidden state z and source-view error feature e, together
    with a global-context vector: the mean over all Gaussians of the same input,
    passed through a linear layer. No kNN or attention is used, so the cost is
    linear in the number of Gaussians.

    The module predicts (Delta g, Delta z) and the caller applies (Eq. 3)
        g <- g + L * tanh(Delta g),    z <- z + Delta z.

    ``use_pseudo_latent`` / ``use_src_error`` = False remove z / e from the input
    (ablations "w/o hidden-state" / "w/o src view error", Table 5). Delta z is
    always predicted so that the state shapes do not depend on the ablation.
    """

    def __init__(
        self,
        dim_g: int = 59,
        dim_z: int = 256,
        dim_err: int = 67,
        use_pseudo_latent: bool = True,
        use_src_error: bool = True,
    ):
        super().__init__()
        # dim_err = 67: RGB residual (3) + VGG relu1_2 feature residual (64)
        self.dim_g = dim_g
        self.dim_z = dim_z
        self.dim_err = dim_err
        self.use_pseudo_latent = bool(use_pseudo_latent)
        self.use_src_error = bool(use_src_error)

        eff_dim_z = dim_z if self.use_pseudo_latent else 0
        eff_dim_err = dim_err if self.use_src_error else 0
        in_dim = dim_g + eff_dim_z + eff_dim_err
        self._in_dim = in_dim

        # Global context: average over all Gaussians, then a linear projection
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.global_proj = nn.Linear(in_dim, in_dim)

        # Per-Gaussian MLP on [local input, global context]
        self.mlp = nn.Sequential(
            nn.Linear(in_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.head_g = nn.Linear(256, dim_g)
        self.head_z = nn.Linear(256, dim_z)

        # Zero-initialised heads: the module starts as the identity update
        nn.init.zeros_(self.head_g.weight)
        nn.init.zeros_(self.head_g.bias)
        nn.init.zeros_(self.head_z.weight)
        nn.init.zeros_(self.head_z.bias)

        # Scaling vector L of Eq. (3): bounds the per-iteration update of each
        # parameter group. tanh keeps a non-zero gradient everywhere (unlike clamp).
        # Opacity is updated in logit space and scale in log space; their bounds
        # prevent degenerate solutions (opaque "walls", exploding scales):
        #   opacity +-0.5 in logit space  -> about +-0.12 in opacity
        #   scale   +-0.2 in log space    -> about x1.22 per iteration
        # Layout of g: xyz(3), DC colour(3), SH(sh_dim), opacity(1), scale(3), rotation(4)
        sh_dim = max(0, dim_g - 14)
        limits = torch.cat(
            [
                torch.full((3,), 0.10),       # xyz
                torch.full((3,), 0.10),       # DC colour
                torch.full((sh_dim,), 0.10),  # higher-order SH
                torch.full((1,), 0.50),       # opacity (logit)
                torch.full((3,), 0.20),       # scale (log)
                torch.full((4,), 0.10),       # rotation (quaternion)
            ]
        )
        self.register_buffer("delta_limits", limits)

    def forward(self, g, z, err):
        """
        Args:
            g:   Gaussian parameters [B, N, dim_g]
            z:   hidden state [B, N, dim_z] (ignored if use_pseudo_latent=False)
            err: source-view error feature [B, N, dim_err] (ignored if use_src_error=False)
        Returns:
            delta_g: L * tanh(.) [B, N, dim_g]
            delta_z: [B, N, dim_z]
        """
        parts = [g]
        if self.use_pseudo_latent:
            parts.append(z)
        if self.use_src_error:
            parts.append(err)
        x = torch.cat(parts, dim=-1)  # [B, N, in_dim]

        x_global = self.global_pool(x.transpose(1, 2)).transpose(1, 2)
        x_global = self.global_proj(x_global).expand(-1, x.shape[1], -1)

        features = self.mlp(torch.cat([x, x_global], dim=-1))
        delta_g = self.delta_limits * torch.tanh(self.head_g(features))
        delta_z = self.head_z(features)
        return delta_g, delta_z
